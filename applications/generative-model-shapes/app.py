"""Generative model learning of shapes with PINA.

This application learns the probability distribution of a family of 2D shapes
(origin-centred ellipses) and lets you *sample new shapes* from it. The
pipeline is:

    shape --POD--> encoder --> latent z --(Sinkhorn)--> N(0, I)
          <--POD-- decoder <--

The autoencoder learns the shape manifold, while a debiased Sinkhorn
divergence (``pina.loss.SinkhornLoss``) pulls the latent distribution towards a
standard normal. New shapes are then produced by decoding ``z ~ N(0, I)``: no
adversarial training and no normalising flow, only a PINA
``Problem`` + ``Module`` + ``Solver`` + ``Trainer`` pipeline with a custom
solver that composes a reconstruction term with the transport term.

Method inspired by:

* https://arxiv.org/abs/2308.03662
* https://arxiv.org/abs/1810.01118

Original prototype: https://github.com/PINA-org/PINA/pull/773

Usage
-----
    python app.py --plot

The application only needs ``pina-mathlab`` and ``matplotlib`` (see
``requirements.txt``). A CPU is enough: a full run takes a few minutes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from pina import Trainer
from pina.loss import SinkhornLoss
from pina.model.block import PODBlock
from pina.optim import TorchOptimizer
from pina.problem.zoo import SupervisedProblem
from pina.solver import SupervisedSingleModelSolver

DENSITY = 100  # contour points sampled on each shape
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Synthetic data: a distribution of origin-centred ellipses
# --------------------------------------------------------------------------- #
def generate_shapes(
    n: int, density: int = DENSITY, generator: torch.Generator | None = None
) -> Tensor:
    """Sample ``n`` ellipses as flattened contours of shape ``(n, 2 * density)``.

    Each shape is the unit circle mapped by ``A = 2 (I + M) / ||I + M||`` with
    ``M`` a random matrix with entries in ``[-0.4, 0.4)`` and ``||.||`` the
    Frobenius norm. The map has no translation part, so every ellipse is centred
    in the origin by construction.
    """
    theta = 2 * torch.pi * torch.linspace(0, 1, density)
    reference = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)

    random = torch.rand(n, 2, 2, generator=generator)
    matrices = -0.4 + 0.8 * random
    matrices = matrices / torch.linalg.norm(matrices, dim=(1, 2), keepdim=True)
    matrices = matrices + torch.eye(2).expand(n, 2, 2)
    matrices = 2 * matrices / torch.linalg.norm(
        matrices, dim=(1, 2), keepdim=True
    )

    # data[i, p, :] = matrices[i] @ reference[p, :]
    shapes = torch.einsum("pd,idk->ipk", reference, matrices)
    return shapes.reshape(n, 2 * density)


def barycenter_projector(x: Tensor, density: int) -> Tensor:
    """Re-centre each contour in the origin: a hard inductive bias on the model."""
    x = x.reshape(-1, density, 2)
    return (x - x.mean(dim=1, keepdim=True)).reshape(x.shape[0], -1)


# --------------------------------------------------------------------------- #
# Model: POD-reduced autoencoder
# --------------------------------------------------------------------------- #
class LinearBlock(nn.Module):
    """``Linear -> ReLU -> BatchNorm -> Dropout`` building block."""

    def __init__(self, input_size: int, output_size: int, drop_prob: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(input_size, output_size)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(output_size)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.bn(self.relu(self.lin(x))))


def _mlp(
    input_size: int,
    output_size: int,
    hidden_size: int,
    num_layers: int,
    drop_prob: float,
) -> nn.Sequential:
    """``num_layers - 1`` hidden blocks followed by a plain linear output."""
    layers: list[nn.Module] = [LinearBlock(input_size, hidden_size, drop_prob)]
    for _ in range(num_layers - 2):
        layers.append(LinearBlock(hidden_size, hidden_size, drop_prob))
    layers.append(nn.Linear(hidden_size, output_size))
    return nn.Sequential(*layers)


class GenEncoder(nn.Module):
    """POD coefficients -> latent vector.

    The final batch normalisation whitens every latent coordinate over the
    batch (no affine parameters): free variance, and a much better conditioned
    transport problem against the standard normal prior.
    """

    def __init__(
        self,
        input_size: int,
        latent_size: int,
        hidden_size: int = 500,
        num_layers: int = 5,
        drop_prob: float = 0.1,
    ):
        super().__init__()
        self.nn = _mlp(input_size, latent_size, hidden_size, num_layers, drop_prob)
        self.bn = nn.BatchNorm1d(
            latent_size, affine=False, track_running_stats=False
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.nn(x))


class GenDecoder(nn.Module):
    """Latent vector -> POD coefficients."""

    def __init__(
        self,
        latent_size: int,
        output_size: int,
        hidden_size: int = 500,
        num_layers: int = 5,
        drop_prob: float = 0.1,
    ):
        super().__init__()
        self.nn = _mlp(latent_size, output_size, hidden_size, num_layers, drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        return self.nn(x)


class GenAutoencoder(nn.Module):
    """POD + MLP autoencoder with a generative latent space.

    The POD basis is fitted on the data *before* training (``model.pod.fit``)
    and stays frozen, so the neural part only sees ``pod_modes`` coefficients
    instead of the full ``2 * density`` contour.

    ``forward`` returns the pair ``(latent, reconstruction)``: this is why the
    solver below is needed, since PINA's supervised solvers compare the model
    output pointwise with the target.
    """

    def __init__(
        self,
        pod_size: int,
        latent_size: int,
        density: int = DENSITY,
        pod_modes: int = 64,
        hidden_size: int = 500,
        num_layers: int = 5,
        drop_prob: float = 0.1,
    ):
        super().__init__()
        self.pod_size = pod_size
        self.latent_size = latent_size
        self.density = density
        self.pod = PODBlock(pod_modes)
        self.encoder = GenEncoder(
            pod_modes, latent_size, hidden_size, num_layers, drop_prob
        )
        self.decoder = GenDecoder(
            latent_size, pod_modes, hidden_size, num_layers, drop_prob
        )

    def decode(self, latent: Tensor) -> Tensor:
        shapes = self.pod.expand(self.decoder(latent))
        return barycenter_projector(shapes, self.density)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(latent, reconstruction)``."""
        latent = self.encoder(self.pod(x))
        return latent, self.decode(latent)

    @torch.no_grad()
    def sample(self, n: int = 1, generator: torch.Generator | None = None) -> Tensor:
        """Decode ``n`` latent codes sampled from the standard normal prior."""
        latent = torch.randn(n, self.latent_size, generator=generator)
        return self.decode(latent)


# --------------------------------------------------------------------------- #
# Loss: reconstruction + debiased Sinkhorn divergence on the latent
# --------------------------------------------------------------------------- #
class DebiasedSinkhorn(nn.Module):
    """Debiased Sinkhorn divergence built on PINA's :class:`SinkhornLoss`.

    The divergence

        D(x, y) = S(x, y) - 0.5 * S(x, x') - 0.5 * S(y, y')

    vanishes when both samples come from the same distribution, which removes
    the entropic blurring bias of the plain transport cost. ``x'`` and ``y'``
    are independent draws: we split each batch in halves and compare the halves.
    This also keeps the cost low, since the matrices are a quarter of the size.
    """

    def __init__(self, eps: float = 2.0, iterations: int = 25):
        super().__init__()
        self.base = SinkhornLoss(p=2, eps=eps, iterations=iterations)

    def _cost(self, x: Tensor, y: Tensor) -> Tensor:
        return self.base(x, y).sum()

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        x_first, x_second = x.chunk(2)
        y_first, y_second = y.chunk(2)
        return (
            self._cost(x_first, y_first)
            - 0.5 * self._cost(x_first, x_second)
            - 0.5 * self._cost(y_first, y_second)
        )


class SinkhornAutoencoderSolver(SupervisedSingleModelSolver):
    """Supervised solver whose loss also sees the latent codes.

    PINA's :class:`SupervisedSingleModelSolver` evaluates
    ``model(input) - target`` and applies a pointwise loss. A generative
    autoencoder needs more: the latent code is not part of the target, and the
    Sinkhorn term compares *distributions*. This solver overrides the
    per-condition hook ``_compute_condition_loss`` and returns

        mean_i ||x_i - x_hat_i||_2  +  gamma * D(z, N(0, I)).
    """

    def __init__(
        self,
        problem,
        model,
        optimizer=None,
        sinkhorn: DebiasedSinkhorn | None = None,
        sinkhorn_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            problem=problem, model=model, optimizer=optimizer, use_lt=False, **kwargs
        )
        self.sinkhorn = sinkhorn if sinkhorn is not None else DebiasedSinkhorn()
        self.sinkhorn_weight = sinkhorn_weight

    def _compute_condition_loss(self, condition, data, batch_idx):
        data = self._prepare_condition_data(data=data)
        target = data["target"]
        latent, reconstruction = self.forward(data["input"])
        prior = torch.randn_like(latent)
        reconstruction_loss = torch.linalg.norm(reconstruction - target, dim=1).mean()
        return reconstruction_loss + self.sinkhorn_weight * self.sinkhorn(
            latent, prior
        )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def shape_descriptors(shapes: Tensor, density: int = DENSITY) -> dict[str, Tensor]:
    """Semi-axes of the best-fit ellipse of every shape (from its 2x2 covariance).

    For a uniformly sampled ellipse contour the covariance is ``a^2/2`` and
    ``b^2/2`` along the principal axes, so ``sqrt(2 * eigenvalue)`` recovers the
    semi-axes. This gives a cheap distribution-level comparison between data and
    generated shapes.
    """
    points = shapes.detach().reshape(-1, density, 2).double()
    points = points - points.mean(dim=1, keepdim=True)
    covariance = points.transpose(1, 2) @ points / density
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    axes = torch.sqrt(2 * eigenvalues)
    return {
        "major": axes[:, -1],
        "minor": axes[:, 0],
        "area": torch.pi * axes[:, -1] * axes[:, 0],
    }


def describe(real: Tensor, generated: Tensor) -> dict[str, float]:
    """Compare the ellipse statistics of the data with the generated samples."""
    real_stats = shape_descriptors(real)
    generated_stats = shape_descriptors(generated)
    report = {}
    for key in ("major", "minor", "area"):
        report[f"{key}_real_mean"] = float(real_stats[key].mean())
        report[f"{key}_real_std"] = float(real_stats[key].std())
        report[f"{key}_generated_mean"] = float(generated_stats[key].mean())
        report[f"{key}_generated_std"] = float(generated_stats[key].std())
    print(
        "[eval] semi-axes (mean +- std) | "
        f"data: {report['major_real_mean']:.2f} +- {report['major_real_std']:.2f} x "
        f"{report['minor_real_mean']:.2f} +- {report['minor_real_std']:.2f} | "
        f"generated: {report['major_generated_mean']:.2f} +- "
        f"{report['major_generated_std']:.2f} x "
        f"{report['minor_generated_mean']:.2f} +- {report['minor_generated_std']:.2f}"
    )
    return report


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save_shape_grid(
    real: Tensor, generated: Tensor, path: Path, cols: int = 6
) -> None:
    """Top row: real shapes, bottom row: generated shapes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = real.detach().reshape(real.shape[0], -1, 2)
    generated = generated.detach().reshape(generated.shape[0], -1, 2)
    cols = min(cols, real.shape[0], generated.shape[0])
    fig, axes = plt.subplots(2, cols, figsize=(2 * cols, 4.2))
    for col in range(cols):
        for row, shapes in enumerate((real, generated)):
            ax = axes[row, col]
            ax.fill(shapes[col, :, 0], shapes[col, :, 1], alpha=0.25)
            ax.plot(shapes[col, :, 0], shapes[col, :, 1], lw=1.2)
            ax.set_aspect("equal")
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2.5, 2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, col].set_title("data" if col == 0 else "", loc="left", fontsize=11)
        axes[1, col].set_title("generated" if col == 0 else "", loc="left", fontsize=11)
    fig.tight_layout(pad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_latent_projection(
    latent: Tensor, prior: Tensor, path: Path, max_points: int = 500
) -> None:
    """PCA projection of the encoded shapes versus standard-normal samples."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latent = latent.detach()[:max_points]
    prior = prior.detach()[:max_points]
    points = torch.cat([latent, prior]).double()
    centred = points - points.mean(dim=0, keepdim=True)
    _, _, vectors = torch.linalg.svd(centred, full_matrices=False)
    projection = (centred @ vectors[:2].t()).numpy()
    split = latent.shape[0]

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(
        projection[:split, 0],
        projection[:split, 1],
        s=9,
        alpha=0.65,
        label="encoded shapes",
    )
    ax.scatter(
        projection[split:, 0],
        projection[split:, 1],
        s=9,
        alpha=0.65,
        label=r"$z \sim \mathcal{N}(0, I)$",
    )
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Latent space (PCA)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=600, help="number of shapes")
    parser.add_argument("--density", type=int, default=DENSITY, help="points per contour")
    parser.add_argument("--pod-modes", type=int, default=64, help="size of the POD basis")
    parser.add_argument("--latent-size", type=int, default=16, help="latent dimension")
    parser.add_argument("--hidden-size", type=int, default=500)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--drop-prob", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--eps",
        type=float,
        default=2.0,
        help="Sinkhorn entropic regularisation, in squared latent distance units",
    )
    parser.add_argument("--gamma", type=float, default=1.0, help="Sinkhorn loss weight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu", "auto"])
    parser.add_argument(
        "--output-dir", type=Path, default=HERE / "outputs", help="checkpoint folder"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="save the figures in assets/ (overwrites the shipped ones)",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, float]:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    # 1. Data
    data = generate_shapes(args.n, args.density, generator=generator)
    norm = data.norm(dim=1)
    print(
        f"[data] {tuple(data.shape)} | contour norm in "
        f"[{norm.min():.2f}, {norm.max():.2f}]"
    )

    # 2. Problem: an autoencoder is trained to reconstruct its own input
    problem = SupervisedProblem(data, data)

    # 3. Model, with the POD basis fitted on the data (frozen, not trained)
    model = GenAutoencoder(
        pod_size=2 * args.density,
        latent_size=args.latent_size,
        density=args.density,
        pod_modes=args.pod_modes,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        drop_prob=args.drop_prob,
    )
    model.pod.fit(data)

    # 4. Solver: reconstruction + debiased Sinkhorn on the latent
    solver = SinkhornAutoencoderSolver(
        problem,
        model,
        optimizer=TorchOptimizer(torch.optim.Adam, lr=args.lr),
        sinkhorn=DebiasedSinkhorn(eps=args.eps),
        sinkhorn_weight=args.gamma,
    )

    # 5. Trainer
    trainer = Trainer(
        solver,
        max_epochs=args.epochs,
        train_size=1.0,
        test_size=0.0,
        batch_size=args.batch_size,
        accelerator=args.device,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=True,
    )
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    print(f"[train] {args.epochs} epochs in {elapsed:.1f}s")

    # 6. Sample new shapes and store the checkpoint
    trained = solver.model
    trained.eval()
    n_show = 12
    real = data[: n_show]
    generated = trained.sample(n_show, generator=generator)
    metrics = describe(data, trained.sample(args.n, generator=generator))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "generative_shapes.pt"
    torch.save(trained.state_dict(), checkpoint)
    print(f"[save] checkpoint -> {checkpoint}")

    if args.plot:
        save_shape_grid(real, generated, HERE / "assets" / "preview.png")
        with torch.no_grad():
            latent, _ = trained(data)
        save_latent_projection(
            latent, torch.randn_like(latent), HERE / "assets" / "latent-space.png"
        )
        print("[plot] figures -> assets/")

    metrics.update(train_seconds=elapsed, n_shapes=float(args.n))
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    main()
