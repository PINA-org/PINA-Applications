"""Generative model learning of shapes with PINA.

This application learns the probability distribution of a family of 3D shapes
(free-form deformations of the Stanford bunny) and lets you *sample new
shapes* from it. The pipeline is:

    shape - mean --POD--> encoder --> latent z --(Sinkhorn)--> N(0, I)
    shape <--hull-- mean + POD <-- decoder <--

The autoencoder learns the shape manifold, while a debiased Sinkhorn
divergence (``pina.loss.SinkhornLoss``) pulls the latent distribution towards a
standard normal. New shapes are then produced by decoding ``z ~ N(0, I)``: no
adversarial training and no normalising flow, only a PINA
``Problem`` + ``Module`` + ``Solver`` + ``Trainer`` pipeline with a custom
solver that composes a reconstruction term with the transport term.

Every training shape has the same base and the same barycenter: both are
*linear* constraints, so they hold for every affine combination of the data.
The decoder works on the centred data and adds the mean back, and generated
shapes are finally projected onto the convex hull of the training shapes, so
the samples satisfy the constraints exactly and stay in the data range.

Method inspired by:

* https://arxiv.org/abs/2308.03662
* https://arxiv.org/abs/1810.01118

and adopted in 

* https://arxiv.org/abs/2609.32373.

Original prototype: https://github.com/PINA-org/PINA/pull/773

Usage
-----
    python app.py

The checkpoint is written to ``generative_shapes.pt`` next to this script;
the figures and ``metrics.json`` to ``assets/``.

The application needs ``pina-mathlab``, ``smithers`` (STL reader) and
``matplotlib`` (see ``requirements.txt``). A CPU is enough.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from smithers.io import STLHandler
from torch import Tensor, nn

from pina import Trainer
from pina.loss import SinkhornLoss
from pina.model.block import PODBlock
from pina.optim import TorchOptimizer
from pina.problem.zoo import SupervisedProblem
from pina.solver import SupervisedSingleModelSolver

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"  # input mesh, figures and metrics
MESH = ASSETS / "Stanford_Bunny.stl"


# --------------------------------------------------------------------------- #
# Synthetic data: a distribution of bunnies with fixed base and barycenter
# --------------------------------------------------------------------------- #
def load_mesh(path: Path = MESH) -> tuple[np.ndarray, np.ndarray]:
    """Stanford bunny vertices and triangles ``(n_points, 3)``, ``(n_triangles, 3)``.

    The vertices are shifted to the origin and rescaled into [0, 0.9]^3; the
    bunny rests on the plane ``z = 0``, and those vertices form its base. The
    triangles index the vertices and are shared by every deformed shape.
    """
    mesh = STLHandler.read(str(path))
    points = np.asarray(mesh["points"], dtype=float)
    points = points - np.min(points, axis=0)
    return 0.9 * points / np.max(points), np.asarray(mesh["cells"], dtype=np.int64)


def load_reference(path: Path = MESH) -> np.ndarray:
    """Vertices of :func:`load_mesh` only."""
    return load_mesh(path)[0]


def _bernstein(t: np.ndarray, n_points: int) -> np.ndarray:
    """Bernstein basis of degree ``n_points - 1`` evaluated at ``t``: ``(len(t), n_points)``."""
    deg = n_points - 1
    k = np.arange(n_points)
    coeff = np.array([math.comb(deg, i) for i in k], dtype=float)
    t = np.asarray(t, dtype=float)[:, None]
    return coeff * t**k * (1.0 - t) ** (deg - k)


def ffd_weights(
    points: np.ndarray, n_control_points: tuple[int, int, int]
) -> np.ndarray:
    """Trivariate Bernstein weights ``B_i(x_p) B_j(y_p) B_k(z_p)``: ``(n_points, *n_control_points)``.

    An FFD on the unit cube moves point ``p`` along axis ``d`` by
    ``shift_d(p) = sum_ijk W[p, i, j, k] mu_d[i, j, k]``.
    """
    bx, by, bz = (
        _bernstein(points[:, d], n) for d, n in enumerate(n_control_points)
    )
    return np.einsum("pi,pj,pk->pijk", bx, by, bz, optimize=True)


def generate_shapes(
    n: int,
    generator: torch.Generator | None = None,
    n_control_points: tuple[int, int, int] = (4, 4, 4),
    amplitude: float = 0.75,
    reference: np.ndarray | None = None,
) -> Tensor:
    """Sample ``n`` deformed bunnies as flattened point clouds ``(n, n_points*3)``.

    The reference bunny (:func:`load_reference`) is deformed by an FFD on
    [0, 1]^3. Control points on the lattice boundary are kept fixed, so the
    deformation vanishes on the faces of the cube and the base of the bunny
    (z = 0) is the same in every sample.

    The interior control points are first displaced uniformly in
    ``[-amplitude, amplitude)``. They are then corrected with the
    minimum-norm adjustment that keeps the barycenter of the point cloud
    unchanged. This is the orthogonal projection onto the constraint
    hyperplane ``<w_int, mu_d> = 0`` for each axis ``d``, with ``w`` the mean
    FFD weights over the cloud. After the correction the offsets may slightly
    exceed ``amplitude``.
    """
    points = load_reference() if reference is None else reference
    weights = ffd_weights(points, n_control_points)

    interior = tuple(k - 2 for k in n_control_points)
    mu = np.zeros((n, 3, *n_control_points))
    mu[:, :, 1:-1, 1:-1, 1:-1] = amplitude * (
        2 * torch.rand((n, 3, *interior), generator=generator,
                       dtype=torch.float64) - 1
    ).numpy()

    # Barycenter preservation (boundary offsets are zero and stay untouched):
    #   min ||delta||^2  s.t.  <w_int, mu_int + delta> = 0   per sample and axis
    #   => delta = -(<w_int, mu_int> / ||w_int||^2) * w_int
    w_int = weights.mean(axis=0)[1:-1, 1:-1, 1:-1]
    norm2 = float(np.sum(w_int**2))
    if norm2 > 0.0:  # no interior control points -> nothing to correct
        mu_int = mu[:, :, 1:-1, 1:-1, 1:-1]  # view: edited in place
        drift = np.einsum("ndijk,ijk->nd", mu_int, w_int)
        mu_int -= (drift / norm2)[..., None, None, None] * w_int

    # FFD of all the samples at once: (n, n_points, 3)
    shift = np.einsum(
        "pc,ndc->npd",
        weights.reshape(len(points), -1),
        mu.reshape(n, 3, -1),
        optimize=True,
    )
    shapes = points[None] + shift
    return torch.from_numpy(shapes.reshape(n, -1)).float()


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


def project_onto_simplex(v: Tensor) -> Tensor:
    """Euclidean projection of every row of ``v`` onto the probability simplex."""
    u, _ = torch.sort(v, dim=1, descending=True)
    css = u.cumsum(dim=1) - 1
    idx = torch.arange(1, v.shape[1] + 1, device=v.device, dtype=v.dtype)
    rho = (u - css / idx > 0).sum(dim=1, keepdim=True)
    theta = css.gather(1, rho - 1) / rho
    return (v - theta).clamp_min(0)


def project_onto_hull(
    points: Tensor, vertices: Tensor, iterations: int = 1000
) -> Tensor:
    """Project every row of ``points`` onto the convex hull of the rows of ``vertices``.

    Solves ``min_l 0.5 ||l V - x||^2`` over the probability simplex with FISTA,
    using only the Gram matrix ``V V^T``, so the cost is independent of the
    ambient dimension once ``x V^T`` is known.
    """
    dtype = points.dtype
    vertices = vertices.double()
    points = points.double()
    gram = vertices @ vertices.T
    rhs = points @ vertices.T
    step = 1.0 / float(torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-12))

    weights = torch.full(
        (points.shape[0], vertices.shape[0]),
        1.0 / vertices.shape[0],
        dtype=torch.float64,
        device=points.device,
    )
    momentum, t = weights, 1.0
    for _ in range(iterations):
        new = project_onto_simplex(momentum - step * (momentum @ gram - rhs))
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        momentum = new + ((t - 1.0) / t_new) * (new - weights)
        weights, t = new, t_new
    return (weights @ vertices).to(dtype)


class GenAutoencoder(nn.Module):
    """POD + MLP autoencoder with a generative latent space.

    ``fit`` must be called on the training shapes *before* training. It stores
    the mean shape, fits the POD basis on the centred shapes and keeps the POD
    coefficients of the training set, which are the vertices of the convex
    hull used by :meth:`sample`. All of them are frozen buffers, so the neural
    part only sees ``pod_modes`` coefficients instead of the full point cloud.

    The decoder output is mapped back as ``mean + POD^T c``. Since the POD
    modes are combinations of the centred data, every decoded shape is an
    affine combination of the training shapes and inherits their linear
    constraints (fixed base, fixed barycenter).

    ``forward`` returns the pair ``(latent, reconstruction)``: this is why the
    solver below is needed, since PINA's supervised solvers compare the model
    output pointwise with the target.
    """

    def __init__(
        self,
        latent_size: int,
        pod_modes: int = 64,
        hidden_size: int = 500,
        num_layers: int = 5,
        drop_prob: float = 0.1,
    ):
        super().__init__()
        self.latent_size = latent_size
        self.pod = PODBlock(pod_modes)
        self.encoder = GenEncoder(
            pod_modes, latent_size, hidden_size, num_layers, drop_prob
        )
        self.decoder = GenDecoder(
            latent_size, pod_modes, hidden_size, num_layers, drop_prob
        )
        self.register_buffer("mean", None)
        self.register_buffer("hull", None)

    @torch.no_grad()
    def fit(self, data: Tensor) -> None:
        """Fit mean shape, POD basis and hull vertices on the training shapes."""
        self.mean = data.mean(dim=0)
        centred = data - self.mean
        self.pod.fit(centred, randomized=False)
        # PODBlock keeps every mode; keep only the used ones (smaller checkpoint)
        self.pod._basis = self.pod.basis.clone()
        self.pod._std = self.pod.scaler["std"].clone()
        self.pod._mean = self.pod.scaler["mean"].clone()
        self.pod._singular_values = self.pod.singular_values.clone()
        self.hull = self.coefficients(centred)

    def coefficients(self, centred: Tensor) -> Tensor:
        """Unscaled POD coefficients of centred shapes (Euclidean in shape space)."""
        return centred @ self.pod.basis.T

    def decode_coefficients(self, latent: Tensor) -> Tensor:
        """Latent codes -> unscaled POD coefficients of the centred shape."""
        scaler = self.pod.scaler
        return self.decoder(latent) * scaler["std"] + scaler["mean"]

    def expand(self, coefficients: Tensor) -> Tensor:
        """Unscaled POD coefficients -> full shape, adding the mean back."""
        return self.mean + coefficients @ self.pod.basis

    def decode(self, latent: Tensor, project: bool = False) -> Tensor:
        """Decode latent codes; optionally project onto the data convex hull."""
        coefficients = self.decode_coefficients(latent)
        if project:
            coefficients = project_onto_hull(coefficients, self.hull)
        return self.expand(coefficients)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(latent, reconstruction)``."""
        latent = self.encoder(self.pod(x - self.mean))
        return latent, self.decode(latent)

    @torch.no_grad()
    def sample(
        self,
        n: int = 1,
        generator: torch.Generator | None = None,
        project: bool = True,
    ) -> Tensor:
        """Decode ``n`` latent codes sampled from the standard normal prior.

        With ``project`` (default) the samples are projected onto the convex
        hull of the training shapes.
        """
        latent = torch.randn(n, self.latent_size, generator=generator)
        return self.decode(latent.to(self.mean.device), project=project)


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
def constraint_errors(shapes: Tensor, reference: Tensor) -> dict[str, float]:
    """Largest violation of the two linear constraints over a set of shapes.

    ``base``: displacement of the base vertices (``z = 0`` in the reference);
    ``barycenter``: drift of the point-cloud barycenter.
    """
    points = shapes.detach().reshape(shapes.shape[0], -1, 3).double()
    reference = reference.double()
    base = reference[:, 2] <= 1e-9
    base_error = (points[:, base] - reference[base]).abs().amax()
    barycenter_error = (points.mean(dim=1) - reference.mean(dim=0)).abs().amax()
    return {"base": float(base_error), "barycenter": float(barycenter_error)}


def rms_distance(x: Tensor, y: Tensor) -> Tensor:
    """Per-point RMS distance between flattened point clouds, all pairs: ``(len(x), len(y))``."""
    return torch.cdist(x.double(), y.double()) / math.sqrt(x.shape[1] / 3)


def describe(
    data: Tensor, generated: Tensor, raw: Tensor, reference: Tensor
) -> dict[str, float]:
    """Compare data and generated shapes, and check the constraints.

    * ``spread``: RMS distance of each shape from the mean data shape;
    * ``nearest``: RMS distance of each generated shape from its closest
      training shape (for the data, closest *other* training shape). Values
      much lower than the data ones signal memorisation;
    * ``hull_gap``: RMS distance moved by the convex-hull projection;
    * constraint errors for the data, the raw decoder output and the
      projected samples.
    """
    mean = data.mean(dim=0, keepdim=True)
    spread_data = rms_distance(data, mean).squeeze(1)
    spread_generated = rms_distance(generated, mean).squeeze(1)
    nn_data = rms_distance(data, data).fill_diagonal_(float("inf")).amin(dim=1)
    nn_generated = rms_distance(generated, data).amin(dim=1)
    hull_gap = (generated - raw).double().reshape(len(raw), -1, 3)
    hull_gap = hull_gap.square().sum(dim=2).mean(dim=1).sqrt()

    report = {
        "spread_data_mean": float(spread_data.mean()),
        "spread_data_std": float(spread_data.std()),
        "spread_generated_mean": float(spread_generated.mean()),
        "spread_generated_std": float(spread_generated.std()),
        "nearest_data_mean": float(nn_data.mean()),
        "nearest_generated_mean": float(nn_generated.mean()),
        "hull_gap_mean": float(hull_gap.mean()),
    }
    for name, shapes in (("data", data), ("raw", raw), ("generated", generated)):
        for key, value in constraint_errors(shapes, reference).items():
            report[f"{key}_error_{name}"] = value

    print(
        "[eval] spread from mean shape (RMS, mean +- std) | "
        f"data: {report['spread_data_mean']:.4f} +- {report['spread_data_std']:.4f} | "
        f"generated: {report['spread_generated_mean']:.4f} +- "
        f"{report['spread_generated_std']:.4f}"
    )
    print(
        "[eval] nearest training shape (RMS) | "
        f"data: {report['nearest_data_mean']:.4f} | "
        f"generated: {report['nearest_generated_mean']:.4f} | "
        f"hull projection moved samples by {report['hull_gap_mean']:.2e}"
    )
    print(
        "[eval] max constraint error (base / barycenter) | "
        + " | ".join(
            f"{name}: {report[f'base_error_{name}']:.1e} / "
            f"{report[f'barycenter_error_{name}']:.1e}"
            for name in ("data", "raw", "generated")
        )
    )
    return report


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save_shape_grid(
    real: Tensor,
    generated: Tensor,
    reference: Tensor,
    triangles: np.ndarray,
    path: Path,
    cols: int = 4,
) -> None:
    """Top row: real shapes, bottom row: generated shapes, as shaded surfaces.

    Each triangle is coloured by the mean displacement of its vertices from
    the reference bunny and darkened by a Lambert term for a sense of depth.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    reference = reference.detach().cpu().numpy()
    real = real.detach().cpu().reshape(real.shape[0], -1, 3).numpy()
    generated = generated.detach().cpu().reshape(generated.shape[0], -1, 3).numpy()
    cols = min(cols, real.shape[0], generated.shape[0])
    shown = np.concatenate([real[:cols], generated[:cols]])
    vmax = float(np.linalg.norm(shown - reference, axis=2).max())
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=vmax)
    cmap = matplotlib.colormaps["viridis"]
    light = np.array([-0.4, -0.8, 0.6]) / np.linalg.norm([-0.4, -0.8, 0.6])

    # Tight common frame around all the shown shapes, with equal axis scales
    low, high = shown.min(axis=(0, 1)), shown.max(axis=(0, 1))
    centre, half = 0.5 * (low + high), 0.5 * float((high - low).max())

    fig = plt.figure(figsize=(3 * cols, 6.4))
    for col in range(cols):
        for row, shapes in enumerate((real, generated)):
            ax = fig.add_subplot(2, cols, row * cols + col + 1, projection="3d")
            vertices = shapes[col][triangles]  # (n_triangles, 3, 3)
            normals = np.cross(
                vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
            )
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            displacement = np.linalg.norm(shapes[col] - reference, axis=1)
            colors = cmap(norm(displacement[triangles].mean(axis=1)))
            colors[:, :3] *= (0.35 + 0.65 * np.abs(normals @ light))[:, None]
            ax.add_collection3d(
                Poly3DCollection(
                    vertices, facecolors=colors, edgecolors="none", linewidths=0
                )
            )
            ax.view_init(elev=15, azim=-60)
            ax.set_xlim(centre[0] - half, centre[0] + half)
            ax.set_ylim(centre[1] - half, centre[1] + half)
            ax.set_zlim(centre[2] - half, centre[2] + half)
            ax.set_box_aspect((1, 1, 1), zoom=1.25)
            ax.set_axis_off()
            if col == 0:
                ax.set_title("data" if row == 0 else "generated", loc="left",
                             fontsize=11)
    fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=fig.axes, shrink=0.6, pad=0.02, label="displacement from the bunny",
    )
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

    latent = latent.detach().cpu()[:max_points]
    prior = prior.detach().cpu()[:max_points]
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
    parser.add_argument(
        "--amplitude", type=float, default=0.75, help="FFD control point offsets"
    )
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
    parser.add_argument(
        "--no-projection",
        action="store_true",
        help="do not project the samples onto the convex hull of the data",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu", "auto"])
    return parser


def main(argv: list[str] | None = None) -> dict[str, float]:
    args = build_parser().parse_args(argv)
    if args.pod_modes > args.n:
        raise ValueError("--pod-modes cannot exceed the number of shapes --n")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    # 1. Data: every shape has the same base and the same barycenter
    reference_np, triangles = load_mesh()
    reference = torch.from_numpy(reference_np).float()
    data = generate_shapes(
        args.n, generator=generator, amplitude=args.amplitude,
        reference=reference_np,
    )
    spread = rms_distance(data, reference.reshape(1, -1)).squeeze(1)
    print(
        f"[data] {tuple(data.shape)} ({reference.shape[0]} points per shape) | "
        f"RMS displacement from the bunny in [{spread.min():.4f}, {spread.max():.4f}]"
    )

    # 2. Problem: an autoencoder is trained to reconstruct its own input
    problem = SupervisedProblem(data, data)

    # 3. Model: mean shape, POD basis on the centred data and hull vertices
    #    are fitted before training and stay frozen. Centring makes the base
    #    vertices identically zero, so no POD mode can move them.
    model = GenAutoencoder(
        latent_size=args.latent_size,
        pod_modes=args.pod_modes,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        drop_prob=args.drop_prob,
    )
    model.fit(data)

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

    # 6. Sample new shapes (raw decoder output and hull projection)
    trained = solver.model.cpu()
    trained.eval()
    project = not args.no_projection
    with torch.no_grad():
        latent = torch.randn(args.n, args.latent_size, generator=generator)
        coefficients = trained.decode_coefficients(latent)
        raw = trained.expand(coefficients)
        generated = (
            trained.expand(project_onto_hull(coefficients, trained.hull))
            if project
            else raw
        )
    metrics = describe(data, generated, raw, reference)

    # 7. Checkpoint in the app folder; figures and metrics in assets/
    ASSETS.mkdir(parents=True, exist_ok=True)
    checkpoint = HERE / "generative_shapes.pt"
    torch.save(trained.state_dict(), checkpoint)
    print(f"[save] checkpoint -> {checkpoint}")

    n_show = 4
    save_shape_grid(
        data[:n_show], generated[:n_show], reference, triangles,
        ASSETS / "preview.png", cols=n_show,
    )
    with torch.no_grad():
        encoded, _ = trained(data)
    save_latent_projection(
        encoded, torch.randn_like(encoded), ASSETS / "latent-space.png"
    )
    print(f"[plot] figures -> {ASSETS}")

    metrics.update(
        train_seconds=elapsed, n_shapes=float(args.n), projected=float(project)
    )
    (ASSETS / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    main()
