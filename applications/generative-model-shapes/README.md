---
title: Generative Model Learning of Shapes
category: Generative Modeling
domain: [geometry]
tags: [autoencoder, Sinkhorn divergence, POD, latent space]
authors: [Guglielmo Padula]
summary: Learns the distribution of 2D shapes with a POD autoencoder whose latent space is matched to a Gaussian prior by a debiased Sinkhorn divergence, so new shapes can be sampled in one shot.
outputs: [app.py, tutorial.ipynb]
environment: requirements.txt
preview: assets/preview.png
paper: https://arxiv.org/abs/2308.03662
pina_version: ">=0.3"
date: 2026-03-03
---

# Generative Model Learning of Shapes

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINA-org/PINA-Applications/blob/master/applications/generative-model-shapes/tutorial.ipynb)

A **generative surrogate for geometries**: instead of predicting one output for
one input, the model learns a *probability distribution over shapes* and draws
new, plausible shapes on demand. Samplers of this kind are the missing piece of
shape-optimisation and uncertainty-quantification pipelines, e.g. Bayesian
inverse problems whose unknown is a geometry rather than a field.

![Data (top) and generated shapes (bottom)](assets/preview.png)

## The problem

We are given `n = 600` ellipses. Each one is the image of the unit circle under
a random linear map

```math
A = \frac{2\,(I + M)}{\lVert I + M \rVert_F},
\qquad M \in [-0.4, 0.4]^{2 \times 2},
```

so the ellipses are centred in the origin, have semi-axes in roughly
`[0.5, 1.5]`, and span every orientation. Every shape is stored as `100` contour
points, i.e. a `200`-dimensional vector.

The goal is a **sampler**: a map `g` and a latent distribution such that

```math
g(z) \sim p_{\text{shapes}}, \qquad z \sim \mathcal{N}(0, I),
```

with three constraints:

1. **no adversarial training** — the GAN game is unstable and hard to tune;
2. **one-shot sampling** — no MCMC, no ODE integration at inference time;
3. **no latent collapse** — the autoencoder must not "cheat" by encoding every
   shape at the same point and reconstructing from the decoder bias.

## Method

### 1. Data generation

`generate_shapes` draws the random matrices `M` and applies them to a reference
contour with `torch.einsum`: the dataset is created on the fly and is fully
reproducible from `--seed`.

### 2. POD compression

A `pina.model.block.PODBlock` with `64` modes is fitted on the data before
training and kept frozen. It maps the `200`-dimensional contours to `64` POD
coefficients (scaled to unit variance by the block itself), which is both a
strong regulariser and a `3×` cheaper network input.

### 3. Autoencoder

| Part | Architecture |
| --- | --- |
| Encoder | `64 → 500 → 500 → 500 → 500 → 16`, `Linear+ReLU+BatchNorm+Dropout(0.1)` |
| Latent whitening | non-affine `BatchNorm1d`, batch statistics only |
| Decoder | `16 → 500 → 500 → 500 → 500 → 64`, same blocks, linear output |
| Decoding | `PODBlock.expand` + barycenter projection |

The final encoder normalisation is what makes the transport problem below
well-conditioned: each latent coordinate has zero mean and unit variance over
the batch. The **barycenter projector** re-centres every decoded contour in the
origin — a hard inductive bias taken from the data, applied outside the network.

### 4. Matching the prior with a debiased Sinkhorn divergence

An autoencoder alone gives a latent marginal that is arbitrary: decoding a
Gaussian sample would produce garbage. PINA ships
[`SinkhornLoss`](https://pina-org.github.io/PINA/_rst/_code.html) — the entropy-regularised
optimal transport cost behind Sinkhorn AutoEncoders — and we use it to push the
latent distribution onto the prior:

```math
S_\varepsilon(x, y) = \min_{\pi \in \Pi} \langle C, \pi\rangle - \varepsilon H(\pi),
\qquad C_{ij} = \lVert x_i - y_j \rVert_2^2 .
```

The plain cost is biased: `S(x, x) \neq 0` for finite samples, so it favours
blurred marginals. We therefore minimise the **debiased** divergence, estimated
by splitting each batch in halves (`x = x_1 ∪ x_2`, `y = y_1 ∪ y_2`):

```math
D(x, y) = S_\varepsilon(x_1, y_1)
          - \tfrac{1}{2} S_\varepsilon(x_1, x_2)
          - \tfrac{1}{2} S_\varepsilon(y_1, y_2) .
```

Splitting the batch is not only statistically cleaner, it is also ~25% cheaper
than three full-size transport problems. With `ε = 2` (squared latent
distances) the log-domain iterations of `SinkhornLoss` converge in fewer than 10
steps, so `iterations=25` is a safe margin.

The total objective is

```math
\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n} \lVert x_i - \hat{x}_i \rVert_2
              + \gamma \, D(z, \mathcal{N}(0, I)),
\qquad \gamma = 1 .
```

### 5. A custom solver: `SinkhornAutoencoderSolver`

PINA's supervised solvers compare `model(input)` with `target` pointwise, which
cannot express a loss that depends on the latent codes and on a whole
distribution. Instead of writing a training loop from scratch, the application
overrides the per-condition hook `_compute_condition_loss` and keeps everything
else (optimiser, scheduler, batching, device placement, logging, weighting):

```python
class SinkhornAutoencoderSolver(SupervisedSingleModelSolver):
    def _compute_condition_loss(self, condition, data, batch_idx):
        data = self._prepare_condition_data(data=data)
        latent, reconstruction = self.forward(data["input"])
        prior = torch.randn_like(latent)
        reconstruction_loss = torch.linalg.norm(
            reconstruction - data["target"], dim=1
        ).mean()
        return reconstruction_loss + self.sinkhorn_weight * self.sinkhorn(latent, prior)
```

The model itself returns the pair `(latent, reconstruction)`; the solver is what
makes that pair usable inside PINA's machinery.

### PINA components used

| Component | Role |
| --- | --- |
| `pina.problem.zoo.SupervisedProblem` | the dataset (`input = target = shapes`) |
| `pina.model.block.PODBlock` | fitted, frozen compression of the contours |
| custom `torch.nn.Module` (`GenAutoencoder`) | POD + MLP autoencoder, `sample()` method |
| `pina.loss.SinkhornLoss` | entropic transport cost on the latent codes |
| custom `pina.solver.SupervisedSingleModelSolver` | reconstruction + transport loss |
| `pina.optim.TorchOptimizer` | `torch.optim.Adam` wrapper |
| `pina.Trainer` | training, batching and device management |

## Results

A 400-epoch run (`--epochs 400`, 16-dimensional latent) takes about **3 minutes
on a 4-core laptop CPU** (2 threads) and produces the shapes in the card above.
The generated distribution matches the data at the level of its low-order shape
descriptors — the semi-axes of the best-fit ellipse of every sample:

| Descriptor | Data (600 shapes) | Generated (600 samples) |
| --- | --- | --- |
| major semi-axis | `1.85 ± 0.14` | `1.76 ± 0.15` |
| minor semi-axis | `0.65 ± 0.37` | `0.72 ± 0.31` |

The generated family is slightly less dispersed and a touch rounder than the
data: some of the extreme aspect ratios are under-represented. The orientation
is learned as well — generated ellipses span every angle, as in the data. The
latent projection below shows why the transport term matters: the encoded
shapes and the Gaussian prior overlap, so decoding prior samples produces
valid shapes rather than off-manifold blobs.

![Latent space of the encoded shapes versus the Gaussian prior](assets/latent-space.png)

## Run it

```bash
cd applications/generative-model-shapes
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pina-mathlab + matplotlib
python app.py --plot                     # ~3 min on a laptop CPU
```

The script writes `outputs/generative_shapes.pt` (model weights),
`outputs/metrics.json` (the numbers above) and, with `--plot`, refreshes
`assets/preview.png` and `assets/latent-space.png`.

Tested with `pina-mathlab 0.3.2`, Python 3.13, PyTorch 2.9 on CPU with 2
threads. GPU users can pass `--device gpu`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--epochs` | `400` | training epochs |
| `--n` | `600` | number of shapes |
| `--latent-size` | `16` | latent dimension |
| `--pod-modes` | `64` | size of the POD basis |
| `--eps` | `2.0` | Sinkhorn entropic regularisation |
| `--gamma` | `1.0` | weight of the transport term |
| `--plot` | off | refresh the figures in `assets/` |

## Notes, limitations and differences from the prototype

- This application is a cleaned-up, reproducible port of the prototype in
  [PINA PR #773](https://github.com/PINA-org/PINA/pull/773) (tutorial 25). The
  method is unchanged; the implementation is not:
  - the prototype's Sinkhorn routine updated the dual variables with the cost
    matrix `C` instead of the kernel `K = exp(-C/ε)`, used the wrong shapes for
    `u` and `v`, and mixed them in the transport plan; here the transport
    problem is delegated to PINA's log-domain `SinkhornLoss`, which is stable
    and tested;
  - the debiasing is now estimated from independent halves of the batch instead
    of `S(x, x)` on the same tensor (which is identically zero) — the prototype's
    two correction terms did nothing;
  - the loss is normalised per sample, and the data generation, seeding, CLI,
    checkpointing and figures are scripted;
  - the PINA API follows the 0.3 line (`SupervisedSingleModelSolver`, the
    `_compute_condition_loss` hook) instead of the 0.2 tuple-loss pattern.
- The latent dimension is a knob worth exploring: `16` keeps the transport
  problem cheap and the prior match tight, while the prototype's `64`
  (`--latent-size 64`) reaches a similar match at the same budget but is slower
  per epoch and harder to sample from.
- `ε` and the number of Sinkhorn iterations are fixed per run; annealing them
  would sharpen the match at the end of training.
- The data are synthetic and nested (every shape is an ellipse), which makes
  sampling forgiving. Moving to letters or airfoils is the natural next test.
- The shapes are reconstructed from a 64-mode POD basis: this is what makes the
  application cheap, but it would limit fidelity for families with fine details.

## References

1. Original prototype: [PINA PR #773](https://github.com/PINA-org/PINA/pull/773)
   (branch `0.3`, tutorial 25).
2. [arXiv:2308.03662](https://arxiv.org/abs/2308.03662).
3. [arXiv:1810.01118](https://arxiv.org/abs/1810.01118).
4. G. Patrini et al., *Sinkhorn AutoEncoders*, UAI 2019
   ([OpenReview](https://openreview.net/forum?id=BygNqoR9tm)).
