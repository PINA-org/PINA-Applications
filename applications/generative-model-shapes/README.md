---
title: Generative Model Learning of Shapes
category: Generative Modeling
domain: [geometry]
tags: [autoencoder, Sinkhorn divergence, POD, latent space, linear constraints, free-form deformation]
authors: [Guglielmo Padula]
summary: Learns the distribution of deformed Stanford bunnies with a POD autoencoder whose latent space is matched to a Gaussian prior by a debiased Sinkhorn divergence; every sample keeps the base and barycenter of the data exactly.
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

Industrial shapes rarely vary freely: a part must keep its mounting surface, its
volume or its centre of mass. This application shows how to make a generative
model respect such **linear geometric constraints exactly**, on every sample,
without penalty terms.

![Data (top) and generated shapes (bottom), coloured by displacement from the original bunny](assets/preview.png)

## The problem

We are given `n = 600` deformations of the
[Stanford bunny](https://graphics.stanford.edu/data/3Dscanrep/) (`56 203`
vertices, `112 402` triangles), i.e. `168 609`-dimensional vectors. All of them
share two properties:

1. **the base is fixed**: the vertices on the plane `z = 0`, where the bunny
   rests, never move;
2. **the barycenter is fixed**: the mean of the vertices is the same in every
   shape.

Both are *linear* constraints `A x = b` on the vertex coordinates.

The goal is a **sampler**: a map `g` and a latent distribution such that

```math
g(z) \sim p_{\text{shapes}}, \qquad z \sim \mathcal{N}(0, I),
```

with these requirements:

1. **the constraints hold exactly** for every generated shape, not only on
   average;
2. **no adversarial training**: the GAN game is unstable and hard to tune;
3. **one-shot sampling**: no MCMC, no ODE integration at inference time;
4. **no latent collapse**: the autoencoder must not "cheat" by encoding every
   shape at the same point and reconstructing from the decoder bias.

## Method

### 1. Data generation: constrained free-form deformation

The bunny is shifted to the origin and rescaled into `[0, 0.9]^3`. Each shape
is a free-form deformation (FFD) of it on the unit cube, with a `4 × 4 × 4`
lattice of control points:

```math
x_p \mapsto x_p + \sum_{ijk} B_i(x_{p,1})\, B_j(x_{p,2})\, B_k(x_{p,3})\, \mu_{ijk},
```

with `B` the cubic Bernstein polynomials. The FFD is written directly in NumPy
as a single `einsum`, so the whole dataset is built in one vectorised step.

- **Fixed base.** Only the `2 × 2 × 2` interior control points move; boundary
  offsets are zero. On the plane `z = 0` only `B_0(z) = 1` is non-zero, so the
  base does not move.
- **Fixed barycenter.** The barycenter shift along each axis is
  `⟨w, μ_d⟩`, with `w` the mean Bernstein weights over the vertices. The
  interior offsets are drawn uniformly in `[-0.75, 0.75)` and then corrected
  with the minimum-norm adjustment that cancels it,
  `μ_d ← μ_d − (⟨w, μ_d⟩ / ‖w‖²) w`. This is the orthogonal projection onto
  the constraint hyperplane.

The dataset is created on the fly and is fully reproducible from `--seed`.

### 2. Constraint-preserving reduction: mean + POD

Any **affine combination** `Σ λ_i x_i` with `Σ λ_i = 1` of shapes that satisfy
`A x = b` satisfies it too. The model is built so that it can only output such
combinations:

- the **mean shape** `x̄` is stored and subtracted. In the centred data
  `x_i − x̄` the base vertices are identically zero and the barycenter shift
  is zero;
- a `pina.model.block.PODBlock` with `64` modes is fitted on the centred data
  and kept frozen. Its modes are combinations of the centred shapes, so they
  inherit both homogeneous constraints;
- the decoder output is mapped back as `x̄ + Σ_k c_k φ_k`.

Every decoded shape therefore lies in the affine hull of the data and keeps
the base and the barycenter, up to floating-point round-off, whatever the
network weights. Reducing `168 609` coordinates to `64` coefficients is also
what makes training affordable.

### 3. Autoencoder

| Part | Architecture |
| --- | --- |
| Encoder | `64 → 500 → 500 → 500 → 500 → 16`, `Linear+ReLU+BatchNorm+Dropout(0.1)` |
| Latent whitening | non-affine `BatchNorm1d`, batch statistics only |
| Decoder | `16 → 500 → 500 → 500 → 500 → 64`, same blocks, linear output |
| Decoding | `mean + PODBlock` modes, then convex-hull projection (sampling only) |

The final encoder normalisation is what makes the transport problem below
well-conditioned: each latent coordinate has zero mean and unit variance over
the batch.

### 4. Matching the prior with a debiased Sinkhorn divergence

An autoencoder alone gives a latent marginal that is arbitrary: decoding a
Gaussian sample would produce garbage. PINA ships
[`SinkhornLoss`](https://pina-org.github.io/PINA/_rst/_code.html), the entropy-regularised
optimal transport cost behind Sinkhorn AutoEncoders, and we use it to push the
latent distribution onto the prior:

```math
S_\varepsilon(x, y) = \min_{\pi \in \Pi} \langle C, \pi\rangle - \varepsilon H(\pi),
\qquad C_{ij} = \lVert x_i - y_j \rVert_2^2 .
```

The plain cost is biased: `S(x, x) ≠ 0` for finite samples, so it favours
blurred marginals. We therefore minimise the **debiased** divergence, estimated
by splitting each batch in halves (`x = x_1 ∪ x_2`, `y = y_1 ∪ y_2`):

```math
D(x, y) = S_\varepsilon(x_1, y_1)
          - \tfrac{1}{2} S_\varepsilon(x_1, x_2)
          - \tfrac{1}{2} S_\varepsilon(y_1, y_2) .
```

The total objective is

```math
\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n} \lVert x_i - \hat{x}_i \rVert_2
              + \gamma \, D(z, \mathcal{N}(0, I)),
\qquad \gamma = 1 .
```

### 5. Projection onto the convex hull of the data

The affine hull keeps the constraints but is unbounded: a latent code far in
the tail of the prior can decode to an exaggerated shape. At sampling time the
POD coefficients of each sample are therefore projected onto the **convex hull
of the training shapes**,

```math
\min_{\lambda \in \Delta} \tfrac{1}{2} \lVert \lambda V - c \rVert_2^2,
```

where the rows of `V` are the POD coefficients of the `600` training shapes and
`Δ` is the probability simplex. The problem is solved with FISTA and an exact
simplex projection, working only with the `600 × 600` Gram matrix `V Vᵀ`.
Because the POD basis is orthonormal, this is the Euclidean projection in
shape space onto the hull of the POD-reconstructed data. A convex combination
is in particular affine, so the constraints still hold exactly. Pass
`--no-projection` to sample from the raw decoder.

### 6. A custom solver: `SinkhornAutoencoderSolver`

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
| `pina.model.block.PODBlock` | fitted, frozen compression of the centred shapes |
| custom `torch.nn.Module` (`GenAutoencoder`) | mean + POD + MLP autoencoder, `sample()` with hull projection |
| `pina.loss.SinkhornLoss` | entropic transport cost on the latent codes |
| custom `pina.solver.SupervisedSingleModelSolver` | reconstruction + transport loss |
| `pina.optim.TorchOptimizer` | `torch.optim.Adam` wrapper |
| `pina.Trainer` | training, batching and device management |

## Results

A default run (400 epochs, 16-dimensional latent, 64 POD modes) trains in
10–30 minutes on a 16-core CPU, depending on load, and gives the shapes in
the figure above. Distances are RMS over the vertices, in the units of the
rescaled bunny (height `0.9`):

| Quantity | Data (600 shapes) | Generated (600 samples) |
| --- | --- | --- |
| distance from the mean shape | `0.031 ± 0.006` | `0.023 ± 0.004` |
| distance to the nearest training shape | `0.020` | `0.016` |
| max base displacement | `0` | `1.5e-06` |
| max barycenter drift | `3.7e-10` | `3.6e-10` |

- **The constraints hold to single-precision round-off** on every sample,
  before and after the hull projection, with no penalty term in the loss.
- **The convex-hull projection is a small correction**: it moves the samples
  by `0.004` on average, about a sixth of their distance from the mean shape.
- **The generated family is somewhat under-dispersed**: samples are about 25%
  closer to the mean shape than the data. They are not copies of training
  shapes; they are concentrated towards the centre of the distribution, which
  is also why they sit closer to their nearest neighbour. Lowering `--gamma`
  or `--eps`, or reducing `--pod-modes`, are the first knobs to try.

The latent projection below shows the encoded shapes and the Gaussian prior
overlapping, so decoding prior samples produces valid shapes rather than
off-manifold blobs.

![Latent space of the encoded shapes versus the Gaussian prior](assets/latent-space.png)

## Run it

```bash
cd applications/generative-model-shapes
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pina-mathlab, smithers (STL reader), vtk, matplotlib
python app.py
```

The script writes the model weights to `generative_shapes.pt` next to `app.py`
(ignored by git), and the figures (`assets/preview.png`,
`assets/latent-space.png`) and `assets/metrics.json` (the numbers above) to
`assets/`. GPU users can pass `--device gpu`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--epochs` | `400` | training epochs |
| `--n` | `600` | number of shapes |
| `--amplitude` | `0.75` | range of the FFD control point offsets |
| `--latent-size` | `16` | latent dimension |
| `--pod-modes` | `64` | size of the POD basis |
| `--eps` | `2.0` | Sinkhorn entropic regularisation |
| `--gamma` | `1.0` | weight of the transport term |
| `--no-projection` | off | sample without the convex-hull projection |

## Notes and limitations

- This application started as a port of the prototype in
  [PINA PR #773](https://github.com/PINA-org/PINA/pull/773) (tutorial 25),
  which learned 2D ellipses. The transport problem is delegated to PINA's
  log-domain `SinkhornLoss`, and the debiasing is estimated from independent
  halves of the batch: `S(x, x)` on the same tensor is not a valid estimate.
- The constraints are exact because they are linear. Non-linear constraints
  (volume, surface area) are not preserved by affine combinations and would
  need a projection step of their own.
- The default `--amplitude 0.75` moves the vertices by up to about `15%` of
  the bunny height while keeping every triangle the right way out (the
  smallest triangle keeps about `40%` of its area). From about `1.5` the FFD
  starts to fold the mesh, so larger values give invalid shapes.
- The data matrix is about `400 MB` in single precision, and a default run
  peaks at about `6 GB` of memory.
- The convex hull is a conservative support: it rules out extrapolation
  beyond the training shapes, which also limits how novel the samples can be.

## References

1. Original prototype: [PINA PR #773](https://github.com/PINA-org/PINA/pull/773)
   (branch `0.3`, tutorial 25).
2. [arXiv:2308.03662](https://arxiv.org/abs/2308.03662).
3. [arXiv:1810.01118](https://arxiv.org/abs/1810.01118).
4. G. Patrini et al., *Sinkhorn AutoEncoders*, UAI 2019
   ([OpenReview](https://openreview.net/forum?id=BygNqoR9tm)).
5. The Stanford 3D Scanning Repository,
   [Stanford bunny](https://graphics.stanford.edu/data/3Dscanrep/).
