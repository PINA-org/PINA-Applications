---
title: Generative Model Learning of Shapes
description: Sampling new 3D bunny shapes from a POD autoencoder whose latent space is matched to a Gaussian prior by a debiased Sinkhorn divergence, with the base and barycenter of the data kept exactly.
---

Learn the **distribution of 3D shapes** and draw new, plausible ones on demand,
while every sample keeps the **fixed base and barycenter** of the data.

![Data (top) and generated shapes (bottom)](assets/preview.png)

## The idea

The data are 600 free-form deformations of the Stanford bunny (56 203
vertices), all with the same base and barycenter. The mean shape is subtracted
and a POD block compresses the centred shapes to 64 modes, so every decoded
shape is an affine combination of the data and inherits these **linear
constraints exactly**. An MLP autoencoder learns a 16-dimensional latent space,
and a **debiased Sinkhorn divergence** pushes it onto a standard normal, with no
adversarial training. A new shape is one decoder pass on `z ~ N(0, I)`, then a
projection onto the **convex hull of the training shapes**.

## PINA components

- `pina.model.block.PODBlock`: fitted, frozen compression of the centred shapes;
- `pina.loss.SinkhornLoss`: entropic transport on the latent codes;
- custom `SupervisedSingleModelSolver`: reconstruction + transport loss;
- `pina.Trainer`: training loop, batching and device management.

## Results

Every generated bunny keeps the base and the barycenter of the data to
single-precision round-off (`1.5e-06` and `3.6e-10`). The samples are somewhat
under-dispersed: their RMS distance from the mean shape is `0.023 ± 0.004`,
against `0.031 ± 0.006` for the data, after 400 epochs on a CPU.

[Read the full write-up](README.md) · [`app.py`](app.py) ·
[`tutorial.ipynb`](tutorial.ipynb)
