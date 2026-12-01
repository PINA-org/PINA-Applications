---
title: Generative Model Learning of Shapes
description: Sampling new 2D shapes from a POD autoencoder whose latent space is matched to a Gaussian prior by a debiased Sinkhorn divergence.
---

Learn the **distribution of 2D shapes** and draw new, plausible ones on demand.

![Data (top) and generated shapes (bottom)](assets/preview.png)

## The idea

A POD block compresses each 200-point contour to 64 modes, an MLP autoencoder
learns a 16-dimensional latent space, and a **debiased Sinkhorn divergence**
pushes the latent distribution onto a standard normal — no adversarial training.
Sampling a new shape is then a single decoder pass on `z ~ N(0, I)`.

## PINA components

- `pina.model.block.PODBlock` — fitted, frozen compression of the contours;
- `pina.loss.SinkhornLoss` — entropic transport on the latent codes;
- custom `SupervisedSingleModelSolver` — reconstruction + transport loss;
- `pina.Trainer` — training loop, batching and device management.

## Results

Best-fit ellipse semi-axes: data `1.85 ± 0.14 × 0.65 ± 0.37`, generated
`1.76 ± 0.15 × 0.72 ± 0.31`, after about three minutes of CPU training.

[Read the full write-up](README.md) · [`app.py`](app.py) ·
[`tutorial.ipynb`](tutorial.ipynb)
