<div align="center">

# PINA Applications

**Advanced, real-world applications built with PINA — a gallery, not a tutorial.**

[PINA](https://github.com/PINA-org/PINA) &nbsp;·&nbsp; [Documentation](https://pina-org.github.io/PINA/) &nbsp;·&nbsp; [Tutorials](https://pina-org.github.io/PINA/_tutorial.html) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md) &nbsp;·&nbsp; [Code of Conduct](CODE_OF_CONDUCT.md)

</div>

---

This repository collects **complete, non-trivial applications** built with
[PINA](https://github.com/PINA-org/PINA): research pipelines, custom models and
losses, unusual solvers, real datasets. Each entry is a self-contained folder
with a write-up of the problem, the method, the PINA components involved, and the
code to reproduce it.

> **This repository is not a Python package and there is nothing to install at
> the root.** There is no shared environment: every application ships its own
> software stack (`requirements.txt`, `environment.yml`, `Dockerfile`, …) and its
> README explains how to run it. Learning material, from-scratch walkthroughs and
> beginner tutorials live in the [PINA documentation](https://pina-org.github.io/PINA/).

## What belongs here

| ✅ Advanced applications                                         | ❌ Tutorials and snippets                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------ |
| A custom `Module`, loss, solver or training loop                  | A 10-line PINN that solves the Laplace equation              |
| A full workflow on a real dataset or a research problem           | A copy of a PINA tutorial with a different title             |
| Non-obvious engineering: complex geometries, hard constraints, ROM, generative models, inverse problems | An API reference example without a problem behind it |

An application does **not** have to be a Python script. It can be a notebook, a
`py` module, a package, C++ or Julia code, or a small tool — only the `README.md`
is mandatory. The goal is to show *what PINA enables in practice*, so surprise
us.

## Browse the gallery

Every card opens the README of the application, which in turn links to its code,
its environment and (when available) a notebook you can run in Colab.

<!-- GALLERY:START -->

### Generative Modeling

<table>
<tr>
<td width="50%" valign="top">
<a href="applications/generative-model-shapes/README.md"><img src="applications/generative-model-shapes/assets/preview.png" alt="Generative Model Learning of Shapes" width="100%"></a>

<h3><a href="applications/generative-model-shapes/README.md">Generative Model Learning of Shapes</a></h3>
<sub><b>Generative Modeling</b> &middot; geometry &middot; autoencoder, Sinkhorn divergence, POD, latent space</sub>

Learns the distribution of 2D shapes with a POD autoencoder whose latent space is matched to a Gaussian prior by a debiased Sinkhorn divergence, so new shapes can be sampled in one shot.

<sub><a href="applications/generative-model-shapes/app.py">Python</a> &middot; <a href="applications/generative-model-shapes/tutorial.ipynb">Notebook</a> &middot; <a href="applications/generative-model-shapes/requirements.txt">Environment</a> &middot; <a href="https://colab.research.google.com/github/PINA-org/PINA-Applications/blob/master/applications/generative-model-shapes/tutorial.ipynb">Open in Colab</a> &middot; <a href="https://arxiv.org/abs/2308.03662">Paper</a></sub>
</td>
<td width="50%" valign="top"></td>
</tr>
</table>

<!-- GALLERY:END -->

## Anatomy of an application

```
PINA-Applications/
├── applications/
│   └── my-application/
│       ├── README.md          # required: front-matter + write-up
│       ├── app.py             # free-form: script, notebook, package, data…
│       ├── requirements.txt   # its own environment (optional but encouraged)
│       └── assets/            # figures used in the README and on the card
├── scripts/                   # standard-library tooling that builds the gallery
└── .github/                   # CI, issue/PR templates, ownership
```

Each application is isolated: it must not import from another application, and it
must not rely on files outside its own folder. This keeps every stack
reproducible and every contribution independent.

## Running an application

```bash
cd applications/<application-slug>
cat README.md          # the "Run it" section lists the exact steps
```

Readmes state the versions that were actually tested (PINA release, Python,
hardware). Nothing here is installed across applications, so different folders
can happily pin different PINA versions.

## Contributing

Adding an application takes three steps:

1. Create `applications/<kebab-case-slug>/README.md` with the front-matter and
   the write-up (template in [CONTRIBUTING.md](CONTRIBUTING.md)).
2. Add whatever code and assets you need, plus the environment declaration.
3. Run `python scripts/build_readme.py` to regenerate the gallery above (CI
   fails if it is stale) and open a pull request.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the metadata schema, the quality bar
and the review checklist.

## Roadmap

- [x] Application folders with validated YAML front-matter and a generated
      README gallery.
- [x] "Open in Colab" links for notebook entries.
- [ ] Responsive GitHub Pages gallery (cards → rendered application pages, tag
      and category filters, search).

## License

Released under the [MIT License](LICENSE). Every application keeps the license of
its own content; check the application README when in doubt.
