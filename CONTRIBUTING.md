# Contributing an application

Thanks for wanting to showcase what PINA can do! This repository is a gallery of
**advanced applications**, not a tutorials collection: entries should be
something a reader could point at and say *"this is a real problem solved with
PINA"*.

If you want to teach how PINA works, the right place is the
[PINA tutorials](https://pina-org.github.io/PINA/_tutorial.html) instead.

## Is my idea in scope?

An application belongs here if **at least two** of these are true:

- it defines a custom `Module`, loss, solver, or training pipeline;
- it extends or combines PINA components in a non-obvious way (custom domains,
  hard constraints, multi-stage training, ensembles…);
- it targets a real dataset, a research problem, or a published paper;
- it produces something useful beyond a toy metric (a ROM, a surrogate, a
  sampler, a detector, an inverse estimate…).

It is **out of scope** if it is a variation of an existing tutorial, a bare API
example, or a numbered walkthrough. When in doubt, open an issue with the
[application idea template](.github/ISSUE_TEMPLATE/submit-application.yml)
before writing code.

## Repository rules

1. **One folder per application**, named `applications/<kebab-case-slug>/`.
2. **`README.md` is the only mandatory file.** Everything else (scripts,
   notebooks, packages, data loaders, C++/Julia code, `Dockerfile`…) is free.
3. **No repository-level dependencies.** This repository is not a package and
   has no shared environment. Every application brings its own stack
   (`requirements.txt`, `environment.yml`, …) and itself must be installable and
   runnable from its own folder.
4. **No cross-imports** between applications, and no reliance on files outside
   your application folder.
5. Keep the folder *small*: no datasets or checkpoints in git. Download or
   generate them at runtime, and let the `.gitignore` handle the artefacts.

## Step 1 — Create the folder and the README

```text
applications/my-application/
├── README.md            # required
├── site.md              # optional: page shown on the website
├── app.py               # or notebook.ipynb, or a package...
├── requirements.txt     # your environment
└── assets/preview.png   # card image + figures used by the README
```

`README.md` must start with a YAML front-matter block (see the schema below)
followed by the write-up. Use this template:

````markdown
---
title: My Advanced Application
category: Supervised Learning
domain: [fluid dynamics]
tags: [custom loss, graph neural network]
authors: [Your Name]
summary: One sentence (at most 240 characters) describing what the application does and why it is interesting.
outputs: [app.py]
environment: requirements.txt
preview: assets/preview.png
paper: https://arxiv.org/abs/0000.00000
pina_version: ">=0.3"
date: 2026-11-30
---

# My Advanced Application

## Overview

What the application does, in two or three paragraphs, and why it is
interesting. Mention the original paper or dataset if there is one.

## The problem

The mathematical or engineering problem: what is given, what must be
predicted/estimated/optimised, which assumptions hold.

## Method

The pipeline, including the parts that are specific to this application:
architecture, loss, constraints, training strategy. Figures and equations are
welcome (LaTeX `$...$` is fine).

## PINA components used

| Component | Why |
| --- | --- |
| `pina.problem.zoo.SupervisedProblem` | data container |
| custom `pina.solver` subclass | loss that depends on the latent code |

## Results

Quantitative and visual results: error metrics, comparison with a baseline,
plots. Explain how long training takes and on which hardware.

## Run it

```bash
cd applications/my-application
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py --epochs 300 --plot
```

State the exact versions you tested (PINA, Python, CPU/GPU) and the expected
runtime.

## Notes and limitations

Known limitations, ideas for extensions, differences from the original paper.

## References

1. Author, *Title*, Journal/arXiv, year. URL.
````

The [generative-model-shapes application](applications/generative-model-shapes/README.md)
is a complete example of this structure.

### Website page (optional)

The README is what readers see on GitHub; the website can show something
shorter and more visual. Add a `site.md` next to the README and it becomes the
application page on the gallery site — if the file is absent, the README is
rendered instead. A typical `site.md` is one screen long: a teaser image, the
idea in a few lines, the PINA components used, the headline result, and a link
to the full write-up.

```markdown
---
title: My Advanced Application          # optional, defaults to the README title
description: One line shown in the browser tab and in search results.
---

Learn **something useful** from data, in one screen.

![Teaser](assets/preview.png)

## PINA components

- `pina.model.block.PODBlock` — ...
- custom `pina.SupervisedSingleModelSolver` — ...

[Read the full write-up](README.md) · [`app.py`](app.py)
```

Relative images and links work as in the README: images are bundled into the
site, links to files (including `README.md`) open on GitHub.

## Step 2 — Fill the metadata

| Field | Required | Type | Meaning |
| --- | --- | --- | --- |
| `title` | yes | string | Card title, unique across the gallery. Title case. |
| `category` | yes | string | One of the categories listed below. |
| `summary` | yes | string | One sentence (≤ 240 characters) shown on the card. |
| `date` | yes | `YYYY-MM-DD` | First public version of the application. |
| `domain` | no | list | Application domain(s), free text: `fluid dynamics`, `biomechanics`… |
| `tags` | no | list | Techniques and keywords: `graph neural network`, `Sinkhorn`… |
| `authors` | no | list | People to credit, GitHub handles welcome. |
| `outputs` | no | list | Entry points, repository-relative (`app.py`, `notebook.ipynb`). |
| `environment` | no | path | Environment file, e.g. `requirements.txt`. |
| `preview` | no | path | Card image (see below); a text-only card is used if absent. |
| `paper` | no | URL | Original publication. |
| `demo` | no | URL | Video, live demo, Hugging Face Space… |
| `pina_version` | no | string | PINA version range you support, e.g. `">=0.3"`. |

Categories (the list lives in `scripts/gallery.py`):

- Physics-Informed Neural Networks
- Neural Operator Learning
- Supervised Learning
- Generative Modeling
- Inverse Problems
- Reduced Order Modeling

Front-matter is parsed by a small standard-library parser: plain scalars, quoted
scalars, `[flow, lists]` and `- block` lists are supported, nothing else. Unknown
fields are rejected so that typos surface immediately.

### Card preview

- `preview` should be a **PNG, roughly 2:1** (e.g. 1600×800), under ~500 KB,
  with real content from your application (results, samples, a diagram). It is
  displayed with `width="100%"` in the README and will be used by the website.
- It is the first thing a reader sees: prefer results over screenshots of code.

## Step 3 — Regenerate the gallery and open a pull request

```bash
python scripts/gallery.py                # list and validate every application
python scripts/build_gallery.py          # regenerate gallery.md + README gallery
python scripts/build_gallery.py --check  # what CI runs

python scripts/build_site.py             # regenerate the website content
cd site && npm install && npm run dev    # preview it (optional)
```

Both scripts are standard-library only: no installation needed. They produce
two generated artefacts: `gallery.md` (the card gallery) and the region of
`README.md` between `<!-- GALLERY:START -->` and `<!-- GALLERY:END -->`, which
is an import of `gallery.md` (GitHub has no include directive). Never edit
either of them by hand — the rest of `README.md` is yours to edit freely.
Commit both files in your pull request.

Then open a pull request using the template. A reviewer will check:

- [ ] the README explains problem, method and results, and shows how to run it;
- [ ] the code runs from a clean environment created from the declared files;
- [ ] metadata is valid and the gallery is regenerated;
- [ ] the optional `site.md` (if present) makes a good one-page summary;
- [ ] no datasets, checkpoints, logs or large binaries are committed;
- [ ] the application is advanced and does not duplicate a PINA tutorial.

## Licensing

The repository is MIT-licensed. By submitting an application you agree to
publish it under the same license, or to state a compatible license in the
application README.

By participating you also agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
