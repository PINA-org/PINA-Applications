"""Discover, validate and render the PINA-Applications gallery.

Standard library only: contributors and CI need no installation to run it.

    python scripts/gallery.py            # list applications and validate them
    python scripts/build_gallery.py            # regenerate gallery.md + README
    python scripts/build_gallery.py --check    # CI: is the gallery up to date?
    python scripts/build_site.py               # regenerate the VitePress content

Each application lives in ``applications/<slug>/`` and *must* contain a
``README.md`` starting with a YAML front-matter block::

    ---
    title: Generative Model Learning of Shapes
    category: Generative Modeling
    domain: [geometry]
    tags: [autoencoder, Sinkhorn divergence, POD]
    authors: [Guglielmo Padula]
    summary: One sentence shown on the gallery card.
    outputs: [app.py, tutorial.ipynb]
    environment: requirements.txt
    preview: assets/preview.png
    paper: https://arxiv.org/abs/2308.03662
    pina_version: ">=0.3"
    date: 2026-03-03
    ---

Only the YAML subset needed above is supported (scalars, quoted strings,
``[a, b]`` flow lists and ``- item`` block lists). Anything else is rejected
with an explicit error instead of being silently ignored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO_URL = "https://github.com/PINA-org/PINA-Applications"
REPO_BLOB = f"{REPO_URL}/blob/master"
APPS_DIRNAME = "applications"

#: Ordered vocabulary of categories, mirroring the PINA tutorial taxonomy and
#: extended with the application-oriented ones.
CATEGORIES = (
    "Physics-Informed Neural Networks",
    "Neural Operator Learning",
    "Supervised Learning",
    "Generative Modeling",
    "Inverse Problems",
    "Reduced Order Modeling",
)

#: Optional free-text fields, rendered in this order on the cards.
OPTIONAL_FIELDS = (
    "domain",
    "tags",
    "authors",
    "outputs",
    "environment",
    "preview",
    "paper",
    "demo",
    "pina_version",
)
REQUIRED_FIELDS = ("title", "category", "summary", "date")

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_SUMMARY_LENGTH = 240

FILE_LABELS = {
    ".py": "Python",
    ".ipynb": "Notebook",
    ".jl": "Julia",
    ".cpp": "C++",
    ".cu": "CUDA",
    ".f90": "Fortran",
    ".yaml": "Environment",
    ".yml": "Environment",
    ".txt": "Requirements",
    ".sh": "Script",
}


class GalleryError(Exception):
    """Raised when an application (or its metadata) is malformed."""


# --------------------------------------------------------------------------- #
# Front-matter parsing
# --------------------------------------------------------------------------- #
def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _parse_scalar(raw: str, *, where: str) -> str | list[str]:
    raw = raw.strip()
    if not raw:
        return ""
    if raw.startswith("["):
        if not raw.endswith("]"):
            raise GalleryError(f"{where}: unterminated inline list '{raw}'")
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_unquote(item) for item in inner.split(",") if item.strip()]
    if raw.startswith(("{", "|", ">")):
        raise GalleryError(
            f"{where}: unsupported YAML value '{raw}' (only scalars, "
            "[flow, lists] and '- block' lists are allowed)"
        )
    return _unquote(raw)


def parse_front_matter(text: str, *, where: str = "<string>") -> tuple[dict, str]:
    """Split a Markdown document into ``(metadata, body)``.

    ``where`` is only used to produce readable error messages.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise GalleryError(
            f"{where}: missing front-matter, the file must start with '---'"
        )
    try:
        end = next(
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == "---"
        )
    except StopIteration:
        raise GalleryError(f"{where}: front-matter is never closed with '---'")

    metadata: dict[str, str | list[str]] = {}
    block_key: str | None = None
    for offset, line in enumerate(lines[1:end], start=2):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line[0] in " \t":
            if not stripped.startswith("- ") or block_key is None:
                raise GalleryError(
                    f"{where}:{offset}: unexpected indented line '{stripped}'"
                )
            item = _unquote(stripped[2:])
            current = metadata[block_key]
            if not isinstance(current, list):
                raise GalleryError(
                    f"{where}:{offset}: cannot append to scalar field '{block_key}'"
                )
            current.append(item)
            continue
        if ":" not in line:
            raise GalleryError(f"{where}:{offset}: expected 'key: value'")
        key, _, raw = line.partition(":")
        key = key.strip()
        if not key:
            raise GalleryError(f"{where}:{offset}: empty field name")
        if key in metadata:
            raise GalleryError(f"{where}:{offset}: duplicate field '{key}'")
        if raw.strip():
            metadata[key] = _parse_scalar(raw, where=f"{where}:{offset}")
            block_key = None
        else:
            metadata[key] = []
            block_key = key

    return metadata, "\n".join(lines[end + 1 :]).strip()


# --------------------------------------------------------------------------- #
# Application model
# --------------------------------------------------------------------------- #
@dataclass
class Application:
    """One gallery entry, parsed from ``applications/<slug>/README.md``."""

    slug: str
    directory: Path
    readme: Path
    meta: dict[str, str | list[str]]
    body: str

    def text(self, field: str) -> str:
        value = self.meta.get(field, "")
        if isinstance(value, list):
            return ", ".join(value)
        return value

    def items(self, field: str) -> list[str]:
        value = self.meta.get(field, [])
        return value if isinstance(value, list) else [value] if value else []

    @property
    def title(self) -> str:
        return self.text("title")

    @property
    def category(self) -> str:
        return self.text("category")

    @property
    def summary(self) -> str:
        return self.text("summary")

    @property
    def date(self) -> dt.date:
        return dt.date.fromisoformat(self.text("date"))

    def relative(self, path: str) -> str:
        """Path relative to the repository root, POSIX-style."""
        return f"{APPS_DIRNAME}/{self.slug}/{path}"

    def rendered_outputs(self) -> list[tuple[str, str]]:
        """``(label, repository-relative path)`` for every declared output."""
        result = []
        for path in self.items("outputs"):
            label = FILE_LABELS.get(Path(path).suffix.lower(), "File")
            result.append((label, self.relative(path)))
        return result

    def colab_link(self) -> str | None:
        for path in self.items("outputs"):
            if Path(path).suffix.lower() == ".ipynb":
                return (
                    "https://colab.research.google.com/github/"
                    f"{REPO_URL.removeprefix('https://github.com/')}/"
                    f"blob/master/{self.relative(path)}"
                )
        return None


def read_application(root: Path, slug: str) -> Application:
    directory = root / APPS_DIRNAME / slug
    readme = directory / "README.md"
    if not directory.is_dir():
        raise GalleryError(f"{directory}: not a directory")
    if not readme.is_file():
        raise GalleryError(f"{readme}: every application needs a README.md")
    meta, body = parse_front_matter(
        readme.read_text(encoding="utf-8"), where=str(readme.relative_to(root))
    )
    return Application(slug=slug, directory=directory, readme=readme, meta=meta, body=body)


def discover(root: Path) -> list[Application]:
    """Load every application, ordered like the gallery is rendered."""
    apps_dir = root / APPS_DIRNAME
    if not apps_dir.is_dir():
        return []
    slugs = sorted(
        path.name
        for path in apps_dir.iterdir()
        if path.is_dir() and not path.name.startswith((".", "_"))
    )
    return [read_application(root, slug) for slug in slugs]


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(app: Application) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)`` for a single application."""
    errors: list[str] = []
    warnings: list[str] = []

    if not SLUG_RE.match(app.slug):
        errors.append(
            f"folder '{app.slug}' must be kebab-case (lowercase letters, digits, dashes)"
        )

    allowed = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
    for field in sorted(set(app.meta) - allowed):
        errors.append(
            f"unknown front-matter field '{field}' (allowed: {', '.join(sorted(allowed))})"
        )
    for field in REQUIRED_FIELDS:
        if not app.text(field):
            errors.append(f"missing required field '{field}'")

    if app.category and app.category not in CATEGORIES:
        errors.append(
            f"category '{app.category}' is not in the vocabulary\n"
            "      allowed: " + " | ".join(CATEGORIES)
        )
    if app.text("date"):
        try:
            date = app.date
        except ValueError:
            errors.append(f"date '{app.text('date')}' is not ISO (YYYY-MM-DD)")
        else:
            if date > dt.date.today():
                warnings.append(f"date {date} is in the future")
    if len(app.summary) > MAX_SUMMARY_LENGTH:
        errors.append(
            f"summary is {len(app.summary)} characters, keep it under "
            f"{MAX_SUMMARY_LENGTH}"
        )
    if app.summary and not app.summary.endswith((".", "!", "?")):
        warnings.append("summary should be a full sentence ending with a period")

    for field in ("outputs",):
        value = app.meta.get(field, [])
        if value and not isinstance(value, list):
            errors.append(f"'{field}' must be a list of repository-relative paths")
    for field in ("title", "summary", "date", "pina_version"):
        if isinstance(app.meta.get(field), list):
            errors.append(f"'{field}' must be a scalar, not a list")

    for path in app.items("outputs"):
        if (app.directory / path).is_file():
            continue
        errors.append(f"declared output '{path}' does not exist")

    environment = app.text("environment")
    if environment and not (app.directory / environment).is_file():
        errors.append(f"declared environment file '{environment}' does not exist")

    preview = app.text("preview")
    if preview:
        if not (app.directory / preview).is_file():
            errors.append(f"preview image '{preview}' does not exist")
    else:
        warnings.append("no 'preview' image, the card will be text-only")

    for field in ("paper", "demo"):
        link = app.text(field)
        if link and not link.startswith(("http://", "https://")):
            errors.append(f"'{field}' must be an absolute URL")

    if len(app.body) < 400:
        warnings.append("README body looks very short for an application write-up")

    return errors, warnings


def validate_all(root: Path) -> tuple[list[Application], list[str], list[str]]:
    apps = discover(root)
    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[str, str] = {}
    for app in apps:
        app_errors, app_warnings = validate(app)
        errors.extend(f"{app.slug}: {message}" for message in app_errors)
        warnings.extend(f"{app.slug}: {message}" for message in app_warnings)
        if app.title in seen:
            errors.append(
                f"{app.slug}: duplicate title already used by '{seen[app.title]}'"
            )
        seen[app.title] = app.slug
    return apps, errors, warnings


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def sort_key(app: Application) -> tuple[int, dt.date, str]:
    rank = CATEGORIES.index(app.category) if app.category in CATEGORIES else len(CATEGORIES)
    try:
        date = app.date
    except ValueError:
        date = dt.date.min
    return (rank, -date.toordinal(), app.slug)


def _card_cell(app: Application) -> str:
    href = app.relative("README.md")
    lines = ['<td width="50%" valign="top">']
    if app.text("preview"):
        lines += [
            f'<a href="{href}"><img src="{app.relative(app.text("preview"))}" '
            f'alt="{app.title}" width="100%"></a>',
            "",
        ]
    lines.append(f"<h3><a href=\"{href}\">{app.title}</a></h3>")

    meta = [f"<b>{app.category}</b>"]
    meta += app.items("domain")
    if app.items("tags"):
        meta.append(", ".join(app.items("tags")))
    lines += [f"<sub>{' &middot; '.join(meta)}</sub>", "", app.summary, ""]

    links = [f'<a href="{path}">{label}</a>' for label, path in app.rendered_outputs()]
    if app.text("environment"):
        links.append(
            f'<a href="{app.relative(app.text("environment"))}">Environment</a>'
        )
    colab = app.colab_link()
    if colab:
        links.append(f'<a href="{colab}">Open in Colab</a>')
    for field, label in (("paper", "Paper"), ("demo", "Demo")):
        if app.text(field):
            links.append(f'<a href="{app.text(field)}">{label}</a>')
    lines += [f"<sub>{' &middot; '.join(links)}</sub>", "</td>"]
    return "\n".join(lines)


def render_gallery(apps: Iterable[Application]) -> str:
    """Render every application as a card grid, grouped by category."""
    ordered = sorted(apps, key=sort_key)
    blocks: list[str] = []
    for category in CATEGORIES:
        group = [app for app in ordered if app.category == category]
        if not group:
            continue
        blocks.append(f"### {category}")
        blocks.append("")
        rows = []
        for index in range(0, len(group), 2):
            pair = group[index : index + 2]
            cells = [_card_cell(app) for app in pair]
            if len(cells) == 1:
                cells.append('<td width="50%" valign="top"></td>')
            rows.append("<table>\n<tr>\n" + "\n".join(cells) + "\n</tr>\n</table>")
        blocks.append("\n".join(rows))
        blocks.append("")
    return "\n".join(blocks).strip()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def report(root: Path, stream=sys.stdout) -> int:
    apps, errors, warnings = validate_all(root)
    for app in sorted(apps, key=sort_key):
        print(f"  {app.category:<32} {app.slug}", file=stream)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    status = "ok" if not errors else f"{len(errors)} error(s)"
    print(f"\n{len(apps)} application(s), {status}", file=stream)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args(argv)
    return report(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
