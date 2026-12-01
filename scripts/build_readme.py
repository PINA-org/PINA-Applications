"""Regenerate the application gallery embedded in README.md.

    python scripts/build_readme.py           # rewrite the gallery block
    python scripts/build_readme.py --check   # fail if the block is stale

The gallery lives between ``<!-- GALLERY:START -->`` and ``<!-- GALLERY:END -->``
in ``README.md``; everything outside those markers is never touched. Each card
links to the ``README.md`` of its application, so the GitHub landing page and
the (future) website share the same source of truth.

Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

import gallery

START = "<!-- GALLERY:START -->"
END = "<!-- GALLERY:END -->"


def render(readme_text: str, apps: list[gallery.Application]) -> str:
    if START not in readme_text or END not in readme_text:
        raise gallery.GalleryError(
            f"README.md must contain the markers {START} and {END}"
        )
    head, rest = readme_text.split(START, 1)
    _, tail = rest.split(END, 1)
    body = gallery.render_gallery(apps)
    return f"{head}{START}\n\n{body}\n\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write, exit with 1 if the gallery is out of date",
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    readme = root / "README.md"

    apps, errors, warnings = gallery.validate_all(root)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        print(f"\n{len(errors)} error(s), README left untouched", file=sys.stderr)
        return 1

    current = readme.read_text(encoding="utf-8")
    try:
        updated = render(current, apps)
    except gallery.GalleryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.check:
        if updated != current:
            print("error: README gallery is out of date.", file=sys.stderr)
            print(
                "  run `python scripts/build_readme.py` and commit the result.",
                file=sys.stderr,
            )
            diff = difflib.unified_diff(
                current.splitlines(),
                updated.splitlines(),
                fromfile="README.md (committed)",
                tofile="README.md (generated)",
                lineterm="",
                n=2,
            )
            print("\n".join(diff), file=sys.stderr)
            return 1
        print(f"README gallery is up to date ({len(apps)} application(s)).")
        return 0

    if updated != current:
        readme.write_text(updated, encoding="utf-8")
        print(f"README gallery updated ({len(apps)} application(s)).")
    else:
        print(f"README gallery already up to date ({len(apps)} application(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
