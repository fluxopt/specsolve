"""Whether a pull request has the area label it owes.

    git diff --name-only HEAD^1 HEAD | python -m tools.labels '<the labels, as GitHub's JSON>'

Reads the changed files from standard input. Standard library only, because the
workflow runs it on the runner's own Python.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

PREFIX = 'area:'
PACKAGE = 'src/'
PAGE = 'https://github.com/fluxopt/specsolve/labels'


def area_fault(labels: Sequence[Mapping[str, str | None]], files: Iterable[str]) -> str | None:
    """Why a pull request with *labels* that changes *files* is short of a right area, or None when it is not.

    GitHub creates a label it does not know as soon as someone adds it to a pull
    request, and gives it no description. Every area on the labels page has one,
    so an area without a description is a name somebody guessed.
    """
    areas = [label for label in labels if str(label['name']).startswith(PREFIX)]
    guessed = [f'"{area["name"]}"' for area in areas if not area['description']]
    if guessed:
        return (
            f'{", ".join(guessed)} has no description, so GitHub created it when it was added here. '
            f'Remove it, and add an area from {PAGE}.'
        )
    if len(areas) > 1:
        names = ', '.join(f'"{area["name"]}"' for area in areas)
        return f'this PR has {len(areas)} area labels: {names}. Keep the one that most of the change is about.'
    if not areas and any(file.startswith(PACKAGE) for file in files):
        return f'this PR changes {PACKAGE} and has no area label. Add the one that most of the change is about, from {PAGE}.'
    return None


def main(argv: list[str]) -> int:
    """Check one pull request, printing a refusal as a GitHub annotation."""
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    fault = area_fault(json.loads(argv[0]), sys.stdin.read().splitlines())
    if fault is not None:
        print(f'::error::{fault}')
        return 1
    print('the area label is there, or this PR needs none')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
