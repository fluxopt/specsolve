"""Every link into mathspec's docs lands on a page and a heading mathspec still has.

    python -m tools.mathspec_links ../mathspec    # a checkout of mathspec's main

A heading renamed in mathspec breaks a link here with no change here, and the
docs build follows no link that leaves the site. So the nightly canary runs this.
Standard library only, because it runs on the runner's own Python.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

LINK = re.compile(r'https://mathspec\.readthedocs\.io/en/latest/(?P<page>[\w/-]*)(?:#(?P<anchor>[\w-]+))?')
HEADING = re.compile(r'^#+ (.+)$', re.MULTILINE)
#: A code block, where a line that starts with ``#`` is a comment.
FENCE = re.compile(r'^(```|~~~).*?^\1', re.MULTILINE | re.DOTALL)


def anchors(page: str) -> set[str]:
    """The anchor of each heading of *page*, slugged the way GitHub and mathspec's site slug it."""
    titles = (re.sub(r'\]\([^)]*\)', '', title) for title in HEADING.findall(FENCE.sub('', page)))
    return {re.sub(r'[^\w -]', '', title.lower()).replace(' ', '-') for title in titles}


def dead(text: str, docs: Path) -> list[str]:
    """Each link of *text* whose page or heading is not under *docs*, as ``line: link``."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        for link in LINK.finditer(line):
            page = docs / link['page'].strip('/')
            source = next((path for path in (page.with_suffix('.md'), page / 'index.md') if path.exists()), None)
            if source is None or (link['anchor'] and link['anchor'] not in anchors(source.read_text())):
                found.append(f'{number}: {link[0]}')
    return found


def main(argv: list[str]) -> int:
    """Print each dead link of the tracked files, and fail if there is one."""
    docs = Path(argv[0]) / 'docs'
    tracked = subprocess.run(
        ['git', 'ls-files', '*.md', '*.py', '*.y*ml'], cwd=REPO, capture_output=True, text=True, check=True
    )
    found = [f'{name}:{link}' for name in tracked.stdout.split() for link in dead((REPO / name).read_text(), docs)]
    print('\n'.join(found) or "every link into mathspec's docs lands")
    return bool(found)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
