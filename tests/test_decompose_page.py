"""`docs/howto/decompose.md`, run rather than read: one spec from its split to a decomposed answer, an archive and a rerun.

The page's Python blocks run in page order in one namespace, in a directory
that holds the example's `monolith.yaml`. A ``text`` block right after a
Python block is what that block prints, byte for byte. A page that drifts from
`mathspec.benders` or from `decomposition=` fails here.
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
from pathlib import Path

from tests.conftest import EXAMPLES_DIR

PAGE = Path(__file__).resolve().parents[1] / 'docs' / 'howto' / 'decompose.md'

_FENCE = re.compile(r'^```(?P<lang>python|text)[^\n]*\n(?P<code>.*?)^```$', re.DOTALL | re.MULTILINE)


def test_every_block_on_the_page_prints_what_the_page_shows(tmp_path, monkeypatch):
    shutil.copy(EXAMPLES_DIR / 'benders' / 'monolith.yaml', tmp_path)
    monkeypatch.chdir(tmp_path)
    fences = [(m['lang'], m['code']) for m in _FENCE.finditer(PAGE.read_text())]
    namespace: dict[str, object] = {}
    checked = 0
    for (lang, code), following in zip(fences, [*fences[1:], ('', '')], strict=True):
        if lang != 'python':
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, str(PAGE), 'exec'), namespace)  # the page is the input, so running it is the point
        if following[0] == 'text':
            assert out.getvalue().rstrip('\n') == following[1].rstrip('\n'), (
                f'the page shows other output than this block prints:\n{code}'
            )
            checked += 1
    assert checked == 5, 'the split, the solve, the outcome, the whole model and the rerun are each checked'
