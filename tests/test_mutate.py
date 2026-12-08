"""The mutation instrument, which is only worth having if it cannot lie.

It refuses a tree with an uncommitted tracked change, puts each mutated file back from git, and says "caught" only
where a test failed.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from tools import mutate as tool

if TYPE_CHECKING:
    from pathlib import Path

GUARDED = """\
def check(value: int) -> int:
    if value < 0:
        raise ValueError('negative')
    return value
"""

CATCHES = """\
import sys; sys.path.insert(0, 'src')
import pytest
from g import check
def test_it_refuses_a_negative():
    with pytest.raises(ValueError):
        check(-1)
"""


def _commit(repo: Path) -> None:
    subprocess.run(['git', '-C', str(repo), 'add', '-A'], check=True)
    subprocess.run(
        ['git', '-C', str(repo), '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'x'], check=True
    )


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A committed one-file repo, the tool's ``REPO``, whose test catches the guard being deleted."""
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'g.py').write_text(GUARDED)
    (tmp_path / 'test_g.py').write_text(CATCHES)
    _commit(tmp_path)
    monkeypatch.setattr(tool, 'REPO', tmp_path)
    return tmp_path


class TestTheRunAndItsVerdict:
    def test_an_uncommitted_change_stops_the_run_before_anything_is_written(self, repo: Path) -> None:
        (repo / 'src' / 'g.py').write_text(GUARDED + '# uncommitted\n')
        assert tool.main(['src/g.py:2-3']) == 2, 'checkout would destroy an uncommitted change, so it is refused'
        assert (repo / 'src' / 'g.py').read_text() == GUARDED + '# uncommitted\n', 'and nothing was written'

    @pytest.mark.parametrize(
        ('tests', 'test_file', 'says'),
        [
            pytest.param('test_g.py', CATCHES, '| the negativity guard (`g.py:2-3`) | **caught** |', id='caught'),
            pytest.param('test_g.py', 'def test_nothing():\n    assert True\n', 'passed', id='a guard no test reaches'),
            pytest.param('src', CATCHES, 'proves nothing', id='a run that collected nothing'),
        ],
    )
    def test_a_run_restores_the_tree_and_says_caught_only_where_a_test_failed(
        self, repo: Path, capsys: pytest.CaptureFixture[str], tests: str, test_file: str, says: str
    ) -> None:
        """An untracked file `git checkout --` cannot touch does not block the run."""
        if test_file != CATCHES:
            (repo / 'test_g.py').write_text(test_file)
            _commit(repo)
        (repo / 'a-scratch-note.md').write_text('not committed, not at risk\n')

        code = tool.main(['src/g.py:2-3#the negativity guard', '--tests', tests])

        out = capsys.readouterr().out
        assert code == 0, f'the run itself succeeded, got {code} — {out}'
        assert says in out, f'the row says {says!r}: {out}'
        assert ('**caught**' in out) == (says.endswith('**caught** |')), f'only a failure reads as a catch: {out}'
        assert 'Tree clean after the run.' in out, 'the run asserts what it left behind, rather than assuming it'
        assert (repo / 'src' / 'g.py').read_text() == GUARDED, 'the guard is back, byte for byte'
        assert not list(repo.rglob('__pycache__')), 'and no bytecode is left for the next mutation to read'

    @pytest.mark.parametrize(
        ('summary', 'expected'),
        [
            pytest.param('1 failed in 0.38s', '**caught**', id='failed under -x, which xdist exits 2 for'),
            pytest.param('1 error in 0.37s', '**errored, not failed**', id='the mutation broke an import'),
        ],
    )
    def test_exit_two_is_a_catch_only_where_a_test_failed(self, summary: str, expected: str) -> None:
        assert tool.verdict(2, summary).startswith(expected), f'exit 2 with {summary!r} reads as {expected!r}'
