"""The mutation instrument, which is only worth having if it cannot lie.

A mutation whose deletion would not parse is still applied, a run puts the file back from git, and an uncommitted
change to a tracked file stops the run before anything is written, while an untracked file does not.
"""

from __future__ import annotations

import subprocess
import sys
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

UNPARSABLE = 'def f(\n    a: int,\n) -> int:\n    return a\n'


@pytest.fixture
def guarded(tmp_path: Path) -> Path:
    (tmp_path / 'g.py').write_text(GUARDED)
    return tmp_path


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
    (tmp_path / 'test_g.py').write_text(
        'import sys; sys.path.insert(0, "src")\n'
        'import pytest\n'
        'from g import check\n'
        'def test_it_refuses_a_negative():\n'
        '    with pytest.raises(ValueError):\n'
        '        check(-1)\n'
    )
    _commit(tmp_path)
    monkeypatch.setattr(tool, 'REPO', tmp_path)
    return tmp_path


class TestAGuardAndItsMutation:
    @pytest.mark.parametrize(
        ('spec', 'start', 'end', 'label'),
        [
            pytest.param('g.py:2', 2, 2, 'drop `if value < 0:`', id='one line, labelled off the source'),
            pytest.param('g.py:2-3', 2, 3, 'drop `if value < 0:`', id='a range'),
            pytest.param('g.py:2-3#the negativity guard', 2, 3, 'the negativity guard', id='a range with a label'),
        ],
    )
    def test_a_guard_argument_names_lines_and_a_label(self, guarded: Path, spec, start, end, label) -> None:
        guard = tool.parse_guard(spec, root=guarded)
        assert (guard.start, guard.end, guard.label) == (start, end, label), 'a label after # is taken verbatim'

    def test_a_long_line_is_cut_rather_than_run_into_the_table(self, guarded: Path) -> None:
        (guarded / 'g.py').write_text(f'x = {"a" * 200}\n')
        label = tool.parse_guard('g.py:1', root=guarded).label
        assert '…' in label and len(label) < 80, f'a table cell cannot take 200 characters, got {len(label)}'

    @pytest.mark.parametrize(
        ('source', 'spec', 'says'),
        [
            pytest.param(GUARDED, 'g.py', None, id='no line at all'),
            pytest.param(GUARDED, 'g.py:x', None, id='not a number'),
            pytest.param(GUARDED, 'nowhere.py:1', None, id='no such file'),
            pytest.param(GUARDED, 'g.py:99', None, id='past the end'),
            pytest.param(GUARDED, 'g.py:3-2', None, id='backwards'),
            pytest.param(GUARDED, 'g.py:0', None, id='before the first line'),
            pytest.param(UNPARSABLE, 'g.py:1', 'narrow the range', id='a range no mutation of can parse'),
        ],
    )
    def test_an_unusable_guard_says_what_is_wrong(self, guarded: Path, source: str, spec: str, says) -> None:
        (guarded / 'g.py').write_text(source)
        with pytest.raises(tool.SpecError, match=says):
            tool.mutate(source, tool.parse_guard(spec, root=guarded))

    @pytest.mark.parametrize(
        ('spec', 'form', 'stand_in'),
        [
            pytest.param('g.py:2-3', 'deleted', '', id='a whole statement is deleted'),
            pytest.param('g.py:3', 'pass', '        pass', id='a body becomes pass, as deleting it would not parse'),
        ],
    )
    def test_the_mutation_removes_the_guard(self, guarded: Path, spec: str, form: str, stand_in: str) -> None:
        mutated, applied = tool.mutate(GUARDED, tool.parse_guard(spec, root=guarded))
        assert applied == form, 'a whole if is deleted, and an if left with no body gets a stand-in instead'
        assert stand_in in mutated, 'the stand-in keeps the body indentation'
        assert 'ValueError' not in mutated, 'the guard is gone'


class TestTheRunAndItsVerdict:
    """A run restores the tree, and a row says "caught" only where a test failed."""

    def test_a_dirty_tree_stops_the_run_and_a_tree_left_dirty_is_reported(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Checkout would destroy an uncommitted change, so the run refuses it, and says what it left behind."""
        monkeypatch.setattr(tool, 'dirty_paths', lambda: ['src/g.py'])
        assert tool.main(['src/g.py:2-3']) == 2, 'an uncommitted change to a tracked file is refused'
        assert (repo / 'src' / 'g.py').read_text() == GUARDED, 'and nothing was written'

        calls = iter([[], ['src/g.py']])
        monkeypatch.setattr(tool, 'dirty_paths', lambda: next(calls))
        code = tool.main(['src/g.py:2-3#the negativity guard', '--tests', 'test_g.py'])
        out = capsys.readouterr().out
        assert code == 1, f'a run that left the tree dirty does not exit 0, got {code}'
        assert 'a tracked file was left modified' in out, f'and it says which file: {out}'

    def test_the_bytecode_is_dropped_so_a_restored_file_is_really_restored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tool, 'REPO', tmp_path)
        swept = tmp_path / 'src' / 'specsolve' / '__pycache__'
        swept.mkdir(parents=True)
        (swept / 'engine.cpython-311.pyc').write_bytes(b'stale')
        spared = tmp_path / '.venv' / 'lib' / 'site-packages' / '__pycache__'
        spared.mkdir(parents=True)

        tool._drop_bytecode()

        assert not swept.exists(), "the mutant's bytecode outlived its source, so the next row is measured wrong"
        assert spared.exists(), 'the virtualenv is not ours to sweep, and sweeping it costs a reinstall'

    def test_a_caught_guard_is_reported_and_the_file_is_put_back_beside_an_untracked_file(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The end-to-end claim, with an untracked file `git checkout --` cannot touch, which must not block it."""
        (repo / 'a-scratch-note.md').write_text('not committed, not at risk\n')
        monkeypatch.setattr(sys, 'argv', ['mutate'])

        code = tool.main(['src/g.py:2-3#the negativity guard', '--tests', 'test_g.py'])

        out = capsys.readouterr().out
        assert code == 0, f'a clean run exits 0, and an untracked file is not uncommitted work, got {code} — {out}'
        assert '| the negativity guard (`g.py:2-3`) | **caught** |' in out, f'the row is the #658 table row: {out}'
        assert 'Tree clean after the run.' in out, 'the run asserts what it left behind, rather than assuming it'
        assert (repo / 'src' / 'g.py').read_text() == GUARDED, 'the guard is back, byte for byte'
        assert not list(repo.rglob('__pycache__')), 'and no bytecode is left for the next mutation to read'
        assert (repo / 'a-scratch-note.md').exists(), 'and the file it ignored is still there'

    @pytest.mark.parametrize(
        ('tests', 'test_file', 'says'),
        [
            pytest.param('src', None, 'proves nothing', id='a run that collected nothing'),
            pytest.param(
                'test_g.py',
                'def test_nothing_about_the_guard():\n    assert True\n',
                'passed',
                id='a guard no test reaches survives',
            ),
        ],
    )
    def test_a_run_that_catches_nothing_does_not_say_caught(
        self, repo: Path, capsys: pytest.CaptureFixture[str], tests: str, test_file: str | None, says: str
    ) -> None:
        if test_file:
            (repo / 'test_g.py').write_text(test_file)
            _commit(repo)

        code = tool.main(['src/g.py:2-3#the negativity guard', '--tests', tests])

        out = capsys.readouterr().out
        assert code == 0, f'the run itself succeeded, got {code} — {out}'
        assert says in out and '**caught**' not in out, f'a row that caught nothing says so: {out}'

    @pytest.mark.parametrize(
        ('returncode', 'summary', 'expected', 'proves_nothing'),
        [
            pytest.param(0, '3352 passed in 42.61s', '3352 passed in 42.61s', False, id='green — the guard survived'),
            pytest.param(1, '1 failed, 12 passed in 3.10s', '**caught**', False, id='failed, plain'),
            pytest.param(2, '1 failed in 0.38s', '**caught**', False, id='failed under -x, which xdist exits 2 for'),
            pytest.param(5, 'no tests ran in 0.01s', '**nothing ran**', True, id='--tests matched nothing'),
            pytest.param(2, '1 error in 0.37s', '**errored, not failed**', True, id='the mutation broke an import'),
            pytest.param(3, 'INTERNALERROR', '**pytest exited 3**', True, id='pytest itself fell over'),
        ],
    )
    def test_a_verdict_needs_a_failure_not_merely_a_non_zero_exit(
        self, returncode: int, summary: str, expected: str, proves_nothing: bool
    ) -> None:
        """Three different outcomes share exit code 2, and only one of them is a catch."""
        cell = tool.verdict(returncode, summary)
        assert cell.startswith(expected), f'exit {returncode} with {summary!r} must read as {expected!r}'
        assert ('proves nothing' in cell) == proves_nothing, f'a worthless row says so in the cell: {cell!r}'
        assert ('**caught**' in cell) == (expected == '**caught**'), f'and only a failure reads as a catch: {cell!r}'

    def test_a_bare_install_runs_without_xdist_and_a_run_that_cannot_start_says_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """pytest answers `-n` with exit 4 where xdist is missing, and writes why only to stderr."""
        monkeypatch.setattr(tool.importlib.util, 'find_spec', lambda name: None)
        assert '-n' not in tool.command(['tests']), 'without xdist the flag is left off rather than sent and refused'
        monkeypatch.setattr(tool.importlib.util, 'find_spec', lambda name: object())
        assert '-n' in tool.command(['tests']), 'and it is used where it is there, because the suite is minutes without'
        assert tool._summary('', 'error: unrecognized arguments: -n') == 'error: unrecognized arguments: -n', (
            'the reason a run never started is the only useful thing in that row'
        )
