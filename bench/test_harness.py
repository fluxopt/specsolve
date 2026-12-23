"""The harness measures what it says it measures.

`test_ladder.py` is the measurement; this is the part of it that has to be true
for a number to mean anything. It is fast — nothing here solves above a tiny
rung or builds above `xs` — so it runs on a bare `pytest bench` before anything
is timed.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import tomllib
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bench import comment, floor, plot, profile_build, report, results, tidy
from bench import conftest as harness
from bench import results as bench_results
from bench.ab.compare import (
    RAW_SCHEMA,
    Row,
    Worker,
    _ask,
    _t_tail,
    _update_seconds,
    checkouts,
    compare,
    judge,
    native_table,
    p_value,
    phase_table,
    raw,
    same_model,
    table,
    threshold,
    verdict,
)
from bench.ab.grid import PYPSA, SHAPES, SIZES, cell, ids, spec, tables
from bench.ab.native import goal
from bench.ab.updates import NUMBERS_ONLY, update_cell, update_ids
from bench.arms import ARMS, solved, unmeasurable
from bench.arms.specsolve import TIMED_THROUGH, _laps, _tables, checked_sources, unsupported
from bench.cases import CASES, Shape, _declaration_sweep, _declarations_spec, between_decades, rescaled, shortened
from bench.conftest import (
    _holder_if_alive,
    expected_seconds,
    pytest_benchmark_update_machine_info,
    refuse_unless_idle,
    remember,
    rounds_for,
    take_lock,
)
from bench.test_ladder import RELOADS, _fresh
from specsolve._engine import readback

# ---------------------------------------------------------------------------
# the machine interlock (#705)
# ---------------------------------------------------------------------------


def _dead_pid() -> int:
    """A pid that was alive a moment ago and is not any more."""
    child = subprocess.Popen(['true'])
    child.wait()
    return child.pid


def test_a_second_session_is_refused_naming_the_holder(tmp_path) -> None:
    """A concurrent run's file looks complete and its numbers are junk (#419),
    so the second session is refused before anything is timed."""
    lock = tmp_path / 'bench.lock'
    take_lock(lock)
    with pytest.raises(pytest.UsageError, match='another benchmark is running') as caught:
        take_lock(lock)
    assert f'pid {os.getpid()}' in str(caught.value), 'the refusal has to say who holds the machine'
    assert '--i-know-another-is-running' in str(caught.value), 'and how to get past it deliberately'


def test_a_dead_holders_lock_is_evicted(tmp_path) -> None:
    lock = tmp_path / 'bench.lock'
    lock.write_text(f'pid {_dead_pid()}, started 03:14')
    take_lock(lock)
    assert f'pid {os.getpid()}' in lock.read_text(), 'a crashed session must not wedge every one after it'


def test_an_unreadable_lock_counts_as_held(tmp_path) -> None:
    lock = tmp_path / 'bench.lock'
    lock.write_text('garbage')
    assert _holder_if_alive(lock) == 'garbage', 'a lock we cannot interpret is safer read as held than free'


def test_a_busy_machine_is_refused_and_an_idle_one_is_not() -> None:
    with pytest.raises(pytest.UsageError, match='already working'):
        refuse_unless_idle(9.5, 8)
    refuse_unless_idle(7.5, 8)


def test_the_interlock_is_wired_into_session_start(tmp_path) -> None:
    """A real second session, refused.

    The lock path follows `TMPDIR`, so the child sees a lock owned by this live
    process. `CI` is stripped because CI bypasses the interlock.
    """
    (tmp_path / 'specsolve-bench.lock').write_text(f'pid {os.getpid()}, started 03:14')
    env = {k: v for k, v in os.environ.items() if k != 'CI'}
    env['TMPDIR'] = str(tmp_path)
    child = subprocess.run(
        [sys.executable, '-m', 'pytest', 'bench/test_harness.py', '--collect-only', '-q'],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parent.parent,
        check=False,
    )
    assert child.returncode != 0, 'the second session has to refuse to start, not collect quietly'
    assert 'another benchmark is running' in child.stderr + child.stdout


def test_the_fingerprint_carries_the_load_triple(request: pytest.FixtureRequest) -> None:
    machine_info: dict[str, object] = {}
    pytest_benchmark_update_machine_info(request.config, machine_info)
    load = machine_info['load_avg']
    assert isinstance(load, tuple) and len(load) == 3, (
        'the 1/5/15-minute triple is what lets a contaminated file be recognised after the fact'
    )


# ---------------------------------------------------------------------------
# a contaminated minimum is marked rather than published as fact (#797)
# ---------------------------------------------------------------------------


def _timing(arm: str, **over: Any) -> dict[str, Any]:
    """One `timing` record in the shape `bench.results` emits, tight by default."""
    return {
        'record': 'timing',
        'case': 'dispatch',
        'size': 'm',
        'sink': 'lp',
        'arm': arm,
        'wall_seconds': 1.0,
        'median': 2.0,
        'iqr': 0.0,
        'rounds': 9,
        'peak_rss_bytes': 1e9,
        'live_fraction': 1.0,
        'counts': {'columns': 1000, 'rows': 100, 'nonzeros': 1000},
    } | over


def _measured(arm: str, *sizes: str) -> list[dict[str, Any]]:
    """One `transport` measurement on HiGHS per rung, the panel the ceiling tests plot."""
    return [_timing(arm, case='transport', sink='highs', size=size) for size in sizes]


def _refused(records: list[dict[str, Any]], library: str) -> dict[str, str]:
    """The chart page's refusals for *library*, by rung."""
    return {r['rung']: r['refused'] for r in plot.rows(records) if r['library'] == library and 'refused' in r}


def _ceiling_record(ladder: str, size: str, **over: Any) -> dict[str, Any]:
    return {
        'record': 'ceiling',
        'arm': 'linopy',
        'case': 'transport',
        'ladder': ladder,
        'sink': 'highs',
        'size': size,
        'budget': 30.0,
        'memory_budget': 6.0,
        'stopped_by': 'time',
    } | over


def _rendered(**over: Any) -> str:
    return report.table('dispatch', report.best([_timing('specsolve', **over), _timing('linopy')]), 'lp')


def _loop(case: str, arm: str, width: int) -> dict[str, Any]:
    """One `loop` record — the first-vs-steady pair the marginal table reads."""
    return {
        'record': 'loop',
        'case': case,
        'size': 'm',
        'arm': arm,
        'nominal_variables': width,
        'first_build_seconds': 0.1,
        'steady_build_seconds': 0.05,
        'counts': {'columns': width, 'rows': 10, 'nonzeros': width},
    }


# ---------------------------------------------------------------------------
# a short run cannot replace the published provenance
# ---------------------------------------------------------------------------


def _config(sizes: list[str], destination: str) -> Any:
    return SimpleNamespace(
        invocation_params=SimpleNamespace(args=(f'--benchmark-json={destination}',)),
        getoption=lambda name: sizes if name == '--sizes' else None,
    )


def test_a_short_run_may_not_write_the_committed_results(tmp_path: Path) -> None:
    """`pixi run ladder xs` pointed at a committed file would replace every
    published table's provenance with four measurements."""
    for published in sorted(harness.published_results()):
        with pytest.raises(harness.pytest.UsageError, match='cannot write'):
            harness.refuse_to_overwrite_the_provenance(_config(['xs'], str(published)))


def test_a_short_run_pointed_anywhere_else_is_nobody_business(tmp_path: Path) -> None:
    harness.refuse_to_overwrite_the_provenance(_config(['xs'], str(tmp_path / 'scratch.json')))


def test_the_guard_names_the_files_the_published_run_actually_writes() -> None:
    """One per sink, case and ladder, as `ladder-ci` writes them."""
    published = {p.name: rungs for p, rungs in harness.published_results().items()}

    assert sorted(published) == sorted(
        f'latest-{sink}-{case}.json'
        for sink in ('highs', 'gurobi')
        for case in ('dispatch', 'nodal', 'network', 'sector')
    ), 'every published case through both sinks, one file each'
    assert published['latest-highs-dispatch.json'] == {
        *('3xs', '2xs', '2xs5', 'xs', 'xs5', 's', 's5', 'm', 'm5', 'l'),
    }, 'a case holds every rung of the size ladder it has'
    assert published['latest-highs-network.json'] == {
        *('2xs', '2xs5', 'xs', 'xs5', 's', 's5', 'm', 'm5', 'l'),
    }, 'a rung the case does not have is left out of its file'
    assert 'latest.json' not in published, 'no run has written that name since ladder-ci'


def test_a_width_ladder_writes_a_file_of_its_own() -> None:
    """No published case has a width ladder, and a run that asks for one still keeps it apart."""
    from bench.published import files

    written = {path.name: set(rungs) for path, rungs in files('highs', 'transport', ['xs', 's', 'w1', 'w10']).items()}
    assert written == {
        'latest-highs-transport.json': {'xs', 's'},
        'latest-highs-transport-width.json': {'w1', 'w10'},
    }, 'a width rung goes to a file of its own, never into the size file'


def test_a_fresh_process_reports_its_own_peak_not_its_parents(tmp_path: Path) -> None:
    """`test_fresh` launches `bench.fresh` from a pytest process that has already measured the large rungs.

    `bench.fresh` read `ru_maxrss`, which on Linux survives `fork` and `exec`,
    so the child reported the parent's peak: 2.45 GB for every arm on
    `dispatch/2xs` in run 38302646840, which projected the next rung over the
    memory budget and refused it.
    """
    case = CASES['dispatch']
    prepared = ARMS['specsolve'].prepare('dispatch', '3xs', case.data(case.shape('3xs')), {})
    payload, answer = tmp_path / 'payload.pickle', tmp_path / 'answer.json'
    payload.write_bytes(pickle.dumps(('specsolve', 'highs', prepared)))
    parent = (
        'import subprocess, sys\n'
        'held = bytearray(1_200_000_000)\n'
        'for i in range(0, len(held), 4096): held[i] = 1\n'
        f"subprocess.run([sys.executable, '-m', 'bench.fresh', {str(payload)!r}, {str(answer)!r}], check=True)\n"
    )
    subprocess.run([sys.executable, '-c', parent], check=True, cwd=Path(__file__).resolve().parents[1])
    peak = json.loads(answer.read_text())['peak_rss_bytes']
    assert peak < 600e6, f'a fresh process under a parent holding 1.2 GB reports {peak / 1e6:.0f} MB, not its own peak'


def test_a_smoke_run_may_still_write_its_own_file(tmp_path: Path) -> None:
    """`ladder-smoke` lands in `bench/results` too, and is meant to be narrow."""
    smoke = Path.cwd() / 'bench/results/latest-smoke.json'
    harness.refuse_to_overwrite_the_provenance(_config(['xs'], str(smoke)))


def test_narrower_sinks_still_write_the_provenance() -> None:
    """The scheduled run takes one sink per job, and each half is still the
    published run; leaving out rungs is what makes a smoke test."""
    for published, rungs in sorted(harness.published_results().items()):
        harness.refuse_to_overwrite_the_provenance(_config(sorted(rungs), str(published)))


# ---------------------------------------------------------------------------
# the published selection has one home
# ---------------------------------------------------------------------------


def test_no_workflow_retypes_the_published_selection() -> None:
    """A run that retypes the published selection is a number whose fingerprint
    no longer describes it. `codspeed.yml` takes a narrower
    selection of its own; the published one lives in the `ladder` task.
    """

    root = Path(__file__).resolve().parents[1]
    task = tomllib.loads((root / 'pyproject.toml').read_text())
    cases = ' '.join(task['tool']['pixi']['feature']['bench']['tasks']['ladder']['cmd'].split())
    marker = cases[cases.index('--cases') : cases.index('--sizes')].strip()

    guilty = [w.name for w in sorted((root / '.github' / 'workflows').glob('*.y*ml')) if marker in w.read_text()]
    assert not guilty, f'{guilty} spell out `{marker}`; call `pixi run ladder` so the selection has one home'


@pytest.mark.parametrize(
    ('arg', 'variable'),
    [
        pytest.param('memory', 'BENCH_MEMORY_BUDGET', id='memory-budget'),
        pytest.param('sizes', 'BENCH_SIZES', id='sizes'),
    ],
)
def test_the_ci_ladder_defaults_to_the_published_ladder(arg: str, variable: str) -> None:
    """`ladder-ci` falls back to the published memory budget and rungs, which
    therefore exist twice and must not drift."""

    tasks = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    tasks = tasks['tool']['pixi']['feature']['bench']['tasks']
    published = next(a['default'] for a in tasks['ladder']['args'] if a['arg'] == arg)
    fallback = tasks['ladder-ci']['cmd'].split(f'{variable}:-', 1)[1].split('}', 1)[0]
    assert fallback == published, (
        f'ladder-ci falls back to {fallback!r} for {arg}, the published ladder to {published!r}'
    )


def _committed(path: str) -> list[str]:
    """Repository-relative paths git has under *path*; a published run clears the working tree's copy."""
    root = Path(__file__).resolve().parents[1]
    listed = subprocess.run(['git', 'ls-files', path], cwd=root, capture_output=True, text=True, check=True)
    return listed.stdout.split()


def test_the_run_clears_every_committed_result_before_it_measures() -> None:
    """A killed case does not overwrite its own file, so whatever the run does
    not clear is published as though this run had measured it."""
    import fnmatch

    root = Path(__file__).resolve().parents[1]
    workflow = (root / '.github/workflows/published-benchmark.yml').read_text()
    globs = [
        line.split('rm -f', 1)[1].strip()
        for line in workflow.splitlines()
        if 'rm -f' in line and 'bench/results' in line
    ]
    assert globs, 'the run must clear the committed results before it measures'

    missed = [f for f in _committed('bench/results') if not any(fnmatch.fnmatch(f, g) for g in globs)]
    assert not missed, f"{missed} survive {globs} and would be published as this run's numbers"


def test_the_cell_being_measured_is_on_disk_before_it_is_measured() -> None:
    """The process that would record a cell that exhausts the machine is the one
    that dies, so the note is written before the measurement."""
    harness.pytest_runtest_logstart('bench/test_ladder.py::test_emit[transport-w100-linopy-highs]', ())
    assert harness.INFLIGHT.read_text() == 'bench/test_ladder.py::test_emit[transport-w100-linopy-highs]'


def test_a_casualty_list_is_not_read_as_measurements(tmp_path: Path) -> None:
    """It is a list of records, not a run document."""
    (tmp_path / 'latest.json').write_text('{"benchmarks": [], "machine_info": {}, "commit_info": {}, "datetime": ""}')
    (tmp_path / 'casualties.json').write_text('[{"record": "casualty", "cell": "x"}]')
    found = [p.name for p in bench_results.files(tmp_path)]
    assert found == ['latest.json'], f'the casualty list is not a results file, got {found}'


def test_the_ci_ladder_covers_every_published_case() -> None:
    """`ladder-ci` runs one pytest per case, so the case list exists twice."""

    tasks = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    tasks = tasks['tool']['pixi']['feature']['bench']['tasks']
    published = next(a['default'] for a in tasks['ladder']['args'] if a['arg'] == 'cases').split()
    asked = next(a['default'] for a in tasks['ladder-ci']['args'] if a['arg'] == 'cases').split()
    assert asked == published, f'ladder-ci runs {asked} and the published ladder is {published}'


def test_the_ci_ladder_measures_every_published_arm() -> None:
    """`ladder-ci` hands `ladder` its arms positionally, so the arm list exists
    twice. Run 37986780225 took no `specsolve-in-memory` cell, and the page
    described a line it had no data for."""

    tasks = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    tasks = tasks['tool']['pixi']['feature']['bench']['tasks']
    published = next(a['default'] for a in tasks['ladder']['args'] if a['arg'] == 'arms').split()
    asked = tasks['ladder-ci']['cmd'].split('"{{ sink }}" "', 1)[1].split('"', 1)[0].split()
    assert asked == published, f'ladder-ci measures {asked} and the published ladder is {published}'


def test_a_ladder_the_box_cannot_hold_loses_only_its_own_file() -> None:
    """Each file is its own process, so a kill on `storage`'s width rungs keeps
    its size rungs and every case after it.

    Run with a `pixi` stub that reads its stdin dry, as a real process may: the
    file list reaches the loop on a descriptor of its own, so a ladder that
    reads stdin cannot swallow the files still to run.
    """
    tasks = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    cmd = tasks['tool']['pixi']['feature']['bench']['tasks']['ladder-ci']['cmd']
    script = cmd.split("bash -c '", 1)[1].rsplit("' ", 1)[0]
    script = script.replace('{{ sink }}', 'highs').replace('{{ cases }}', 'transport storage fleet')
    script = script.replace('bash bench/memory-watchdog.sh &', 'true &')
    stub = 'pixi() { cat > /dev/null; echo "$9"; [[ "$9" != *storage-width* ]]; }; '
    ran = subprocess.run(
        ['bash', '-c', stub + script],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'PATH': f'{Path(sys.executable).parent}{os.pathsep}{os.environ["PATH"]}',
            'BENCH_SIZES': 'xs s m l w1 w10 w100 w1000',
        },
        cwd=Path(__file__).resolve().parents[1],
    )

    assert ran.stdout.split('\n')[:-2] == [
        'bench/results/latest-highs-transport.json',
        'bench/results/latest-highs-transport-width.json',
        'bench/results/latest-highs-storage.json',
        'bench/results/latest-highs-storage-width.json',
        'bench/results/latest-highs-fleet.json',
    ], f'every file in turn, the killed one included and none after it lost: {ran.stdout!r} {ran.stderr!r}'
    assert ran.returncode == 1, 'the ladder still fails'
    assert ran.stdout.splitlines()[-1] == 'files that did not finish: bench/results/latest-highs-storage-width.json', (
        'and names the one file it lost'
    )


def test_a_case_the_box_cannot_hold_leaves_the_others_their_turn() -> None:
    """A dead case must not end the loop; the ladder still fails once it has
    taken what it can."""

    tasks = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    cmd = tasks['tool']['pixi']['feature']['bench']['tasks']['ladder-ci']['cmd']
    body, tail = cmd.split(' do ', 1)[1].split('; done', 1)
    assert 'exit' not in body, f'a dead case must not end the loop, and this body exits: {body.strip()}'
    assert 'exit 1' in tail, 'and the ladder still fails, once the cases it could take are taken'


def test_every_published_case_is_measured_and_uploaded_on_its_own() -> None:
    """A runner that dies skips every step it has left, `if: always()` included,
    so each case uploads before the next can take the box."""

    root = Path(__file__).resolve().parents[1]
    tasks = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['pixi']['feature']['bench']['tasks']
    published = next(a['default'] for a in tasks['ladder']['args'] if a['arg'] == 'cases').split()

    workflow = (root / '.github/workflows/published-benchmark.yml').read_text()
    for sink in ('highs', 'gurobi'):
        for case in published:
            step = f'          sink: {sink}\n          case: {case}\n'
            assert step in workflow, f'{sink}/{case} has no step of its own, so it cannot be uploaded on its own'
    assert workflow.count('uses: ./.github/actions/ladder-case') == 2 * len(published), (
        'one step per case per sink, and no more'
    )

    action = (root / '.github/actions/ladder-case/action.yml').read_text()
    assert 'bash bench/memory-watchdog.sh &' not in action, 'the step does not start its own watchdog'
    ladder_ci = tomllib.loads((root / 'pyproject.toml').read_text())
    ladder_ci = ladder_ci['tool']['pixi']['feature']['bench']['tasks']['ladder-ci']['cmd']
    assert 'bash bench/memory-watchdog.sh &' in ladder_ci, 'each case runs under the watchdog'
    assert 'uses: actions/upload-artifact@v4' in action, 'and hands back what it measured before the next one starts'


def test_the_watchdog_says_something_even_when_nothing_moves() -> None:
    """The high-water line prints only when it moves, so a quiet watchdog and a
    dead one would read alike."""
    script = (Path(__file__).resolve().parents[1] / 'bench/memory-watchdog.sh').read_text()
    assert 'BENCH_MEMORY_HEARTBEAT_SECONDS' in script, 'silence has to be distinguishable from death'


def test_the_watchdog_reaches_the_process_that_holds_the_model() -> None:
    """Killing the case by its pytest flags leaves the memory behind.

    `benchmem(isolate=True)` measures in a `multiprocessing` spawn child, which
    carries none of pytest's arguments. Read off the script, because a watchdog
    exercised here would kill the ladder running this file.
    """
    script = (Path(__file__).resolve().parents[1] / 'bench/memory-watchdog.sh').read_text()
    assert 'multiprocessing.spawn import spawn_main' in script, (
        "the spawned child is what holds the model, and pytest's own flags do not name it"
    )
    assert '-P "$pid"' in script, (
        'children go first — once the pytest is gone the child is reparented and only its own argv is left'
    )
    assert 'available again' in script, (
        'after a kill it watches for the memory to come back rather than sleeping through the seconds '
        'in which the next case starts'
    )


def test_the_reproduction_script_runs_what_the_task_runs() -> None:
    """A reproduction running a different selection would be worth less than none."""
    from bench import reproduce

    selection = ' '.join(reproduce.published())
    for expected in ('--cases dispatch nodal network sector', '--budget 30', 'bench/results/latest.json'):
        assert expected in selection, f'the reproduction lost `{expected}` from the task definition'
    assert 'PUBLISHED' not in Path(reproduce.__file__).read_text(), 'the selection is read, not repeated'


# ---------------------------------------------------------------------------
# the reproduction environment carries every library the harness measures
# ---------------------------------------------------------------------------


def test_the_lock_pins_every_library_an_arm_needs() -> None:
    """An arm the harness measures must be installable from `bench/reproduce.py.lock`."""
    locked = (Path(__file__).resolve().parent / 'reproduce.py.lock').read_text()
    for name, module in sorted(ARMS.items()):
        for required in getattr(module, 'REQUIRES', ()):
            assert f'name = "{required}"' in locked, (
                f'the {name} arm needs {required}, which bench/reproduce.py.lock does not pin — '
                f're-run `uv lock --script bench/reproduce.py`'
            )


def _locked_commit(package: dict[str, Any]) -> str:
    """The commit a locked git install resolves to, empty for one from an index."""
    return str(package.get('source', {}).get('git', '')).partition('#')[2]


def _same_install(measured: str, locked: str, commit: str = '') -> bool:
    """Whether the lock installs the build a published number was measured on.

    A git install is identified by the commit in its local segment, since its
    release number follows whatever tag is nearby. A commit that is a release
    tag has no local segment in the lock, so *commit* is the locked source's.
    """
    if '+' not in measured:
        return measured == locked
    short = measured.partition('+')[2].partition('.')[0].removeprefix('g')
    return commit.startswith(short) or locked.partition('+')[2].startswith(f'g{short}')


def test_the_lock_installs_what_the_published_numbers_were_taken_on() -> None:
    """Every version a published file was measured on is the one the lock installs (#1490).

    Read from git at `HEAD`, because this runs inside a measuring run, which
    clears and rewrites `bench/results/`.
    """
    root = Path(__file__).resolve().parents[1]
    lock = tomllib.loads((root / 'bench/reproduce.py.lock').read_text())
    locked = {package['name']: (package.get('version', ''), _locked_commit(package)) for package in lock['package']}

    published = [
        path for path in _committed('bench/results') if path.endswith('.json') and not path.endswith('.ceilings.json')
    ]
    assert published, 'nothing is published, so this guard would pass without reading a version'

    for path in published:
        blob = subprocess.run(
            ['git', 'show', f'HEAD:{path}'], cwd=root, capture_output=True, text=True, check=True
        ).stdout
        measured = json.loads(blob)['machine_info']['versions']
        for name, version in measured.items():
            assert name in locked, f'{path} was measured on {name}, which the lock does not install at all'
            pinned, commit = locked[name]
            installs = f'{pinned} at {commit[:9]}' if commit else pinned
            assert _same_install(version, pinned, commit), (
                f'{path} was measured on {name} {version} and the lock installs {installs}, '
                f'so the documented reproduction does not re-take these numbers — '
                f're-run `uv lock --script bench/reproduce.py`'
            )


# ---------------------------------------------------------------------------
# the width ladder reaches the size ladder's rungs by a different route
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('case_name', ['transport', 'storage'])
def test_a_width_rung_matches_its_size_twin_variable_for_variable(case_name: str) -> None:
    """`w10` is `s`, `w1000` is `l` — same variables, same rows, different shape."""
    ladder = {shape.label: shape for shape in CASES[case_name].ladder}
    for width, size in (('w1', 'xs'), ('w10', 's'), ('w100', 'm'), ('w1000', 'l')):
        assert ladder[width].nominal_variables == ladder[size].nominal_variables, (
            f'{case_name}/{width} is {ladder[width].nominal_variables:,} variables '
            f"against {size}'s {ladder[size].nominal_variables:,} — the ladders have drifted apart"
        )


@pytest.mark.parametrize('case_name', ['transport', 'storage'])
def test_a_width_rung_grows_entities_and_holds_the_snapshots(case_name: str) -> None:
    """Every other ladder grows `snapshot` and freezes the entity counts."""
    width = [s for s in CASES[case_name].ladder if s.label.startswith('w')]
    snapshots = {s.sizes['snapshot'] for s in width}
    assert len(snapshots) == 1, f'a width rung must hold the snapshot count fixed, got {sorted(snapshots)}'
    entities = [sum(v for k, v in s.sizes.items() if k != 'snapshot') for s in width]
    assert entities == sorted(entities) and entities[0] * 1000 == entities[-1], (
        f'entities have to grow by the stated factors across {[s.label for s in width]}, got {entities}'
    )


# ---------------------------------------------------------------------------
# an arm stops climbing a ladder it cannot afford (bench/conftest.py)
# ---------------------------------------------------------------------------


def _ceiling(budget: float, selected: tuple[str, ...] = ('xs', 's', 'm', 'l'), memory: float = 0.0) -> Any:
    return harness.Ceiling(budget, {}, selected, memory)


# ---------------------------------------------------------------------------
# an arm stops climbing a ladder whose next rung will not fit the machine
# ---------------------------------------------------------------------------


def test_a_rung_that_projects_over_the_memory_budget_stops_the_ladder() -> None:
    """Over-memory leaves the run with no runner at all (#1416).

    The rungs grow tenfold and a measurement holds the model twice, so 3 GB at
    `xs` projects to 60 GB at `s`.
    """
    ceiling = _ceiling(0.0, memory=16.0)
    ceiling.record('linopy', 'dispatch', 'xs', 'lp', 1.0, 3e9)
    reason = ceiling.reached('linopy', 'dispatch', 'xs', 'lp')
    assert reason is not None, 'a projection over the memory budget stops the ladder'
    assert '60 GB' in reason and '3 GB' in reason, 'the reason carries the measurement and the projection'


@pytest.mark.parametrize(
    ('library', 'size', 'destination', 'refused'),
    [
        pytest.param('linopy', 'm', '', True, id='above-the-ceiling'),
        pytest.param('linopy', 's', '', False, id='the-rung-that-was-measured'),
        pytest.param('specsolve', 'm', '', False, id='another-arm'),
        pytest.param('linopy', 'm', 'lp', False, id='another-sink-keeps-its-own-ceiling'),
    ],
)
def test_a_rebuild_above_a_memory_ceiling_is_refused(library: str, size: str, destination: str, refused: bool) -> None:
    """`test_rebuild` runs in the pytest process, so a rebuild too big for the box takes every result with it.

    It has no isolated pass and so no peak of its own. A memory ceiling that
    any sink of the arm hit on the same ladder refuses the rungs above it.
    Without that, `linopy` built `network/l` in the pytest process after
    `test_emit` had refused every rung above `m`.
    """
    ceiling = _ceiling(0.0, memory=16.0)
    ceiling.record('linopy', 'dispatch', 's', 'highs', 1.0, 3e9)
    reason = ceiling.reached(library, 'dispatch', size, destination)
    assert (reason is not None) == refused, f'{library} at {size} on {destination!r}: refused={refused}, got {reason!r}'


def test_a_time_ceiling_does_not_refuse_a_rebuild() -> None:
    """A rebuild has its own time ceiling, so only memory carries over from the other cells."""
    ceiling = _ceiling(1.0)
    ceiling.record('pyomo', 'dispatch', 's', 'highs', 20.0)
    assert ceiling.reached('pyomo', 'dispatch', 'm', '') is None, 'a time ceiling is no reason to fear memory'


def test_a_measurement_over_the_memory_budget_stops_without_projecting() -> None:
    ceiling = _ceiling(0.0, memory=16.0)
    ceiling.record('linopy', 'dispatch', 'xs', 'lp', 1.0, 31e9)
    reason = ceiling.reached('linopy', 'dispatch', 'xs', 'lp')
    assert reason is not None and 'projects' not in reason, 'the rung itself was over, so there is nothing to project'


def test_a_rung_inside_both_budgets_lets_the_ladder_continue() -> None:
    ceiling = _ceiling(120.0, memory=16.0)
    ceiling.record('specsolve', 'dispatch', 'xs', 'lp', 0.5, 0.2e9)
    assert ceiling.reached('specsolve', 'dispatch', 'xs', 'lp') is None


def test_no_memory_budget_measures_everything() -> None:
    """The memory budget is off by default."""
    ceiling = _ceiling(120.0)
    ceiling.record('linopy', 'dispatch', 'xs', 'lp', 0.5, 900e9)
    assert ceiling.reached('linopy', 'dispatch', 'xs', 'lp') is None


def test_a_rung_that_projects_over_budget_stops_the_ladder() -> None:
    """The rungs grow tenfold, so a 20 s build at `dispatch/xs` projects to 200 s."""
    ceiling = _ceiling(120.0)
    ceiling.record('pyomo', 'dispatch', 'xs', 'lp', 20.0)
    reason = ceiling.reached('pyomo', 'dispatch', 'xs', 'lp')
    assert reason is not None, 'a projection over budget stops the ladder'
    assert '200 s' in reason and '20 s' in reason, 'the reason carries the measurement and the projection'


@pytest.mark.parametrize(
    ('rungs', 'stops'),
    [
        pytest.param(None, False, id='every-rung-climbs-to-s5'),
        pytest.param(('xs', 's', 'm'), True, id='decades-only-climb-to-m'),
    ],
)
def test_a_measurement_that_leaves_rungs_out_projects_to_the_next_it_takes(
    rungs: tuple[str, ...] | None, stops: bool
) -> None:
    """`test_rebuild` skips `s5`, so after `s` its next rung is `m`, ten times wider, not `s5`."""
    ceiling = _ceiling(120.0, selected=('xs', 's', 's5', 'm'))
    ceiling.record('pyomo', 'dispatch', 's', '', 20.0, rungs=rungs)
    assert (ceiling.reached('pyomo', 'dispatch', 's', '') is not None) == stops, (
        '20 s projects to 100 s at s5, inside 120 s, and to 200 s at m, over it'
    )


@pytest.mark.parametrize(
    ('label', 'between'),
    [
        *(pytest.param(s, True, id=s) for s in ('3xs5', '2xs5', 'xs5', 's5', 'm5')),
        *(pytest.param(s, False, id=s) for s in ('3xs', '2xs', 'xs', 'm', 'l', '2xl', 'xs2', 'd25', 'w10', 'n032')),
    ],
)
def test_the_rungs_between_decades_are_named_by_their_label(label: str, between: bool) -> None:
    assert between_decades(label) is between, f'{label} is {"" if between else "not "}a rung between two decades'


def test_every_rung_between_decades_is_one_the_ladder_made() -> None:
    made = {s.label for case in CASES.values() for s in case.ladder if between_decades(s.label)}
    assert made == {'3xs5', '2xs5', 'xs5', 's5', 'm5'}, (
        'a rung five times every decade from 3xs to m, and none elsewhere'
    )


def test_a_rung_inside_budget_lets_the_ladder_continue() -> None:
    ceiling = _ceiling(120.0)
    ceiling.record('specsolve', 'dispatch', 'xs', 'lp', 0.5)
    assert ceiling.reached('specsolve', 'dispatch', 'xs', 'lp') is None, '0.5 s projects to 5 s, well inside 120 s'


def test_a_measurement_over_budget_stops_the_ladder_without_projecting() -> None:
    ceiling = _ceiling(120.0)
    ceiling.record('pyomo', 'dispatch', 'm', 'lp', 300.0)
    reason = ceiling.reached('pyomo', 'dispatch', 'xs', 'lp')
    assert reason is not None and 'projects' not in reason, (
        'a rung that already blew the budget needs no arithmetic about the next one'
    )


def test_the_top_of_the_run_never_projects() -> None:
    """The last rung this run asked for has nothing after it, whatever the case defines."""
    ceiling = _ceiling(120.0, selected=('xs', 's', 'm', 'l'))
    ceiling.record('specsolve', 'dispatch', 'l', 'lp', 100.0)
    assert ceiling.reached('specsolve', 'dispatch', 'l', 'lp') is None, (
        '`l` is the top of this run; `xl` is not being measured and cannot stop it'
    )


def test_a_ceiling_on_one_ladder_leaves_the_other_alone() -> None:
    """A case can carry two ladders: `l` is the longest model, `w1000` the widest."""
    ceiling = _ceiling(120.0, selected=('xs', 's', 'm', 'l', 'w1', 'w10', 'w100', 'w1000'))
    ceiling.record('pyomo', 'transport', 'm', 'lp', 20.0)
    assert ceiling.reached('pyomo', 'transport', 'l', 'lp') is not None, 'the size ladder stops'
    assert ceiling.reached('pyomo', 'transport', 'w10', 'lp') is None, 'the width ladder is a separate climb'


def test_the_sidecar_says_which_budget_stopped_each_climb() -> None:
    """The record carries both budgets, so the one that fired has to be on it too."""
    ceiling = _ceiling(30.0, memory=6.0)
    ceiling.record('linopy', 'dispatch', 'm', 'highs', 1.0, 3e9)
    ceiling.record('pyomo', 'dispatch', 'm', 'highs', 20.0, 0.1e9)

    stopped = {row['arm']: row['stopped_by'] for row in ceiling.rows()}
    assert stopped == {'linopy': 'memory', 'pyomo': 'time'}, (
        '3 GB projects past the 6 GB budget and 20 s past the 30 s one, each on its own axis'
    )


@pytest.mark.parametrize(
    ('stopped_by', 'expected'),
    [
        pytest.param('memory', '>6 GB', id='a-memory-stop-prints-the-memory-budget'),
        pytest.param('time', '>30 s', id='a-time-stop-prints-the-time-budget'),
        pytest.param(None, '>30 s', id='a-sidecar-from-before-the-field-prints-seconds'),
    ],
)
def test_a_bound_names_the_budget_that_actually_stopped_the_climb(stopped_by: str | None, expected: str) -> None:
    """Both budgets are on the record and only one of them fired.

    `None` is a sidecar from runs that carried no memory budget.
    """
    ceiling = _ceiling_record('size', 'm')
    ceiling.pop('stopped_by')
    if stopped_by is not None:
        ceiling['stopped_by'] = stopped_by
    assert results.bound_label(ceiling) == expected


def test_both_renderers_read_the_same_bound() -> None:
    """The table and the chart print the same cell through one function."""
    ceiling = _ceiling_record('size', 'm', stopped_by='memory')
    report.CEILINGS[:] = [ceiling]
    records = [*_measured('linopy', 'xs', 's'), *_measured('specsolve', 'xs', 's', 'm', 'l'), ceiling]

    tabled = report.over_budget('transport', 'l', 'highs', 'linopy')
    assert tabled == '>6 GB', 'the table names the budget that fired'
    assert _refused(records, 'linopy') == {'l': tabled}, 'and the chart says the same thing at the same rung'


def test_a_ceiling_is_per_sink() -> None:
    """Writing an LP file and filling a solver are different costs, and an arm
    that cannot afford one may still afford the other."""
    ceiling = _ceiling(120.0)
    ceiling.record('pyomo', 'dispatch', 'xs', 'lp', 20.0)
    assert ceiling.reached('pyomo', 'dispatch', 'xs', 'highs') is None, 'the other sink was never measured'


def test_no_budget_measures_everything() -> None:
    ceiling = _ceiling(0.0)
    ceiling.record('pyomo', 'dispatch', 'xs', 'lp', 9999.0)
    assert ceiling.reached('pyomo', 'dispatch', 'xs', 'lp') is None, (
        '--budget 0 is the way to take the slow number anyway'
    )


# ---------------------------------------------------------------------------
# a hand-written arm is the same model, or it is not an arm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'case_name', ['dispatch', 'transport', 'storage', 'fleet', 'nodal', 'network', 'sector', 'curves']
)
@pytest.mark.parametrize('dialect', [a for a in sorted(ARMS) if a != 'specsolve'])
def test_a_hand_written_arm_builds_the_same_model(case_name: str, dialect: str) -> None:
    """Every arm but `specsolve` is a model somebody typed twice, or specsolve on another engine.

    A transposed index builds a different model that benchmarks perfectly, so
    the `xs` rung of each case is solved both ways and the objectives compared.
    It is the test that sees a reversed time index where a store starts empty,
    as in `network`. A cyclic store, as in `storage`, admits the same charging
    whichever way time runs, so there no objective tells the two apart.
    `unmeasurable` decides which cells there are.
    """
    reason = unmeasurable(dialect, case_name, ARMS[dialect].SINKS[0])
    if reason:
        pytest.skip(reason)
    case = CASES[case_name]
    paths = case.data(case.shape('xs'))
    ours = solved('specsolve', case_name, 'xs', paths, {})
    theirs = solved(dialect, case_name, 'xs', paths, {})
    assert theirs == pytest.approx(ours, rel=1e-9), (
        f'{dialect} solves {case_name}/xs to {theirs}, specsolve to {ours} — not the same model'
    )


def _rounded(v: float) -> float:
    """*v* to nine significant digits: the LP writers disagree in the last ones."""
    return float(f'{v:.9g}') + 0.0


def _canonical(path: Path) -> dict[str, Any]:
    """The LP file at *path* as HiGHS reads it, with nothing left that depends on a name or an order.

    A column is its cost, bounds and integrality. A row is its bounds and the
    multiset of its coefficients, each with its column's description.
    Two models with the same rows and columns in another order, or under other
    names, compare equal. A model that is the other one relabelled along time is also equal,
    which is why the objective test above stays beside this one.
    """
    import highspy

    highs = highspy.Highs()
    highs.setOptionValue('output_flag', False)
    highs.readModel(str(path))
    lp = highs.getLp()
    n, m = lp.num_col_, lp.num_row_
    integrality = list(lp.integrality_) or [0] * n
    columns = [
        (_rounded(lp.col_cost_[j]), _rounded(lp.col_lower_[j]), _rounded(lp.col_upper_[j]), int(integrality[j]))
        for j in range(n)
    ]
    a = lp.a_matrix_
    assert a.format_ == highspy.MatrixFormat.kColwise, 'HiGHS reads an LP file into a column-wise matrix'
    start, index, value = np.asarray(a.start_), np.asarray(a.index_), np.asarray(a.value_)
    coefficients: list[list[tuple[float, Any]]] = [[] for _ in range(m)]
    for j in range(n):
        for e in range(start[j], start[j + 1]):
            coefficients[int(index[e])].append((_rounded(value[e]), columns[j]))
    rows = [(_rounded(lp.row_lower_[i]), _rounded(lp.row_upper_[i]), tuple(sorted(coefficients[i]))) for i in range(m)]
    return {
        'sense': str(lp.sense_),
        'offset': _rounded(lp.offset_),
        'columns': sorted(columns),
        'rows': sorted(rows),
    }


# Not `curves`: linopy writes each segment row divided by its x-step, the expansion multiplies through by it.
@pytest.mark.parametrize('case_name', ['dispatch', 'transport', 'storage', 'fleet', 'nodal', 'network', 'sector'])
@pytest.mark.parametrize('dialect', [a for a in sorted(ARMS) if a != 'specsolve'])
def test_a_hand_written_arm_writes_the_same_matrix(case_name: str, dialect: str, tmp_path: Path) -> None:
    """The objective test passes a model that differs only where the optimum does not look.

    A balance written `>=` where specsolve writes `==` binds at equality under a
    positive cost, and a bound no solution reaches is never tight, so both solve
    to the same objective. Here each arm writes its unsolved model at `2xs`, and
    the two files are compared through `_canonical`, row by row.
    """
    reason = unmeasurable(dialect, case_name, ARMS[dialect].SINKS[0])
    if reason:
        pytest.skip(reason)
    case = CASES[case_name]
    paths = case.data(case.shape('2xs'))
    forms = {}
    for arm in ('specsolve', dialect):
        module = ARMS[arm]
        path = tmp_path / f'{arm}.lp'
        module.written(module.prepare(case_name, '2xs', paths, {}), path)
        forms[arm] = _canonical(path)
    ours, theirs = forms['specsolve'], forms[dialect]
    for part in ('sense', 'offset', 'columns', 'rows'):
        assert theirs[part] == ours[part], (
            f'{dialect} writes {case_name}/2xs with other {part} than specsolve — not the same model'
        )


def test_the_linopy_arm_builds_under_v1_semantics() -> None:
    """Under `legacy` an absent slot counts as zero, under `v1` it makes the expression absent.

    The arm sets `v1` where every build starts, whatever the process held before.
    """
    import linopy

    before = linopy.options['semantics']
    linopy.options['semantics'] = 'legacy'
    try:
        case = CASES['dispatch']
        arm = ARMS['linopy']
        arm.build_only(arm.prepare('dispatch', '2xs', case.data(case.shape('2xs')), {}))
        assert linopy.options['semantics'] == 'v1', 'a linopy build runs under v1 semantics, not legacy'
    finally:
        linopy.options['semantics'] = before


# ---------------------------------------------------------------------------
# the entry points still run
# ---------------------------------------------------------------------------


def test_the_report_renders_from_the_committed_results() -> None:
    """The readers take the `bench/results` directory, and find something in it."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert report.main([]) == 0
    assert '| variables |' in out.getvalue(), 'the default target is bench/results, and it renders a table'


@pytest.mark.parametrize(
    ('values', 'printed'),
    [
        pytest.param([50, 50], '50', id='a-dimension-that-stays'),
        pytest.param([2, 100_000], '2\N{EN DASH}100k', id='a-dimension-that-grows'),
        pytest.param([1_550, 19_999_900], '1.55k\N{EN DASH}20M', id='three-figures-not-six'),
    ],
)
def test_a_model_size_prints_as_one_count_or_its_range(values: list[float], printed: str) -> None:
    assert report._span(values) == printed, f'{values} prints as {printed!r}'


def test_the_model_table_has_a_column_per_published_model() -> None:
    """The table is read off the committed results, the case ladders and the specs, so nothing is typed into the page."""
    timings = [r for path in bench_results.files(Path('bench/results')) for r in report.load(path)[2]]
    lines = report.models(report.best(timings)).splitlines()
    assert lines[0] == '| | dispatch | network | nodal | sector |', 'one column per published model, sorted by name'
    table = {line.split('|')[1].strip(): [c.strip() for c in line.split('|')[2:-1]] for line in lines[2:]}
    assert list(table) == [
        'for',
        'variables',
        'constraints',
        'grouped sums',
        'dimensions',
        'density',
        'snapshots',
        'columns per snapshot',
        'rows per snapshot',
        'nonzeros per snapshot',
    ], 'what a model declares, then what one snapshot sends to the solver'
    assert all(table['for']) and '\N{EM DASH}' not in table['for'], 'every published model says what it is for'
    assert table['variables'][0] == 'p[generator]', 'dispatch declares one variable, shown without snapshot'
    assert table['constraints'][1] == 'balance[bus], soc_balance[store], pool_cap[pool]', 'network declares three'
    assert (table['columns per snapshot'][1], table['rows per snapshot'][1]) == ('400', '150'), (
        'network sends 400 columns and 150 rows to the solver per snapshot, at every size'
    )
    assert table['density'][2] == '25%', "nodal's density is its ladder's"


@pytest.mark.parametrize(
    ('case', 'printed'),
    [
        pytest.param('dispatch', '\N{EM DASH}', id='no-grouping'),
        pytest.param(
            'network',
            'line \N{RIGHTWARDS ARROW} bus, store \N{RIGHTWARDS ARROW} bus, '
            'bus \N{MULTIPLICATION SIGN} tech \N{RIGHTWARDS ARROW} pool',
            id='lines-stores-and-pools',
        ),
    ],
)
def test_a_model_names_the_sums_it_groups_through_a_mapping(case: str, printed: str) -> None:
    assert report.grouped_sums(CASES[case].spec) == printed, f'{case} groups {printed!r}, once each, in spec order'


@pytest.mark.parametrize(
    ('case', 'kind', 'printed'),
    [
        pytest.param('dispatch', 'constraints', 'power_balance', id='a-constraint-over-snapshot-alone'),
        pytest.param(
            'network',
            'variables',
            'p[bus, tech], f[line], charge[store], discharge[store], soc[store]',
            id='five-variables',
        ),
    ],
)
def test_a_model_lists_what_it_declares_without_snapshot(case: str, kind: str, printed: str) -> None:
    assert report.declared(CASES[case].spec, kind) == printed, f'{case} declares {printed!r} as its {kind}'


def test_the_long_table_renders_from_the_committed_results() -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert tidy.main([]) == 0
    lines = out.getvalue().splitlines()
    assert lines[0] == 'run,case,size,sink,arm,phase,variables,metric,value', 'the header is the schema'
    assert len(lines) > 1, 'the committed provenance produces rows, not just a header'


def test_the_profiler_wraps_the_class_that_actually_builds() -> None:
    """The profiler monkeypatches private engine names, so a refactor in `src/`
    can retire it without touching `bench/` (#1245)."""
    import importlib

    for module_path, class_name, method in profile_build.STEPS:
        module = importlib.import_module(module_path)
        owner = module if class_name is None else getattr(module, class_name, None)
        assert owner is not None, f'profile_build patches {class_name} in {module_path}, which moved'
        assert hasattr(owner, method), f'profile_build patches {class_name or module_path}.{method}, which moved'


# ---------------------------------------------------------------------------
# the long table: a row per number, and no holes (bench/tidy.py)
# ---------------------------------------------------------------------------


def _long(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(tidy.measurements(records, run='r'))


def test_a_timing_record_fans_into_one_row_per_metric() -> None:
    rows = _long([_timing('specsolve')])
    assert [r['metric'] for r in rows] == [
        'wall_seconds',
        'peak_rss_bytes',
        'iqr_seconds',
        'median_seconds',
        'rounds',
        'live_fraction',
        'columns',
        'rows',
        'nonzeros',
    ], 'every number the record carries becomes a row, counts last, memray absent because it was not measured'
    assert {r['case'] for r in rows} == {'dispatch'}, 'the dims repeat down the rows — that is what long form is'
    assert {r['arm'] for r in rows} == {'specsolve'}


def test_a_number_the_run_did_not_produce_is_an_absent_row() -> None:
    """A null would have to mean something, and nothing it could mean is true of
    a measurement never taken."""
    rows = _long([_timing('specsolve', peak_rss_bytes=None, counts={'columns': 10, 'rows': 1, 'nonzeros': None})])
    assert [r['metric'] for r in rows].count('peak_rss_bytes') == 0, 'no isolate=True, so no rss row at all'
    assert [r['metric'] for r in rows].count('nonzeros') == 0, 'an arm that cannot count nonzeros writes none'
    assert all(r['value'] is not None for r in rows), 'every value column is complete'


def test_the_rebuild_loop_becomes_two_phases() -> None:
    rows = [r for r in _long([_loop('dispatch', 'specsolve', 1200)]) if r['metric'] == 'wall_seconds']
    assert [(r['phase'], r['value']) for r in rows] == [('first', 0.1), ('steady', 0.05)], (
        'first and steady answer different questions, so they are two rows and never one'
    )
    assert {r['sink'] for r in rows} == {''}, 'the rebuild loop has no sink — it stops before one'


def test_the_long_table_and_the_published_table_agree_on_a_cell() -> None:
    """The two renderings read one extraction."""
    record = _timing('specsolve', wall_seconds=0.5)
    wall = next(r['value'] for r in _long([record]) if r['metric'] == 'wall_seconds')
    assert f'{wall:.2f}' in report.table('dispatch', report.best([record]), 'lp')


def test_the_fingerprint_is_long_too() -> None:
    run = {'record': 'run', 'python': '3.12.0', 'versions': {'polars': '1.0', 'gurobipy': None}, 'commits': {}}
    rows = list(tidy.fingerprint([run], run='r'))
    assert [(r['key'], r['value']) for r in rows] == [('python', '3.12.0'), ('version:polars', '1.0')], (
        'a package the environment does not have is absent, not blank — blank would read as a version'
    )


def test_the_run_record_carries_the_cpu_pytest_benchmark_collected(tmp_path: Path) -> None:
    """`platform.processor()` answers `x86_64` on every Linux runner."""
    doc = {
        'machine_info': {
            'system': 'Linux',
            'release': '6.8.0',
            'machine': 'x86_64',
            'processor': 'x86_64',
            'python_version': '3.12.0',
            'cpu': {'brand_raw': 'AMD EPYC 7763', 'count': 4},
        },
        'benchmarks': [],
    }
    path = tmp_path / 'latest.json'
    path.write_text(json.dumps(doc))
    run = next(r for r in results.records(path) if r['record'] == 'run')
    assert (run['cpu'], run['cores']) == ('AMD EPYC 7763', 4), 'the brand and the core count, not the arch'


def _run(cpu: str, cores: int = 4) -> dict[str, object]:
    return {
        'record': 'run',
        'platform': 'Linux 6.8.0',
        'cpu': cpu,
        'cores': cores,
        'python': '3.12.0',
        'versions': {'polars': '1.0'},
    }


def test_one_machine_prints_as_one_line() -> None:
    assert report.provenance([_run('AMD EPYC 7763')]) == (
        'AMD EPYC 7763, 4 cores (Linux 6.8.0), python 3.12.0 — polars 1.0.'
    )


def test_a_page_merged_from_two_machines_says_so() -> None:
    """The ladder takes one sink per job (#1315), so two runners can draw different CPUs."""
    line = report.provenance([_run('AMD EPYC 7763'), _run('Intel Xeon Platinum 8370C')])
    assert 'Taken on 2 machines' in line, 'a merged page must not print one machine for rows from two'
    assert 'AMD EPYC 7763' in line and 'Intel Xeon Platinum 8370C' in line, 'both boxes are named'


def test_two_files_from_one_machine_are_not_marked() -> None:
    assert 'machines' not in report.provenance([_run('AMD EPYC 7763'), _run('AMD EPYC 7763')])


def test_a_record_from_before_the_harness_carried_a_machine_still_renders() -> None:
    """A `.jsonl` result is taken verbatim, so an older run record must render."""
    assert report.provenance([{'record': 'run', 'platform': None}]) == '? (?), python ? — .'
    assert report.provenance([{'record': 'run'}]) == '? (?), python ? — .'


def test_the_fingerprint_records_the_host_and_the_unpinned_dependencies(request: pytest.FixtureRequest) -> None:
    """Two runs of one server type differed by host alone, and nothing in the file said so (#2168)."""
    machine_info: dict[str, object] = {}
    harness.pytest_benchmark_update_machine_info(request.config, machine_info)
    host = machine_info['host']
    assert isinstance(host, dict) and isinstance(host.get('polars_threads'), int), 'polars sizes its pool per machine'
    assert {'mathspec', 'polars-runtime-32'} <= set(machine_info['versions']), (  # type: ignore[arg-type]
        'the two dependencies the result files could not vouch for are fingerprinted'
    )


_X86_CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
cpu family\t: 25
model\t\t: 1
model name\t: AMD EPYC-Milan Processor
stepping\t: 1
microcode\t: 0x1000065
cpu MHz\t\t: 2396.398
siblings\t: 8
cpu cores\t: 8

processor\t: 1
model name\t: the second processor, which is not read
"""

_ARM64_CPUINFO = """processor\t: 0
BogoMIPS\t: 50.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x3
CPU part\t: 0xd0c
CPU revision\t: 1
"""


@pytest.mark.parametrize(
    ('cpuinfo', 'expected'),
    [
        pytest.param(
            _X86_CPUINFO,
            {
                'model name': 'AMD EPYC-Milan Processor',
                'cpu family': '25',
                'model': '1',
                'stepping': '1',
                'microcode': '0x1000065',
                'cpu MHz': '2396.398',
                'siblings': '8',
                'cpu cores': '8',
            },
            id='x86-first-processor-only',
        ),
        pytest.param(_ARM64_CPUINFO, {}, id='arm64-writes-none-of-them'),
    ],
)
def test_the_host_reads_its_processor_fields_from_cpuinfo(
    tmp_path: Path, cpuinfo: str, expected: dict[str, str]
) -> None:
    (tmp_path / 'cpuinfo').write_text(cpuinfo)
    (tmp_path / 'meminfo').write_text('MemTotal:       32864564 kB\nMemFree:        1 kB\n')
    host = harness._host(tmp_path / 'cpuinfo', tmp_path / 'meminfo')
    assert {k: v for k, v in host.items() if k in harness.CPUINFO} == expected, 'exactly the first processor fields'
    assert host['memory_kb'] == 32864564


@pytest.mark.parametrize(
    ('ours', 'theirs', 'warned'),
    [
        pytest.param({'clock_hz': 2_396_398_000}, {'clock_hz': 2_400_000_000}, False, id='one-host-read-twice'),
        pytest.param({'clock_hz': 2_396_398_000}, {'clock_hz': 2_200_000_000}, True, id='another-clock'),
        pytest.param({'host': {'microcode': '0xa0011d5'}}, {'host': {'microcode': '0xa0011d1'}}, True, id='microcode'),
        pytest.param(
            {'host': {'cpu cores': '8', 'siblings': '8'}},
            {'host': {'cpu cores': '4', 'siblings': '8'}},
            True,
            id='core-layout',
        ),
        pytest.param({}, {}, False, id='a-file-from-before-the-host-was-recorded'),
        pytest.param(
            {'clock_hz': 2_396_398_000, 'host': {'microcode': '0xa0011d5', 'cpu cores': '8', 'siblings': '8'}},
            {'clock_hz': 2_400_000_000},
            False,
            id='a-new-file-against-one-from-before',
        ),
    ],
)
def test_the_comment_warns_when_the_two_runs_were_taken_on_different_machines(
    ours: dict[str, object], theirs: dict[str, object], warned: bool
) -> None:
    """#2139's comment compared a 2.4 GHz host with the 2.2 GHz host of the committed run, and blamed the code (#2168)."""
    pr = comment.Side({}, [{**_run('AMD EPYC-Milan Processor', 8), **ours}], [], [])
    base = comment.Side({}, [{**_run('AMD EPYC-Milan Processor', 8), **theirs}], [], [])
    lines = comment.hosts(pr, base)
    assert bool(lines) is warned, f'a warning exactly where the machines differ, got {lines}'


def test_half_a_core_layout_is_left_out_rather_than_raising() -> None:
    """A `.jsonl` run record is taken verbatim, so it can carry one of the two layout fields."""
    run = {**_run('AMD EPYC-Milan Processor', 8), 'host': {'siblings': '8'}}
    assert report.machine(run) == 'AMD EPYC-Milan Processor, 8 cores (Linux 6.8.0)'


def test_the_clock_reads_back_from_a_pytest_benchmark_file(tmp_path: Path) -> None:
    """The committed files already carry py-cpuinfo's clock, so an old run is compared by it too."""
    path = tmp_path / 'latest.json'
    path.write_text(
        json.dumps({'machine_info': {'cpu': {'brand_raw': 'x', 'count': 8, 'hz_actual': [2_200_000_000, 0]}}})
    )
    run = next(r for r in bench_results.records(path) if r['record'] == 'run')
    assert report.machine(run) == 'x, 8 cores at 2.2 GHz (?)'


#: Renders the marginal table for three cases of identical width. Run twice
#: under different hash seeds, it is the whole of the determinism check below.
_RENDER_TIED = """
import sys
sys.path.insert(0, %r)
from bench import report
rows = [
    dict(record='loop', case=c, size='m', arm=a, nominal_variables=1200,
         first_build_seconds=0.1, steady_build_seconds=0.05,
         counts={'columns': 1200, 'rows': 10, 'nonzeros': 1200})
    for c in ('fleet', 'nodal', 'profiled') for a in ('specsolve', 'linopy')
]
print(report.marginal(rows))
"""


def test_the_marginal_table_does_not_reshuffle_between_processes() -> None:
    """A published table a re-render reshuffles has a diff that means nothing.

    `fleet`, `nodal` and `profiled` tie on width, and the rows come out of a
    set. Two processes under different `PYTHONHASHSEED`, because one process
    has a fixed seed.
    """
    root = str(Path(__file__).resolve().parent.parent)
    out = []
    for seed in ('0', '1'):
        child = subprocess.run(
            [sys.executable, '-c', _RENDER_TIED % root],
            capture_output=True,
            text=True,
            env=os.environ | {'PYTHONHASHSEED': seed},
            check=True,
        )
        out.append(child.stdout)
    assert out[0] == out[1], 'two hash seeds rendered two row orders — a refresh diff would be noise'
    names = [line.split('|')[1].strip() for line in out[0].splitlines() if line.startswith('| ')]
    assert names[1:] == ['fleet', 'nodal', 'profiled'], (
        'tied widths break by name, so the order is stated rather than inherited from a hash'
    )


def test_the_marginal_table_survives_a_file_that_never_measured_specsolve() -> None:
    """`--arms linopy` is a legitimate run."""
    assert report.marginal([_loop('dispatch', 'linopy', 1200)]) is not None


@pytest.mark.parametrize(
    ('iqr', 'marked'),
    [
        pytest.param(2.0 * (report.SPREAD_BUDGET + 0.01), True, id='spread-past-the-budget-is-marked'),
        pytest.param(2.0 * (report.SPREAD_BUDGET - 0.01), False, id='spread-inside-the-budget-is-not'),
        pytest.param(None, False, id='a-file-written-before-the-spread-was-carried-is-not'),
    ],
)
def test_a_cell_is_marked_by_its_spread_over_its_own_median(iqr: float | None, marked: bool) -> None:
    """The signal is iqr/median: a whole distribution spread is the contamination
    `min` cannot filter out (#797)."""
    assert (report.MARK in _rendered(iqr=iqr)) is marked, (
        f'iqr/median of {iqr} against a budget of {report.SPREAD_BUDGET} must {"mark" if marked else "leave"} the cell'
    )


def test_the_note_appears_exactly_where_a_cell_is_marked() -> None:
    assert report._SPREAD_NOTE not in _rendered(), 'a table with nothing to doubt must not carry the warning'
    assert _rendered(iqr=1.9).count(report._SPREAD_NOTE) == 1, (
        'a marked table says once what the mark means, or the mark is decoration'
    )


def test_marking_leaves_the_published_number_alone() -> None:
    """The mark is a doubt about the minimum, not a different statistic: the
    number in a marked cell is the same one an unmarked run would print."""
    clean, dirty = _rendered(), _rendered(iqr=1.9)
    assert '| 1.00 s |' in clean and '| 1.00 s~ |' in dirty, 'the marked cell still prints its minimum'
    assert dirty.removesuffix('\n\n' + report._SPREAD_NOTE).replace(report.MARK, '') == clean, (
        'marking must annotate the table, not restate it'
    )


def test_the_ratio_beside_a_marked_cell_is_marked_too() -> None:
    """A ratio is only as quotable as the two numbers it divides (#797)."""
    marked = report.density(report.best([_timing('specsolve', size='d100', iqr=1.9), _timing('linopy', size='d100')]))
    assert '| 1.00x~ |' in marked, 'a ratio drawn from a marked minimum carries the doubt'


def test_a_cell_with_no_number_in_it_is_never_marked() -> None:
    """A mark on an em dash claims doubt about a measurement nobody took."""
    rows = report.best([_timing('specsolve', iqr=1.9), _timing('linopy', size='l')])
    table = report.table('dispatch', rows, 'lp')
    assert '| \u2014 |' in table, 'the arm that did not run this rung still renders as absent'
    assert f'\u2014{report.MARK}' not in table, 'an absent measurement cannot be noisy'


_FENCED = """# A page

Prose the numbers are read with.

<!-- bench:results -->

| old | table |

<!-- bench:/results -->

More prose.
"""


def test_a_fenced_block_is_replaced_and_the_prose_around_it_is_not() -> None:
    """Only what sits inside a fence is mechanical."""
    written, skipped = report.splice(_FENCED, {'results': '| new | table |'})
    assert skipped == [], 'the page has the fence, so nothing was skipped'
    assert '| new | table |' in written and '| old | table |' not in written
    assert 'Prose the numbers are read with.' in written, 'everything outside the fence survives'
    assert 'More prose.' in written


def test_writing_twice_changes_nothing_the_second_time() -> None:
    once, _ = report.splice(_FENCED, {'results': '| new | table |'})
    assert report.splice(once, {'results': '| new | table |'})[0] == once, 'a re-render has an empty diff'


@pytest.mark.parametrize(
    ('page', 'complaint'),
    [
        pytest.param('<!-- bench:results -->\nhalf a fence\n', 'half a `results` fence', id='unclosed'),
        pytest.param('<!-- bench:/results -->\n<!-- bench:results -->\n', 'closes the results fence', id='inverted'),
    ],
)
def test_a_page_that_cannot_take_the_block_is_refused(page: str, complaint: str) -> None:
    """Refused rather than appended to."""
    with pytest.raises(SystemExit, match=complaint):
        report.splice(page, {'results': '| new | table |'})


def test_a_page_without_a_fence_is_told_so_rather_than_failed() -> None:
    """Named in the return rather than raised, so the caller can print what it
    had nowhere to put."""
    written, skipped = report.splice('# A page\n\nno fence here\n', {'results': '| new | table |'})
    assert skipped == ['results'], 'the fragment is reported, not written'
    assert written == '# A page\n\nno fence here\n', 'and the page is untouched'


def test_an_empty_fragment_never_blanks_the_page() -> None:
    """A results file that rendered nothing would otherwise publish nothing, silently."""
    with pytest.raises(SystemExit, match='refusing to blank the page'):
        report.splice(_FENCED, {'results': '   '})


def test_the_marginal_table_carries_no_ratio_between_libraries() -> None:
    """A build-only number is not comparable across libraries: one that defers
    its coefficients to its writer pays at the handoff instead."""
    table = report.marginal([_loop('dispatch', 'specsolve', 1200), _loop('dispatch', 'linopy', 1200)])
    assert 'specsolve: steady' in table and 'linopy: steady' in table, 'both libraries still get their columns'
    assert '\u00f7' not in table, 'no ratio column here — the build is not the same work in each'
    assert 'not across the row' in table, 'and the table says so where it is read'


def test_a_model_table_shows_the_numbers_and_leaves_the_dividing_to_the_reader() -> None:
    """The per-model table leaves the ratio to the reader; the sweeps keep theirs."""
    rows = report.best([_timing('specsolve'), _timing('linopy')])
    table = report.table('dispatch', rows, 'lp')
    assert 'wall: specsolve' in table and 'wall: linopy' in table, 'every library measured is still a column'
    assert '\u00f7' not in table, 'the per-model table carries no ratio'


def _phase_rows(table: str) -> dict[str, list[str]]:
    """The body rows of a rendered phase table, keyed by phase, each split into its cells."""
    rows = [line for line in table.splitlines() if line.startswith('| ') and not line.startswith(('| phase', '| ---'))]
    return {cells[0]: cells[1:] for cells in ([c.strip() for c in row.strip('|').split('|')] for row in rows)}


def test_the_phase_table_runs_along_the_ladder_in_the_order_the_engine_runs() -> None:
    """A phase is a row, a rung a column smallest first, and a phase a rung never clocked reads a dash."""
    records = [
        _timing(
            'specsolve',
            sink='highs',
            size='s',
            counts={'columns': 1000, 'rows': 1, 'nonzeros': 1},
            phase_seconds={'build': 0.004, 'attach': 0.001},
        ),
        _timing(
            'specsolve',
            sink='highs',
            size='m',
            counts={'columns': 10000, 'rows': 1, 'nonzeros': 1},
            phase_seconds={'load': 0.0005, 'build': 2.5, 'attach': 0.002},
        ),
        _timing('linopy', sink='highs', size='m', counts={'columns': 10000, 'rows': 1, 'nonzeros': 1}),
    ]
    rows = _phase_rows(report.phases(report.best(records)))

    assert list(rows) == ['load', 'attach', 'build'], 'the phases in the order the engine runs them'
    assert rows['build'] == ['4 ms', '2.5 s'], 'one column per rung, smallest first, each in its own unit'
    assert rows['load'] == ['—', '0.5 ms'], 'a rung that never clocked a phase reads a dash'


def test_a_rung_without_clocks_keeps_its_column_as_a_dash() -> None:
    """A case clocked at one rung and not another shows both rungs, the unclocked one as dashes.

    The table kept only the rungs that carried clocks, so a rung measured
    before the phases existed vanished from its case instead of reading `—`.
    """
    records = [
        _timing('specsolve', sink='highs', size='s', counts={'columns': 1000, 'rows': 1, 'nonzeros': 1}),
        _timing(
            'specsolve',
            sink='highs',
            size='m',
            counts={'columns': 10000, 'rows': 1, 'nonzeros': 1},
            phase_seconds={'build': 2.5},
        ),
    ]
    rows = _phase_rows(report.phases(report.best(records)))

    assert rows['build'] == ['—', '2.5 s'], 'the rung no clock reached keeps its column, as a dash'


def test_a_run_without_phase_clocks_renders_no_phase_table() -> None:
    assert report.phases(report.best([_timing('specsolve', sink='highs')])) == '', 'no clocks, no table'


def test_a_fresh_process_is_published_in_its_own_table(tmp_path: Path) -> None:
    """A launch-to-exit wall is slower than the build, so in the build's key it would never be published.

    `report.load` keeps it apart, and `report.fresh` renders one row per library and one column per case.
    """
    build = _timing('specsolve', phase='emit', sink='highs', size='xs', wall_seconds=0.03)
    started = [
        _timing('specsolve', phase='fresh', sink='highs', size='xs', wall_seconds=1.2),
        _timing('linopy', phase='fresh', sink='highs', size='xs', wall_seconds=1.9),
    ]
    path = tmp_path / 'latest.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in (build, *started)))
    _run, _gates, timings, _loop, fresh = report.load(path)
    assert [r['phase'] for r in timings] == ['emit'], 'the build tables never see a fresh-process wall'
    assert [r['arm'] for r in fresh] == ['specsolve', 'linopy'], 'both fresh walls reach their own table'

    table = report.fresh(report.best(fresh))
    assert '<th>dispatch<br>1k columns</th>' in table, 'one column per case, at the rung it was measured'
    assert '<tr><td>specsolve</td><td class="own">1.20 s</td></tr>' in table, 'the baseline row shows its own wall'
    assert '<tr><td>linopy</td><td data-ratio="1.583">1.90 s · 1.6x</td></tr>' in table, (
        'every other library shows its wall and its ratio, which the page shades'
    )
    assert 'GB' not in table, 'wall only: no peak'


def test_a_run_without_a_fresh_process_renders_no_fresh_table() -> None:
    """`report.main` drops an empty fragment, so the page keeps its fence rather than an empty table."""
    assert report.fresh({}) == '', 'no measurement, no table'


def test_a_run_of_one_arm_has_no_ratio_column() -> None:
    """A number divided by itself is not a comparison, and a column of 1.00x
    reads like one."""
    table = report.table('dispatch', report.best([_timing('specsolve')]), 'lp')
    assert 'wall: specsolve' in table, 'the arm that ran is still a column'
    assert '\u00f7' not in table, 'nothing to divide against, so no ratio column at all'


def test_a_measurement_without_a_peak_is_skipped_rather_than_divided() -> None:
    """`peak_rss_bytes` is `None` for a run taken without `benchmem(isolate=True)`."""
    rows = plot.rows([_timing('specsolve'), _timing('linopy', size='l', peak_rss_bytes=None)])
    assert [(r['library'], r['rung']) for r in rows] == [('specsolve', 'm')], (
        'a record with no peak cannot be plotted, so it is dropped and the records around it are not'
    )


def test_a_rung_neither_ladder_plots_is_left_out() -> None:
    """The chart page draws two ladders; a rung outside both has no axis to sit on."""
    rows = plot.rows([_timing('specsolve'), _timing('specsolve', size='xl')])
    assert [r['rung'] for r in rows] == ['m'], 'only the rung a ladder carries becomes a row'


def test_a_ceiling_from_the_width_ladder_does_not_bound_the_size_panel() -> None:
    """A case carries two ladders and a panel plots one of them.

    The width record is second, so a key without the ladder in it would also
    lose the size ceiling.
    """
    records = [
        *_measured('specsolve', 'xs', 's', 'm', 'l'),
        *_measured('linopy', 'xs', 's', 'm'),
        _ceiling_record('size', 'm'),
        _ceiling_record('width', 'w100'),
    ]
    assert _refused(records, 'linopy') == {'l': '>30 s'}, (
        'the size ceiling still bounds the rung above it, and the width one says nothing here'
    )


def test_a_width_panel_is_bounded_by_its_own_ladders_ceiling() -> None:
    """The other half of the pair above: a width ceiling bounds the width panel and nothing else."""
    records = [
        *_measured('specsolve', 'w1', 'w10', 'w100', 'w1000'),
        *_measured('linopy', 'w1', 'w10'),
        _ceiling_record('width', 'w10'),
    ]

    assert {r['ladder'] for r in plot.rows(records)} == {'width'}, (
        'no length row, nothing having been measured on that ladder'
    )
    assert _refused(records, 'linopy') == {'w100': '>30 s', 'w1000': '>30 s'}, (
        'the rungs past the ceiling say what stopped the climb'
    )


def test_a_rung_measured_past_a_ceiling_is_a_measurement_not_a_refusal() -> None:
    """Two result files can disagree: one stopped at `s`, a later one reached `m`.

    The cell is one row, and the number wins over the budget.
    """
    records = [
        *_measured('specsolve', 'xs', 's', 'm', 'l'),
        *_measured('linopy', 'xs', 's', 'm'),
        _ceiling_record('size', 's'),
    ]
    assert _refused(records, 'linopy') == {'l': '>30 s'}, 'only the rung nothing measured is refused'


def test_a_ceiling_on_a_rung_no_line_could_plot_bounds_nothing() -> None:
    """`rows` drops a measurement taken without a peak, so a ceiling can name
    a rung the axis does not hold."""
    records = [*_measured('linopy', 'xs', 's'), _ceiling_record('size', 'm')]
    assert _refused(records, 'linopy') == {}, 'no rung is above one the axis does not carry'


@pytest.mark.parametrize(
    ('seconds', 'expected'),
    [
        pytest.param(None, 9, id='nothing-measured-yet'),
        pytest.param(0.01, 9, id='a-fast-round'),
        pytest.param(1.0, 5, id='a-second'),
        pytest.param(120.0, 5, id='two-minutes'),
    ],
)
def test_a_slower_round_gets_fewer_rounds(seconds: float | None, expected: int) -> None:
    assert rounds_for(seconds) == expected, f'a round expected to take {seconds} s gets {expected} rounds'


def _node(size: str, arm: str = 'specsolve', stash: pytest.Stash | None = None) -> SimpleNamespace:
    """What `expected_seconds` reads off a collected `test_emit` cell."""
    return SimpleNamespace(
        originalname='test_emit',
        callspec=SimpleNamespace(params={'case_name': 'dispatch', 'size': size, 'arm': arm, 'sink': 'highs'}),
        config=SimpleNamespace(stash=pytest.Stash() if stash is None else stash),
    )


def test_a_rung_expects_the_rung_below_grown_by_its_width() -> None:
    stash = pytest.Stash()
    assert expected_seconds(_node('xs', stash=stash)) is None, 'the first rung of a ladder has nothing to go on'
    remember(_node('xs', stash=stash), 0.4)
    assert expected_seconds(_node('xs5', stash=stash)) == pytest.approx(2.0), 'xs5 is five times as wide as xs'
    remember(_node('xs5', stash=stash), 2.0)
    assert expected_seconds(_node('s', stash=stash)) == pytest.approx(4.0), 'and s twice as wide as xs5'
    assert expected_seconds(_node('xs5', arm='linopy', stash=stash)) is None, 'another arm is another cell'


class _Benchmark:
    """The part of pytest-benchmark's fixture `_rounds` uses, keeping the rounds it was asked for."""

    def __init__(self, median: float) -> None:
        self.asked: int | None = None
        self.stats = SimpleNamespace(stats=SimpleNamespace(median=median))

    def pedantic(self, fn: Any, **kwargs: Any) -> Any:
        self.asked = kwargs['rounds']
        return fn(*kwargs['args'])


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        pytest.param((), [9, 5], id='by-how-long-the-rung-below-took'),
        pytest.param(('--benchmark-min-rounds=7',), [7, 7], id='an-explicit-flag-wins'),
        pytest.param(('--benchmark-min-rounds', '7'), [7, 7], id='an-explicit-flag-wins-when-spaced'),
    ],
)
def test_the_rounds_follow_the_rung_below_unless_a_count_is_given(args: tuple[str, ...], expected: list[int]) -> None:
    from bench.test_ladder import _rounds

    stash = pytest.Stash()
    asked = []
    for size in ('xs', 's'):
        node = _node(size, stash=stash)
        node.config.invocation_params = SimpleNamespace(args=args)
        node.config.option = SimpleNamespace(benchmark_min_rounds=7)
        benchmark = _Benchmark(median=2.0)
        _rounds(benchmark, SimpleNamespace(config=node.config, node=node), lambda: None)
        asked.append(benchmark.asked)
    assert asked == expected, 'xs knows nothing and gets nine; s is ten times a 2 s xs, so it gets five'


@pytest.mark.parametrize('label', [pytest.param(s.label, id=s.label) for s in CASES['declarations'].ladder])
def test_the_generated_declaration_model_is_the_language(label: str, tmp_path: Path) -> None:
    """A generated model file still has to pass `to_spec`."""
    from mathspec import to_spec

    case = CASES['declarations']
    shape = case.shape(label)
    schema = to_spec(str(case.spec_path(shape, cache=tmp_path)))
    n, empty = shape.sizes['declaration'], shape.empty
    assert len(schema.variables) == n + 2 * empty, 'a variable per swept declaration, and two kinds of empty one'
    assert len(schema.constraints) == n + 1 + 2 * empty, 'a capacity constraint per variable, plus one balance'
    assert len(schema.assumptions) == empty, 'an empty rung counts along store once per kind'


def test_the_generated_declaration_model_builds(tmp_path: Path) -> None:
    """Loading is not building (#345). The sweep's smallest rung is a million
    variables, so this builds a tiny shape of the same generated model."""
    import specsolve as sps

    case = CASES['declarations']
    shape = Shape('tiny', {'declaration': 2, 'unit': 8, 'snapshot': 20}, 20 * 16)
    paths = case.write(shape, tmp_path)
    sources = {k: v for k, v in paths.items() if k in ('p_max', 'cost', 'demand', 'unit', 'snapshot')}
    with sps.build(case.spec_path(shape, cache=tmp_path), sources) as model:
        assert model is not None


def test_only_the_masked_declaration_rungs_carry_a_where() -> None:
    """The paired rungs differ by the mask and by nothing else."""
    case = CASES['declarations']
    for shape in case.ladder:
        text = _declarations_spec(shape)
        assert ('where: "p_max > 0"' in text) == shape.masked, (
            f'{shape.label}: the vacuous where: belongs on the masked rungs and only on those'
        )


def test_an_empty_declaration_rung_writes_its_twins_lp_file(tmp_path: Path) -> None:
    """None of the empty declarations reaches the matrix, and the rung draws its twin's numbers.

    The difference between the pair is then what the empty declarations cost
    and nothing else, which is the measurement.
    """
    import specsolve as sps

    case = CASES['declarations']
    written = {}
    for label, empty in (('twin', 0), ('empty', 3)):
        shape = Shape(label, {'declaration': 2, 'unit': 8, 'snapshot': 20}, 20 * 16, empty=empty)
        (tmp_path / label).mkdir()
        paths = case.write(shape, tmp_path / label)
        sps.write(case.spec_path(shape, cache=tmp_path / label), paths, tmp_path / f'{label}.lp')
        written[label] = (tmp_path / f'{label}.lp').read_text()
    assert written['empty'] == written['twin'], 'an empty declaration changed the written model'


def test_the_empty_declaration_rung_pairs_with_a_dense_twin() -> None:
    ladder = {s.label: s for s in CASES['declarations'].ladder}
    empty = [s for s in ladder.values() if s.empty]
    assert [s.label for s in empty] == ['n008e'], 'one empty rung, beside the masked n008m'
    twin = ladder['n008']
    assert empty[0].sizes == twin.sizes, 'an empty rung and its twin build the same model'
    assert empty[0].nominal_variables == twin.nominal_variables, 'an empty declaration adds no column'


def test_the_masked_declaration_rungs_pair_with_a_dense_twin() -> None:
    ladder = {s.label: s for s in CASES['declarations'].ladder}
    masked = [s for s in ladder.values() if s.masked]
    assert [s.label for s in masked] == ['n008m', 'n128m'], 'the masked rungs are the low and high end of the axis'
    for shape in masked:
        twin = ladder[shape.label.removesuffix('m')]
        assert shape.sizes == twin.sizes, 'a masked rung and its twin build the same model, one keyword apart'
        assert shape.nominal_variables == twin.nominal_variables, 'the pair must agree on what live_fraction is of'


@pytest.mark.parametrize(
    ('counts', 'masked', 'complaint'),
    [
        pytest.param((2, 8), (4,), 'no dense twin', id='masked-without-a-twin'),
        pytest.param((2, 8), (3,), 'does not split', id='masked-count-that-does-not-divide-the-pool'),
    ],
)
def test_a_masked_rung_without_a_dense_twin_is_refused(counts, masked, complaint) -> None:
    """The pair is the measurement, so half of one is a broken ladder, not a rung."""
    with pytest.raises(ValueError, match=complaint):
        _declaration_sweep(pool=8, snapshots=10, counts=counts, masked=masked)


@pytest.mark.parametrize(
    ('empty', 'per_kind', 'complaint'),
    [
        pytest.param((4,), 1, 'no dense twin', id='empty-without-a-twin'),
        pytest.param((2,), 0, 'at least one declaration', id='empty-rung-that-adds-nothing'),
    ],
)
def test_an_empty_rung_without_a_twin_or_declarations_is_refused(empty, per_kind, complaint) -> None:
    with pytest.raises(ValueError, match=complaint):
        _declaration_sweep(pool=8, snapshots=10, counts=(2, 8), empty=empty, per_kind=per_kind)


@pytest.mark.parametrize(
    ('label', 'sweep'),
    [
        pytest.param('n008', 'declaration', id='dense-rung'),
        pytest.param('n008m', 'declaration', id='masked-rung'),
        pytest.param('n008e', 'declaration', id='empty-rung'),
        pytest.param('d50', 'density', id='density-rung'),
        pytest.param('w10', 'width', id='width-rung'),
        pytest.param('m', 'size ladder', id='size-rung'),
    ],
)
def test_every_rung_label_lands_in_its_own_sweep(label: str, sweep: str) -> None:
    """A masked rung is the declaration sweep's, not the size ladder's."""
    found = report._sweep_of(label)
    named = {
        report._DECLARATION_RUNG: 'declaration',
        report._DENSITY_RUNG: 'density',
        report._WIDTH_RUNG: 'width',
        None: 'size ladder',
    }
    assert named[found] == sweep, f'{label} belongs to the {sweep} axis'


@pytest.mark.parametrize(
    ('label', 'printed'),
    [
        pytest.param('n008', '8', id='count'),
        pytest.param('n128', '128', id='larger-count'),
        pytest.param('n008m', '8 masked', id='masked-twin-prints-beside-its-count'),
        pytest.param('n008e', '8 + empty', id='empty-twin-prints-beside-its-count'),
    ],
)
def test_a_declaration_rung_prints_its_count_and_whether_it_is_masked(label: str, printed: str) -> None:
    assert report._rung_value(label) == printed, 'the sweep column is read straight off the rung label'


def test_a_masked_rung_sorts_after_the_twin_it_ties_with() -> None:
    """A vacuous mask leaves the column count identical, so the label breaks the tie."""
    rows = report.best(
        [
            _timing(arm, case='declarations', size=size, counts={'columns': 1000, 'rows': 100, 'nonzeros': 1000})
            for size in ('n128m', 'n008', 'n128', 'n008m')
            for arm in ('specsolve', 'linopy')
        ]
    )
    order = report.sizes_of('declarations', rows, 'lp', sweep=report._DECLARATION_RUNG)
    assert order == ['n008', 'n008m', 'n128', 'n128m'], 'each rung is followed by its masked twin, counts tied'


def test_the_declaration_rungs_do_not_share_a_cache_key() -> None:
    keys = [s.key for s in CASES['declarations'].ladder]
    assert len(set(keys)) == len(keys), "rungs sharing a cache key would read each other's data and generated model"


def test_the_declaration_sweep_holds_the_model_size_flat() -> None:
    ladder = CASES['declarations'].ladder
    totals = {s.sizes['declaration'] * s.sizes['unit'] * s.sizes['snapshot'] for s in ladder}
    assert len(totals) == 1, 'a rung that moves total variables confounds the declaration axis with model size'
    assert {s.nominal_variables for s in ladder} == totals, (
        'nominal_variables must count every declaration, or live_fraction misreports the sweep'
    )


@pytest.mark.parametrize('name', [pytest.param(n, id=n) for n in sorted(CASES) if CASES[n].generate_spec is None])
def test_a_static_case_still_reads_its_committed_model(name: str) -> None:
    case = CASES[name]
    assert case.spec is not None and case.spec.exists(), 'a static case names a committed YAML file'
    assert case.spec_path(case.ladder[0]) == case.spec, (
        'spec_path must stay the committed file for every case that does not generate one'
    )


def test_the_milp_case_lowers_with_both_domains() -> None:
    """`commitment` only measures the vtype stream if the plan actually carries it."""
    from mathspec import to_spec

    program = to_spec(str(CASES['commitment'].spec)).program
    domains = {n: v.domain for n, v in program.variables.items()}
    assert domains == {'u': 'binary', 'p': 'continuous'}, (
        'the MILP case must declare one binary and one continuous variable, or vtype streaming goes unmeasured'
    )


def test_the_floor_builds_the_model_specsolve_builds() -> None:
    """The floor's counts match specsolve's on `transport/xs`, so its headroom claim is about one model.

    Columns, rows and nonzeros are the cheap fingerprint; the objectives are
    compared by the test below.
    """
    import specsolve as sps

    case = CASES[floor.CASE]
    paths = case.data(case.ladder[0])
    floor_model = floor.arrays(floor.read(paths))

    sources = checked_sources(case, case.ladder[0].label, paths)
    with sps.build(case.spec, sources) as model:
        tables = _tables(model)
        assert floor_model.column_count == tables.column_count, 'the floor holds a different number of variables'
        assert floor_model.row_count == tables.row_count, 'the floor holds a different number of constraints'
        assert floor_model.nonzeros == tables.matrix.height, 'the floor holds a different coefficient matrix'


def test_the_floor_and_specsolve_agree_on_the_answer() -> None:
    """`check()` runs, and the two models solve to one objective; the counts match a permuted floor too."""
    ours, specsolve = floor.check()

    assert ours == pytest.approx(specsolve, rel=1e-9), (
        f'the floor solves a different model than specsolve: {ours} against {specsolve}'
    )


# ---------------------------------------------------------------------------
# every verb reaches the isolated child it is measured in
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('named_arm', sorted(ARMS))
def test_every_verb_an_isolated_pass_measures_can_be_pickled(named_arm: str) -> None:
    """`benchmem(isolate=True)` ships the action to a spawned child, so a verb
    that is not picklable raises before anything is timed (#1617)."""
    module = ARMS[named_arm]
    for verb in (
        'prepare',
        'build_and_emit',
        'build_only',
        'objective',
        'window_setup',
        'sweep',
        'window',
        'read_setup',
        'read',
        'load_setup',
        'load',
    ):
        target = getattr(module, verb, None)
        if target is None:
            continue
        try:
            pickle.loads(pickle.dumps(target))
        except Exception as exc:
            pytest.fail(f"the {named_arm} arm's {verb} does not pickle, so an isolated pass cannot measure it: {exc}")


def test_the_window_verb_is_split_so_the_build_stays_out_of_the_clock() -> None:
    """The build is outside the measured call and inside the spawned child, so
    `window_setup` and `window` come as a pair."""
    for name, module in sorted(ARMS.items()):
        assert hasattr(module, 'window') == hasattr(module, 'window_setup'), (
            f'the {name} arm offers one half of the window pair — `window_setup` builds and loads '
            f'outside the clock, `window` is what is timed, and neither means anything alone'
        )
        assert hasattr(module, 'read') == hasattr(module, 'read_setup'), (
            f'the {name} arm offers one half of the read pair — `read_setup` builds and answers '
            f'outside the clock, `read` is what is timed, and neither means anything alone'
        )
        assert hasattr(module, 'load') == hasattr(module, 'load_setup'), (
            f'the {name} arm offers one half of the load pair — `load_setup` reads the finished arrays '
            f'outside the clock, `load` is what is timed, and neither means anything alone'
        )


def test_the_window_payload_an_isolated_pass_ships_can_be_pickled() -> None:
    """The `(action, setup)` pair `benchmem(isolate=True)` pickles to its child (#1617).

    Each half can pickle on its own and the payload still carry a closure. A
    payload over 1 MiB ships pre-built state.
    """
    plugin = pytest.importorskip(
        'pytest_benchmem.pytest_plugin',
        reason='pytest-benchmem is not installed — bench/ runs through `pixi run -e bench`',
    )

    from bench.test_ladder import _CollectedSetup

    prepared = ('spec.yaml', {'p': 'p.parquet'})
    for name, module in sorted(ARMS.items()):
        if not hasattr(module, 'window'):
            continue
        setup = _CollectedSetup(partial(module.window_setup, 'highs', prepared, prepared, 'values'))
        mem_setup, tracked = plugin._pedantic_action(module.window, (), {}, setup)
        try:
            blob = pickle.dumps((tracked, mem_setup))
        except Exception as exc:
            pytest.fail(f"the {name} arm's window payload does not reach an isolated child: {exc}")
        assert len(blob) < 1024 * 1024, (
            f'the {name} arm ships {len(blob)} bytes to the child, so it carries pre-built state — '
            f'the isolated rss would measure deserializing that, not the window'
        )


def test_the_floor_arms_are_the_ones_that_time_a_load_alone() -> None:
    """The page's matrix floor is the solver's handoff alone, so both matrix arms carry the load pair and no rival does."""
    floors = sorted(name for name, module in ARMS.items() if hasattr(module, 'load'))
    assert floors == ['gurobipy-matrix', 'highspy-matrix'], 'exactly the two matrix arms time a load alone'


@pytest.mark.parametrize('floor', ['gurobipy-matrix', 'highspy-matrix'])
def test_the_load_payload_an_isolated_pass_ships_carries_no_arrays(floor: str) -> None:
    """`load_setup` runs in the spawned child, so the arrays are read there and never pickled (#1617)."""
    plugin = pytest.importorskip(
        'pytest_benchmem.pytest_plugin',
        reason='pytest-benchmem is not installed — bench/ runs through `pixi run -e bench`',
    )

    from bench.test_ladder import _CollectedSetup

    module = ARMS[floor]
    case = CASES['dispatch']
    prepared = module.prepare('dispatch', '3xs', case.data(case.shape('3xs')), {})
    setup = _CollectedSetup(partial(module.load_setup, module.SINKS[0], prepared))
    mem_setup, tracked = plugin._pedantic_action(module.load, (), {}, setup)
    blob = pickle.dumps((tracked, mem_setup))
    assert len(blob) < 1024 * 1024, (
        f'the {floor} arm ships {len(blob)} bytes to the child, so the arrays travel pickled and the '
        f'isolated rss measures deserializing them'
    )


@pytest.mark.parametrize('floor', ['gurobipy-matrix', 'highspy-matrix'])
def test_a_floor_child_reads_its_arrays_and_not_the_parquet(floor: str, tmp_path: Path) -> None:
    """The isolated pass's peak is the published floor, so nothing of the build may run in its child.

    A `load_setup` that read the parquet and ran the formulation put that
    build's peak, and the garbage it left in the allocator, under the floor's
    published memory. Deleting the parquet after `prepare` leaves `load_setup`
    nothing to build from.
    """
    module = ARMS[floor]
    case = CASES['dispatch']
    paths = case.data(case.shape('3xs'), cache=tmp_path)
    prepared = module.prepare('dispatch', '3xs', paths, {})
    for path in paths.values():
        Path(path).unlink()
    (arrays,), _ = module.load_setup(module.SINKS[0], prepared)
    assert all(len(field) for field in arrays), 'every array of the model came back from the file alone'


@pytest.mark.parametrize('floor', ['gurobipy-matrix', 'highspy-matrix'])
@pytest.mark.parametrize('case_name', ['dispatch', 'nodal', 'sector', 'network'])
def test_a_floor_loads_the_model_its_build_loads(floor: str, case_name: str) -> None:
    """`load` over `load_setup`'s arrays is the same model `build_and_emit` loads, so the floor moved only its clock."""
    module = ARMS[floor]
    reason = unmeasurable(floor, case_name, module.SINKS[0])
    if reason:
        pytest.skip(reason)
    case = CASES[case_name]
    smallest = case.ladder[0]
    prepared = module.prepare(case_name, smallest.label, case.data(smallest), {})
    args, kwargs = module.load_setup(module.SINKS[0], prepared)
    assert module.load(*args, **kwargs) == module.build_and_emit(module.SINKS[0], prepared), (
        'the load and the build hand over different columns, rows or nonzeros'
    )


def test_a_timing_record_says_which_rung_it_came_off(tmp_path: Path) -> None:
    """`test_emit` and both `test_window` changes measure the same cell, so without a phase they are one key."""
    cell = {'case_name': 'dispatch', 'size': 'xs', 'arm': 'specsolve', 'sink': 'highs'}
    doc = {
        'benchmarks': [
            {
                'name': f'{rung}[dispatch-xs-specsolve-highs]',
                'params': {**cell, **extra},
                'stats': {'median': 1.0, 'min': 1.0},
                'extra_info': {},
            }
            for rung, extra in (
                ('test_emit', {}),
                ('test_window', {'change': 'values'}),
                ('test_window', {'change': 'shape'}),
                ('test_window', {'change': 'one'}),
                ('test_window', {'change': 'coefficient'}),
                ('test_window', {'change': 'cold'}),
                ('test_window', {}),
                ('test_sweep', {}),
                ('test_read', {'into': 'frames'}),
                ('test_fresh', {}),
            )
        ]
    }
    path = tmp_path / 'latest.json'
    path.write_text(json.dumps(doc))
    phases = [r.get('phase') for r in bench_results.records(path) if r.get('record') == 'timing']
    assert phases == [
        'emit',
        'window',
        'window-reshaped',
        'window-one',
        'window-coefficient',
        'window-cold',
        'window',
        'sweep',
        'read-frames',
        'fresh',
    ], (
        'each rung names its own phase, in the order the file writes them, and a window from before '
        'the change was a parameter is the values window it measured'
    )


@pytest.mark.parametrize('change', sorted(RELOADS))
@pytest.mark.parametrize(
    ('case_name', 'rung'),
    [
        pytest.param(n, rung, id=f'{n}-{rung}')
        for n in sorted(CASES)
        for rung in ('2xs', 'xs')
        if any(s.label == rung for s in CASES[n].ladder)
    ],
)
def test_a_window_takes_the_path_its_change_names(case_name: str, rung: str, change: str) -> None:
    """`test_window`'s changes are there to measure the paths an update can take.

    The ladder checks which one ran, but only when it measures; this holds every
    case's two smallest rungs to it on every pull request, and with them that
    each rung and the one a snapshot shorter generate and build at all.
    """
    module = ARMS['specsolve']
    case = CASES[case_name]
    if change == 'coefficient' and case.coefficient is None:
        pytest.skip(f'{case_name} has no parameter inside the matrix')
    shape = case.shape(rung)
    prepared = module.prepare(case_name, rung, case.data(shape), {})
    following = prepared
    if change == 'shape':
        following = module.prepare(case_name, rung, case.data(shortened(shape)), {})
    if change == 'coefficient':
        following = (prepared[0], {case.coefficient: rescaled(prepared[1][case.coefficient])})
    args, kwargs = module.window_setup('highs', prepared, following, change)
    counts = module.window(*args, **kwargs)
    assert counts['reloaded'] == RELOADS[change], (
        f'{case_name}: a {change} window should '
        f'{"load the solver from scratch" if RELOADS[change] else "push onto the loaded solver"}'
    )


@pytest.mark.parametrize('name', sorted(ARMS))
def test_a_fresh_process_has_imported_no_library_when_its_clock_starts(name: str) -> None:
    """`test_fresh` charges the import to the arm, so nothing the harness loads may have imported it first.

    Before `bench.arms.specsolve` imported `bench.cases` inside `prepare`, its
    module scope brought numpy, pandas and polars into every fresh process
    before the clock.
    """
    module = f'bench.arms.{name.replace("-", "_")}'
    libraries = ('specsolve', 'polars', 'pandas', 'numpy', 'linopy', 'pyomo', 'highspy', 'gurobipy')
    probe = f'import sys, bench.fresh, {module}; print(" ".join(m for m in {libraries!r} if m in sys.modules))'
    child = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
    assert child.stdout.split() == [], (
        f'{name}: {child.stdout.strip()} imported before the clock starts, so charged to nobody'
    )


def test_a_fresh_process_reports_its_window_and_its_peak() -> None:
    """`bench.fresh` is a child the ladder only reads as JSON, so a break in it shows as a missing key."""
    case = CASES['dispatch']
    prepared = ARMS['specsolve'].prepare('dispatch', '2xs', case.data(case.shape('2xs')), {})
    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / 'payload.pickle'
        payload.write_bytes(pickle.dumps(('specsolve', 'highs', prepared)))
        counts = _fresh(payload)
    assert counts['columns'] == case.shape('2xs').nominal_variables, 'the child built the rung it was handed'
    assert counts['phases']['first_window'] > 0, 'the arm is timed inside the child'
    assert counts['peak_rss_bytes'] > 0, 'the child reports its own peak, which benchmem cannot see'


@pytest.mark.parametrize(('verb', 'method'), sorted(TIMED_THROUGH.items()))
def test_a_checkout_without_the_method_a_verb_is_timed_through_skips_it(
    verb: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This harness can run against an older checkout's `src/`.

    A base with no `Engine.handoff` raised in every window cell, which failed
    the base pass, so nothing was compared. This checkout has no `Engine`, so
    one without the method stands in for the older base.
    """
    assert unsupported(verb) is None, 'this checkout, whose Model runs the lifecycle, takes every verb'
    older = ModuleType('specsolve._engine.engine')
    older.Engine = type('Engine', (), {})
    monkeypatch.setitem(sys.modules, 'specsolve._engine.engine', older)
    assert unsupported(verb) == f'this checkout has no Engine.{method}, which the {verb} is timed through'


def test_a_window_measurement_is_not_published_as_a_build(tmp_path: Path) -> None:
    """A later window is faster than the build, so in the same key it would replace it.

    Both published readers take the `emit` phase; `bench.tidy` carries both.
    """
    build = _timing('specsolve', phase='emit', wall_seconds=1.0)
    window = _timing('specsolve', phase='window', wall_seconds=0.1)

    path = tmp_path / 'latest.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in (build, window)))
    _run, _gates, timings, _loop, _started = report.load(path)
    published = report.best(timings)
    assert published[('dispatch', 'm', 'lp', 'specsolve')]['wall_seconds'] == 1.0, (
        'the table publishes the build, not the faster window measured against it'
    )
    (plotted,) = plot.rows([build, window])
    assert plotted['wall_s'] == 1.0, 'and the chart page plots the build, not the window that shares its key'

    rows = list(tidy.measurements([build, window], 'run'))
    assert sorted({row['phase'] for row in rows}) == ['emit', 'window'], (
        'the long CSV carries both, under phases that tell them apart'
    )


def test_the_specsolve_arm_splits_each_verb_by_the_engine_clock() -> None:
    """Every verb reports the engine's phases, and a window only its own share of them.

    The engine's clock sums over the model's life, so a window that reported it
    whole would carry the setup's build too.
    """
    module = ARMS['specsolve']
    case = CASES['dispatch']
    prepared = module.prepare('dispatch', '3xs', case.data(case.shape('3xs')), {})

    emitted = module.build_and_emit('lp', prepared)['phases']
    assert {'attach', 'build', 'write'} <= emitted.keys(), 'an LP emit is attached, built and written'
    assert {'attach', 'build'} <= module.build_only(prepared)['phases'].keys(), 'a build is attached and built'

    args, kwargs = module.window_setup('highs', prepared, prepared, 'values')
    model = args[0]
    window = module.window(*args, **kwargs)['phases']
    assert {'attach', 'build', 'handoff'} <= window.keys(), 'a window rebuilds and hands off'
    whole = model.metrics()
    assert all(0 <= window[phase] < getattr(whole, f'{phase}_seconds') for phase in ('attach', 'build')), (
        "a window's phases are its own, not the setup's build summed in"
    )


@pytest.mark.parametrize('verb', ['emit', 'build', 'window'])
def test_the_specsolve_arm_keeps_the_laps_its_phases_sum(verb: str) -> None:
    """Every verb carries its laps, and they add up to its phases; a window's are only its own.

    The engine's log holds every lap of the model's life, so a window that
    copied it whole would carry the setup's build too.
    """
    module = ARMS['specsolve']
    case = CASES['dispatch']
    prepared = module.prepare('dispatch', '3xs', case.data(case.shape('3xs')), {})
    if verb == 'emit':
        counts = module.build_and_emit('lp', prepared)
    elif verb == 'build':
        counts = module.build_only(prepared)
    else:
        args, kwargs = module.window_setup('highs', prepared, prepared, 'values')
        counts = module.window(*args, **kwargs)
        assert len(counts['laps']) < args[0].timings().height, "a window's laps leave out the setup's"

    summed: dict[str, float] = {}
    for lap in counts['laps']:
        summed[lap['phase']] = summed.get(lap['phase'], 0.0) + lap['seconds']
    clocked = {phase: seconds for phase, seconds in counts['phases'].items() if seconds > 0}
    assert summed == pytest.approx(clocked, rel=1e-9), 'the laps of each phase add up to its clock, to rounding'
    assert {lap['entry'] for lap in counts['laps'] if lap['step'] == 'variables'}, 'a build lap names its entry'
    assert json.loads(json.dumps(counts['laps'])) == counts['laps'], 'the laps come back whole from a result file'


def test_the_specsolve_arm_reads_no_laps_off_a_checkout_without_a_lap_log() -> None:
    """A checkout from before #2207 keeps no lap log, which `bench.ab` meets on an older base."""
    assert _laps(SimpleNamespace(_engine=SimpleNamespace())) == [], 'an engine without a lap log has no laps'


def test_the_long_table_carries_each_phase_as_its_own_metric() -> None:
    record = _timing('specsolve', phase='emit', phase_seconds={'attach': 0.1, 'build': 0.4})
    rows = {row['metric']: row['value'] for row in tidy.measurements([record], 'run')}
    assert (rows['attach_seconds'], rows['build_seconds']) == (0.1, 0.4), 'each phase is a row of its own'
    assert rows['wall_seconds'] == 1.0, 'beside the wall time, not instead of it'


@pytest.mark.parametrize('into', ['frames', 'parquet'])
@pytest.mark.parametrize(
    'case_name', [pytest.param(n, id=n) for n in sorted(CASES) if any(s.label == 'xs' for s in CASES[n].ladder)]
)
def test_an_answer_reads_back_without_a_solve(case_name: str, into: str) -> None:
    """`test_read`'s synthetic answer is one the engine sets by coordinate, every case's smallest rung, both ways.

    A mixed-integer case is answered without duals, and a reader that asked for
    them would raise.
    """
    module = ARMS['specsolve']
    case = CASES[case_name]
    prepared = module.prepare(case_name, 'xs', case.data(case.shape('xs')), {})
    args, kwargs = module.read_setup(prepared, into)
    model, answer, _ = args
    assert answer.primal.len() == _tables(model).column_count, 'the answer spans every built column'
    assert (answer.dual is None) == bool(readback.discrete_variables(model._built)), (
        'duals exactly where a real solve leaves them: none for a model with an integer variable'
    )
    assert module.read(*args, **kwargs)['columns'] == answer.primal.len(), 'and reads back the build it answered'


def test_the_read_times_what_a_solve_attaches_after_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """`test_read` took the engine's answer straight, so work `Model.solve` adds after it went unmeasured.

    A digest computed on save moved from the engine into `Model.solve`, and
    the read's memory fell to what a save without it costs (#1904).
    """
    module = ARMS['specsolve']
    case = CASES['dispatch']
    args, kwargs = module.read_setup(module.prepare('dispatch', 'xs', case.data(case.shape('xs')), {}), 'parquet')
    model = args[0]
    with_record_fields = model._with_record_fields
    calls: list[object] = []
    monkeypatch.setattr(model, '_with_record_fields', lambda *given: calls.append(given) or with_record_fields(*given))
    module.read(*args, **kwargs)
    assert len(calls) == 1, 'the answer passes once through the step a solve takes after the engine'


@pytest.mark.parametrize(
    'case_name', [pytest.param(n, id=n) for n in sorted(CASES) if any(s.label == 'xs' for s in CASES[n].ladder)]
)
def test_a_sweep_loads_once_and_says_what_the_solver_took(case_name: str) -> None:
    """`test_sweep` asserts one load and attributes the solve, on every case's smallest rung."""
    module = ARMS['specsolve']
    case = CASES[case_name]
    counts = module.sweep('highs', module.prepare(case_name, 'xs', case.data(case.shape('xs')), {}))
    assert counts['loads'] == 1, 'the first slice loads and every later one, its values unchanged, pushes'
    assert counts['phases']['solve'] > 0, "the solver's share is attributed, not left inside the wall time"


def test_a_sink_whose_solver_is_not_installed_is_skipped_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every arm reaching a solver sink skips, naming the package, rather than failing inside the clock."""
    import importlib.util

    from bench import arms

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *a: None if name == 'xpress' else real(name, *a))
    reason = arms.unmeasurable('specsolve', 'dispatch', 'xpress')
    assert reason is not None and 'xpress' in reason, 'a missing solver package names itself as the reason'


@pytest.mark.parametrize('named_sink', harness.SINKS)
def test_every_sink_has_a_caption_the_report_prints(named_sink: str) -> None:
    """A table for a sink the report has no sentence for would raise when the page is written."""
    assert report._SEAM.get(named_sink), (
        f'{named_sink} reaches the report with nothing saying what each arm ended up holding'
    )


class _CallsTwice:
    """A benchmark fixture that calls its target as CodSpeed's instruments do on Python 3.12.

    A plain call runs the target twice on the same arguments, a warm-up then the
    measured one; the pedantic form runs `setup` before each.
    """

    def __call__(self, target: Any, *args: Any) -> Any:
        target(*args)
        return target(*args)

    def pedantic(self, target: Any, args: tuple = (), kwargs: dict | None = None, setup: Any = None, **_: Any) -> Any:
        out = None
        for _ in range(2):
            args, kwargs = setup() if setup is not None else (args, kwargs or {})
            out = target(*args, **kwargs)
        return out


def test_a_window_under_codspeed_starts_every_call_from_its_setup() -> None:
    """A `shape` window updates onto the shorter rung, so a second call on the same model has nothing left to reload.

    `_rounds` handed CodSpeed one setup and the plain call, and its memory
    instrument failed every `shape` window at `s`; its wall-time instrument
    returned the first call and timed the later ones, so it measured the push
    path in silence.
    """
    from bench.test_ladder import _rounds

    module = ARMS['specsolve']
    case = CASES['dispatch']
    shape = case.shape('xs')
    prepared = module.prepare('dispatch', 'xs', case.data(shape), {})
    shorter = module.prepare('dispatch', 'xs', case.data(shortened(shape)), {})
    request = SimpleNamespace(config=SimpleNamespace(option=SimpleNamespace()))
    counts = _rounds(
        _CallsTwice(), request, module.window, setup=partial(module.window_setup, 'highs', prepared, shorter, 'shape')
    )
    assert counts['reloaded'], 'the measured call is a window onto the full rung, as the setup built it'


@pytest.mark.parametrize('verb', ['build_and_emit', 'build_only', 'objective'])
def test_the_in_memory_arm_runs_on_the_in_memory_engine_and_leaves_the_default(
    verb: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timed rounds of every arm share one process, so the affinity is the arm's call and no other arm's."""
    from bench.arms import specsolve, specsolve_in_memory

    seen: list[str | None] = []
    monkeypatch.setattr(specsolve, verb, lambda *args: seen.append(os.environ.get('POLARS_ENGINE_AFFINITY')))
    monkeypatch.delenv('POLARS_ENGINE_AFFINITY', raising=False)
    getattr(specsolve_in_memory, verb)(*(('highs', None) if verb == 'build_and_emit' else (None,)))
    assert seen == ['in-memory'], f'the {verb} ran on affinity {seen}, not on in-memory'
    assert 'POLARS_ENGINE_AFFINITY' not in os.environ, 'the arm left its affinity on the process for the next arm'


# ---------------------------------------------------------------------------
# the A/B: two checkouts, one grid
# ---------------------------------------------------------------------------

AB_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ('ratios', 'expected'),
    [
        pytest.param([0.9] * 6, 'faster', id='six of six faster'),
        pytest.param([1.1] * 6, 'slower', id='six of six slower'),
        pytest.param([0.9] * 5 + [1.1], 'no change', id='five near, one far the other way, is chance at 5%'),
        pytest.param([0.8, 0.82, 0.79, 0.81, 0.8, 1.02], 'faster', id='five far outweigh one near the other way'),
        pytest.param([0.5], 'no change', id='one round has no spread to test against'),
        pytest.param([0.9] * 9 + [1.1], 'faster', id='nine of ten'),
    ],
)
def test_an_ab_verdict_is_a_two_sided_t_test_on_the_log_ratios(ratios: list[float], expected: str) -> None:
    assert verdict(ratios) == expected


@pytest.mark.parametrize(
    ('t', 'df'),
    [
        pytest.param(12.706, 1, id='df 1'),
        pytest.param(4.303, 2, id='df 2'),
        pytest.param(2.571, 5, id='df 5'),
        pytest.param(2.228, 10, id='df 10'),
        pytest.param(2.042, 30, id='df 30'),
    ],
)
def test_the_t_tail_is_five_percent_at_the_tabled_critical_value(t: float, df: int) -> None:
    assert _t_tail(t, df) == pytest.approx(0.05, abs=1e-3), 'the two-sided 5% points of a t table'


@pytest.mark.parametrize(
    ('p_values', 'expected'),
    [
        pytest.param([0.001, 0.02, 0.04, 0.5], 0.02, id='0.04 is above its step of 3/4 of 5%'),
        pytest.param([0.03] * 20, 0.03, id='twenty at 3% all pass the last step'),
        pytest.param([0.03] + [1.0] * 19, -1.0, id='one at 3% among nineteen nulls passes nothing'),
        pytest.param([], -1.0, id='no p-values pass nothing'),
    ],
)
def test_the_threshold_is_benjamini_and_hochbergs_step_up(p_values: list[float], expected: float) -> None:
    assert threshold(p_values) == expected


def test_a_lone_verdict_among_many_quiet_cells_is_judged_as_chance() -> None:
    """A cell at p = 0.027 reads slower on its own and no change among nineteen cells that held."""
    moved = [1.10, 1.12, 1.02, 1.15, 0.99, 1.08]
    alone = Row('moved', base=[_timed_run(1.0)] * 6, head=[_timed_run(r) for r in moved])
    held = [Row(f'held-{i}', base=[_timed_run(1.0)] * 6, head=[_timed_run(1.0)] * 6) for i in range(19)]
    assert p_value(alone.ratios) < 0.05, 'the cell passes a test of its own'
    assert alone.verdict == 'slower'

    judge([alone, *held])

    assert alone.verdict == 'no change', 'one of twenty at p = 0.027 is what chance gives'


def test_a_pypsa_model_is_a_cell_only_where_a_run_asks_for_it() -> None:
    """A run over the grid's sizes, the default among them, does not wait on PyPSA's models."""
    assert [c for c in ids(['pypsa']) if c.startswith('pypsa-')] == [
        'pypsa-carbon_management',
        'pypsa-carbon_management_unified',
    ], '--sizes pypsa runs both, in PYPSA order'
    assert not [c for c in ids(list(SIZES)) if c.startswith('pypsa-')], 'and no grid size does'


@pytest.mark.parametrize(
    ('name', 'tables'),
    [
        pytest.param('carbon_management', 373, id='as PyPSA hands it over'),
        pytest.param('carbon_management_unified', 36, id='every component under one dimension'),
    ],
)
def test_the_captured_carbon_management_reads_as_its_spec_declares(name: str, tables: int) -> None:
    """Every source of the capture tidies, so a change to what loading refuses fails here rather than in an A/B."""
    import specsolve as sps

    captured = cell(f'pypsa-{name}')
    assert len(sps.tidy(captured.spec, captured.sources)) == tables, 'one table per source the spec reads'


def test_both_shapes_of_carbon_management_build_a_model_of_one_size() -> None:
    """The unified spec is PyPSA's model in another shape, so an edit to either that changes the model fails here."""
    import specsolve as sps

    sizes = []
    for name in PYPSA:
        captured = cell(f'pypsa-{name}')
        metrics = sps.build(captured.spec, captured.sources).metrics()
        sizes.append((metrics.columns, metrics.rows, metrics.nonzeros))
    assert sizes == [(2_131_927, 4_418_981, 9_787_131)] * 2, "both build #2130's counts"


@pytest.mark.parametrize('name', list(SHAPES))
def test_every_grid_shape_builds_and_solves_where_highs_can(name: str) -> None:
    """A shape the language refuses would read as an error on both sides and prove nothing."""
    import specsolve as sps

    shape = SHAPES[name]
    model = sps.build(spec(shape), tables(shape, 24))
    assert model.metrics().columns > 0
    if not shape.quadratic:
        assert sps.solve(spec(shape), tables(shape, 24), solver_name='highs').status == 'ok'


def test_an_ab_of_a_checkout_against_itself_builds_one_model() -> None:
    """The timing verdict is not asserted: at a 5% level one run in twenty calls one checkout faster or slower than itself."""
    [row] = compare(['grid-baseline-tiny'], AB_ROOT, AB_ROOT, rounds=2)
    assert row.error is None, row.error
    assert row.base[0]['fingerprint'] == row.head[0]['fingerprint'], 'one checkout built two different models'
    assert row.base[1]['fingerprint'] is None, 'only the first round digests the model, off the clock'
    assert row.verdict != 'differs', 'one model on both sides was judged as two'


def test_a_focus_times_one_function_and_says_where_it_is_not_reached() -> None:
    reached, missed = compare(
        ['grid-baseline-tiny', 'grid-bounds-none-tiny'],
        AB_ROOT,
        AB_ROOT,
        rounds=1,
        focus='specsolve._attached:AttachedSources.dense_values',
    )
    assert reached.base[0]['calls'] > 0, 'a model with bounds over every dimension reads its bound by position'
    assert reached.base[0]['seconds'] < reached.base[0]['total_seconds'], 'the focus clock counts only the function'
    assert missed.verdict == 'not reached', 'a model with no bound table never calls it'


def test_a_focus_on_a_name_the_checkout_lacks_is_an_error() -> None:
    [row] = compare(['grid-baseline-tiny'], AB_ROOT, AB_ROOT, rounds=1, focus='specsolve._api:no_such_function')
    assert row.verdict == 'error'
    assert 'no such function' in (row.error or '')


def test_an_ab_refuses_to_measure_a_checkout_it_did_not_import(tmp_path: Path) -> None:
    """With the tree's `src` missing, the installed specsolve would answer for it and both sides would agree."""
    worker = Worker(tmp_path, op='build', focus=None)
    try:
        with pytest.raises(RuntimeError, match='not from the checkout under test'):
            worker.ask('grid-baseline-tiny', fingerprint=None)
    finally:
        worker.close()


def test_a_cell_that_fails_leaves_the_worker_to_measure_the_next() -> None:
    worker = Worker(AB_ROOT, op='build', focus=None)
    try:
        with pytest.raises(RuntimeError, match='KeyError'):
            worker.ask('grid-no-such-shape-tiny', fingerprint=None)
        assert worker.ask('grid-baseline-tiny', fingerprint=None)['seconds'] > 0
    finally:
        worker.close()


def test_a_memory_run_judges_each_peak_in_its_own_process() -> None:
    [row] = compare(['grid-baseline-tiny'], AB_ROOT, AB_ROOT, rounds=1, memory=True)
    assert row.error is None, row.error
    assert row.metric == 'peak_mb', 'a memory run judges the peak, not the clock'
    assert row.ratios[0] == row.head[0]['peak_mb'] / row.base[0]['peak_mb']


@pytest.mark.parametrize(
    ('memory', 'builds'),
    [
        pytest.param(True, 1, id='a memory run builds once'),
        pytest.param(False, 2, id='a timed run builds once off the clock first'),
    ],
)
def test_a_memory_peak_is_of_a_process_that_built_once(
    memory: bool, builds: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The peak is the highest the process ever stood, so a build off the clock is inside it.

    A memory run used to build twice, as a timed run does. Its peak then turned
    on whether the first model's garbage was collected before the second build
    reached its own peak: over six processes on one tree `grid-worst-l` peaked
    between 591 and 667 MB built twice, and between 572 and 580 MB built once
    (#2143). The stand-in `specsolve` under the tree counts the builds of a
    real worker process.
    """
    package = tmp_path / 'src/specsolve'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        'import os\n'
        'from types import SimpleNamespace\n'
        '\n'
        'import polars as pl\n'
        '\n'
        '\n'
        'def build(spec, sources):\n'
        "    with open(os.environ['AB_BUILDS'], 'a') as log:\n"
        "        log.write('built\\n')\n"
        "    no_clocks = pl.DataFrame({'phase': [], 'seconds': []})\n"
        '    return SimpleNamespace(metrics=lambda: SimpleNamespace(columns=1, rows=1, phases=no_clocks))\n'
    )
    log = tmp_path / 'builds'
    monkeypatch.setenv('AB_BUILDS', str(log))
    workers = {} if memory else {'base': Worker(tmp_path, op='build', focus=None)}
    try:
        _ask(workers, {'base': tmp_path}, 'base', 'grid-baseline-tiny', 'build', None, None)
    finally:
        for worker in workers.values():
            worker.close()
    built = len(log.read_text().splitlines())
    assert built == builds, f'the worker built {built} times: a peak is of one build, a timing of the second of two'


def _timed_run(seconds: float, **phases: float) -> dict[str, Any]:
    """One worker answer: its total and the seconds it spent in each phase."""
    return {'seconds': seconds, 'calls': None, 'fingerprint': None, 'columns': 1, 'rows': 1, 'phases': phases}


def test_the_raw_table_holds_every_number_the_report_takes_its_medians_from() -> None:
    """A PR's table prints medians; the raw table keeps each round, paired, so two runs pool by a concat."""
    base = [{'seconds': s, 'calls': None, 'peak_mb': 300.0, 'phases': {'build': s / 2}} for s in (0.10, 0.12, 0.11)]
    head = [{'seconds': s, 'calls': None, 'peak_mb': 290.0, 'phases': {'build': s / 2}} for s in (0.08, 0.09, 0.07)]
    numbers = raw([Row('grid-baseline-s', base=base, head=head)], base='b0', head='h0', op='build')

    whole = numbers.filter(phase='', metric='seconds').sort('side', 'round')
    assert whole['value'].to_list() == [0.10, 0.12, 0.11, 0.08, 0.09, 0.07], 'every round on each side, in order'
    assert whole.filter(side='head', round=1)['value'].item() == head[1]['seconds'], (
        'round pairs a head number with the base number measured beside it'
    )
    assert numbers.filter(phase='build').height == 6, 'each phase clock, every round, both sides'
    assert numbers.filter(metric='calls').is_empty(), 'a number the worker did not produce is an absent row'
    assert set(numbers['base']) == {'b0'} and set(numbers['op']) == {'build'}, 'each row names what it measured'


def test_a_raw_table_of_nothing_still_has_its_columns() -> None:
    """A run whose every cell errored writes a table another run still concatenates onto."""
    assert dict(raw([], base='b0', head='h0', op='build').schema) == RAW_SCHEMA, 'the schema, not an empty frame'


def _phase_lines(row: Row) -> dict[str, list[str]]:
    """*row*'s lines of the phase table, keyed by phase, each split into its cells."""
    return {
        cells[1]: cells
        for cells in (
            [c.strip() for c in line.strip('|').split('|')] for line in phase_table([row])[5:] if line.startswith('|')
        )
    }


def test_a_slower_cell_names_the_phase_that_moved() -> None:
    """The totals say a cell got slower; the phase table says it was the build, and the solve held."""
    row = Row(
        'c',
        base=[_timed_run(2.0, build=1.0, solve=1.0)] * 6,
        head=[_timed_run(3.0, build=2.0, solve=1.0)] * 6,
    )
    lines = _phase_lines(row)

    assert row.verdict == 'slower', 'the total moved'
    assert lines['build'][-1] == 'slower', f'the build moved: {lines["build"]}'
    assert lines['solve'][-1] == 'no change', f'the solve held: {lines["solve"]}'


def test_the_phase_table_says_how_many_of_its_verdicts_chance_may_have_made() -> None:
    """Hundreds of phase rows read faster or slower by chance alone, so the table says how many of those that moved may be."""
    row = Row(
        'c',
        base=[_timed_run(2.0, build=1.0, solve=1.0)] * 6,
        head=[_timed_run(3.0, build=2.0, solve=1.0)] * 6,
    )
    assert phase_table([row])[-1] == (
        '1 slower, 1 no change. The verdicts hold the false discovery rate at 5% over these 2 phases: '
        'of the 1 that moved, about 0.1 may be chance.'
    ), 'the verdicts counted, and the share chance may have made'


@pytest.mark.parametrize('cell_id', [c for c in update_ids(['tiny']) if '-grid-' not in c or '-grid-baseline-' in c])
def test_every_update_cell_steps_on_from_where_its_last_measurement_stopped(cell_id: str) -> None:
    """A step that solved nothing, or a second measurement that started its change over, would time the wrong loop."""
    from bench.ab import worker

    target = update_cell(cell_id)
    change = target.change
    worker._STANDING.pop(target.id, None)
    first = worker._update(target)
    start = time.perf_counter()
    second = worker._update(target)
    elapsed = time.perf_counter() - start
    assert sum(second.phases.values()) * target.steps <= elapsed, 'the phases split the steps, they do not repeat them'
    assert worker._STANDING[target.id].step == 2 * target.steps, 'the second measurement continues the first'
    assert second.numbers()['status'][0] == 'ok', f'{change}: the last step solved'
    assert second.phases.get('solve', 0) > 0, 'a step solves'
    if change in NUMBERS_ONLY:
        assert first.loads == second.loads == 0, f'{change} changes numbers only, so it pushes onto the loaded solver'


def test_an_update_cell_names_a_change_and_a_size_the_module_has() -> None:
    with pytest.raises(KeyError, match='no such update cell'):
        update_cell('update-rename-plain-tiny')
    with pytest.raises(KeyError, match='no such update cell'):
        update_cell('update-add-row-grid-baseline-tiny')


def test_an_update_ab_reports_each_step_and_the_solver_it_took() -> None:
    [row] = compare(['update-add-row-linked-tiny'], AB_ROOT, AB_ROOT, rounds=1, op='update')
    assert row.error is None, row.error
    assert row.base[0]['fingerprint'] == row.head[0]['fingerprint'], 'one checkout solved two different models'
    assert row.base[0]['loads'] is not None, 'an update cell says how many of its steps loaded a new solver'
    assert 'new solver per step' in table([row], []), 'and the table shows it'


def test_a_native_ab_holds_each_side_s_update_to_the_bare_highspy_call() -> None:
    [row] = compare(['update-coefficient-plain-tiny'], AB_ROOT, AB_ROOT, rounds=1, op='native')
    assert row.error is None, row.error
    run = row.head[0]
    row.base = row.head
    assert run['native'] > 0, 'the bare call takes some time'
    assert 0 < run['library'] < sum(run['phases'].values()), 'the library takes part of the step'
    [line] = [x for x in native_table([row]) if x.startswith('| `update-')]
    said = 'met' if _update_seconds(run) <= goal(run['native']) else 'missed'
    assert line.endswith(f'| {said} |'), 'one round, so the medians are its numbers'


def test_an_update_ab_takes_no_bare_call() -> None:
    row = Row('c', base=[_timed_run(1.0, build=1.0)] * 3, head=[_timed_run(1.0, build=1.0)] * 3)
    assert native_table([row]) == [], 'only --op native prints the comparison'


@pytest.mark.parametrize(
    ('update', 'head', 'said'),
    [pytest.param(1.3, 1.3, 'met', id='at-the-goal'), pytest.param(1.4, 1.4, 'missed', id='over-it')],
)
def test_the_goal_leaves_out_the_solve_and_the_readback(update: float, head: float, said: str) -> None:
    """A solve ten times the bare call changes no verdict, and the split adds up to the update."""
    run = _timed_run(20.0, build=update, solve=10.0, readback=5.0) | {'native': 1.0, 'library': 1.1}
    cells = native_table([Row('c', base=[run] * 3, head=[run] * 3)])[-1].split(' | ')
    assert cells[6] == f'{head:.3g}', "head's update over the bare call"
    assert cells[7:9] == ['100', f'{(update - 1.1) * 1e3:.3g}'], 'extra library time, then our own'
    assert cells[9].startswith(said), 'and the verdict'


@pytest.mark.parametrize(
    ('bare', 'limit'),
    [
        pytest.param(0.00006, 0.001, id='a-few-values-get-one-ms'),
        pytest.param(0.0015, 0.00195, id='a-whole-vector-gets-1.3-times'),
    ],
)
def test_the_goal_is_the_larger_of_a_multiple_and_one_ms(bare: float, limit: float) -> None:
    """One polars query takes longer than 0.3 times a call that sends three bounds (#2422)."""
    assert goal(bare) == pytest.approx(limit), 'seconds in, seconds out'


@pytest.mark.parametrize('change', NUMBERS_ONLY)
def test_the_bare_calls_solve_to_what_specsolve_does_at_every_step(change: str) -> None:
    from bench.ab import worker

    target = update_cell(f'update-{change}-linked-tiny')
    worker._STANDING.pop(target.id, None)
    updated = worker._against_native(target)
    assert updated.native, 'a step whose objectives differ raises, so reaching here is the agreement'


def test_only_the_calls_from_listen_until_run_count_as_the_update_s(monkeypatch: pytest.MonkeyPatch) -> None:
    from bench.ab import native

    now = [0.0]
    monkeypatch.setattr(native.time, 'perf_counter', lambda: now[0])

    class Highs:
        def send(self) -> None:
            now[0] += 1.0

        def run(self) -> None:
            now[0] += 10.0

        def read(self) -> None:
            now[0] += 100.0

    handle = native.TimedHandle(Highs())
    handle.read()
    for _ in range(2):
        handle.listen()
        handle.send()
        now[0] += 1000.0
        handle.send()
        handle.run()
        handle.read()
    assert handle.seconds == 4.0, (
        'two steps of two calls, without the run, the reads after it or the time between calls'
    )


def test_a_measurement_leaves_the_solver_s_own_handle_behind() -> None:
    from bench.ab import worker
    from bench.ab.native import TimedHandle

    target = update_cell('update-rhs-plain-tiny')
    worker._against_native(target)
    solver = worker._STANDING[target.id].model._solver
    assert not isinstance(solver.handle, TimedHandle), (
        'a wrapper left on would be wrapped again by the next measurement'
    )


def test_a_step_that_loads_a_new_solver_has_no_library_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The new solver's handle is not the one that was wrapped, so its seconds would read as next to none."""
    from bench.ab import worker
    from specsolve._sinks.highs import Highs

    target = update_cell('update-rhs-plain-tiny')
    monkeypatch.setattr(Highs, 'keeps', lambda *args, **kwargs: False)
    updated = worker._against_native(target)
    assert updated.loads == 1.0, 'every step loads'
    assert updated.library is None, 'no split rather than a wrong one'


def test_the_native_model_refuses_another_objective_and_another_shape() -> None:
    import specsolve as sps
    from bench.ab.native import NativeHighs

    cell = update_cell('update-add-row-plain-tiny')
    sources = cell.model.sources('tiny')
    with sps.build(cell.model.spec, sources) as model:
        bare = NativeHighs(_tables(model), {'threads': 1})
        with pytest.raises(ValueError, match='and specsolve to -1'):
            bare.step(_tables(model), -1.0)
        model.update(cell.model.changes['add-row'](sources, 0))
        with pytest.raises(ValueError, match='not numbers alone'):
            bare.step(_tables(model), 0.0)


def test_a_solve_cell_reports_the_size_of_the_model_it_solved() -> None:
    """A solve run left the table's columns and rows blank, though the result's metrics hold them."""
    from bench.ab import worker
    from bench.ab.grid import cell

    solved = worker._solve(cell('grid-baseline-tiny'))
    metrics = solved.result.metrics
    assert solved.sizes == {'columns': metrics.columns, 'rows': metrics.rows}, 'the size the solve itself reports'
    assert min(solved.sizes.values()) > 0, f'a model with columns and rows: {solved.sizes}'


def test_the_garbage_of_earlier_cells_is_collected_before_the_clock_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full pass of 43 to 72 ms fell inside one side's timed build of a cell and read as +133% (#2300)."""
    from bench.ab import worker
    from bench.ab.grid import cell

    events: list[str] = []
    monkeypatch.setattr(worker.gc, 'collect', lambda: events.append('collect'))
    monkeypatch.setattr(worker.time, 'perf_counter', lambda: events.append('clock') or 0.0)

    def run(target: Any) -> SimpleNamespace:
        events.append('run')
        return SimpleNamespace(phases={}, sizes={}, numbers=dict)

    worker._measure(cell('grid-baseline-tiny'), run, None, set(), memory=False, fingerprint=None)
    assert events == ['run', 'collect', 'clock', 'run', 'clock'], 'the warm run, then a collection, then the timed run'


def test_a_phase_only_head_clocked_reads_a_dash_and_takes_no_verdict() -> None:
    """A base older than a phase has none of it, so there is nothing to compare it with."""
    row = Row('c', base=[_timed_run(1.0, build=1.0)] * 6, head=[_timed_run(1.0, load=0.1, build=0.9)] * 6)
    lines = _phase_lines(row)

    assert list(lines) == ['load', 'build'], 'the phases in the order head ran them'
    assert lines['load'][2] == '—', f'base has no load: {lines["load"]}'
    assert lines['load'][-1] == '—', f'and no verdict on it: {lines["load"]}'


def test_a_memory_comparison_reports_no_phases() -> None:
    """The phases are clocks, and a memory run's verdict is on its peak, so their table would mislead."""
    run = {**_timed_run(1.0, build=1.0), 'peak_mb': 100.0}

    assert 'Where the time went' not in table(
        [Row('c', base=[run] * 6, head=[run] * 6, metric='peak_mb')], [], memory=True
    )
    assert 'Where the time went' in table([Row('c', base=[run] * 6, head=[run] * 6)], [])


def test_two_different_models_fail_however_fast() -> None:
    def run(seconds: float) -> dict[str, Any]:
        return {'seconds': seconds, 'calls': None, 'fingerprint': None}

    row = Row('c', base=[run(1.0)] * 6, head=[run(0.5)] * 6, model='different')
    assert row.verdict == 'differs'
    row.model = 'last bits'
    assert row.verdict == 'faster', 'a sum in another order is the same model, and keeps its verdict'


@pytest.mark.parametrize(
    ('change', 'same'),
    [
        pytest.param(lambda n: {**n, 'cost': np.nextafter(n['cost'], np.inf)}, True, id='every cost one ulp up'),
        pytest.param(lambda n: {**n, 'cost': n['cost'] * (1 + 1e-9)}, False, id='a cost moved by a part in a billion'),
        pytest.param(lambda n: {**n, 'rows.row': n['rows.row'] + 1}, False, id='an integer moved by one'),
        pytest.param(lambda n: {**n, 'cost': n['cost'][:-1]}, False, id='one cost fewer'),
        pytest.param(lambda n: {k: v for k, v in n.items() if k != 'cost'}, False, id='a field missing'),
        pytest.param(
            lambda n: {**n, 'rhs': np.array([1e9, 4.76837158203125e-07])},
            True,
            id='a sum that cancels to zero, off by the last bits of its terms',
        ),
        pytest.param(
            lambda n: {**n, 'rhs': np.array([1e9, 1e-2])}, False, id='a number near zero moved past those last bits'
        ),
        pytest.param(
            lambda n: {**n, 'cols.ub': np.array([np.inf, 2.0])}, False, id='a bound moved beside an infinite one'
        ),
    ],
)
def test_numbers_in_their_last_bits_are_one_model_and_anything_more_is_not(
    tmp_path: Path, change: Any, same: bool
) -> None:
    numbers = {
        'cost': np.array([1.0, 2.5, 1e6]),
        'rhs': np.array([1e9, 0.0]),
        'cols.ub': np.array([np.inf, 1.0]),
        'rows.row': np.arange(3),
    }
    np.savez(tmp_path / 'base.npz', **numbers)
    np.savez(tmp_path / 'head.npz', **change(numbers))
    assert same_model(tmp_path / 'base.npz', tmp_path / 'head.npz') is same


def test_the_checkouts_are_removed_after_the_run() -> None:
    with checkouts('HEAD', 'HEAD') as trees:
        paths = [path for _, path in trees]
        assert all((path / 'src' / 'specsolve').is_dir() for path in paths)
    assert not any(path.exists() for path in paths), 'a worktree left behind holds a gigabyte and a branch lock'


# --------------------------------------------------------------------------
# the pull request comment


def _results(directory: Path, *timings: dict[str, Any], name: str = 'latest-highs-dispatch.jsonl') -> Path:
    """A results directory holding one `.jsonl` file of *timings*, the shape `bench.results` reads verbatim."""
    directory.mkdir(parents=True, exist_ok=True)
    run = {'record': 'run', 'cpu': 'box', 'cores': 8, 'platform': 'Linux', 'python': '3.12', 'versions': {}}
    (directory / name).write_text('\n'.join(json.dumps(r) for r in (run, *timings)) + '\n')
    return directory


def _pair(**over: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """specsolve at 1 s and 1 GB, and linopy at 4 s, on one cell."""
    return _timing('specsolve', sink='highs', **over), _timing('linopy', sink='highs', wall_seconds=4.0, **over)


@pytest.mark.parametrize(
    ('pr', 'base', 'shown', 'absent'),
    [
        pytest.param(
            _pair(),
            _pair(),
            ['| m | 1k | 1 s → 1 s (1.00x) | 1 GB → 1 GB (1.00x) |', '**No specsolve cell moved by 5% or more**'],
            ['linopy'],
            id='the same cell on both sides',
        ),
        pytest.param(
            (_pair()[0], _timing('linopy', sink='highs', wall_seconds=8.0)),
            _pair(),
            ['**No specsolve cell moved by 5% or more**', 'took 2.00x their committed time at the median cell'],
            ['8 s'],
            id='another library moved, which only the sentence on the servers says',
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', wall_seconds=0.5), _pair()[1]),
            _pair(),
            [
                '**1 specsolve cell moved by 5% or more**',
                '| dispatch | highs | m | 1k | 🟢 1 s → 500 ms (0.50x) | 1 GB → 1 GB (1.00x) |',
                '| m | 1k | 🟢 1 s → 500 ms (0.50x) | 1 GB → 1 GB (1.00x) |',
            ],
            [],
            id='specsolve got faster',
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', peak_rss_bytes=1.2e9), _pair()[1]),
            _pair(),
            ['| dispatch | highs | m | 1k | 1 s → 1 s (1.00x) | 🔴 1 GB → 1.2 GB (1.20x) |'],
            [],
            id='specsolve took more memory',
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', wall_seconds=1.04), _pair()[1]),
            _pair(),
            ['**No specsolve cell moved by 5% or more**', '| m | 1k | 1 s → 1.04 s (1.04x) |'],
            [],
            id='a move inside the threshold',
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', wall_seconds=0.5, iqr=1.0), _pair()[1]),
            _pair(),
            ['The tables below hold 1 whose rounds spread too wide to quote', '🟢 1 s → 500 ms (0.50x)~'],
            ['| dispatch | highs | m |'],
            id='a noisy move stays out of the moved table',
        ),
        pytest.param(
            (*_pair(), _timing('specsolve-in-memory', sink='highs', wall_seconds=0.5)),
            (*_pair(), _timing('specsolve-in-memory', sink='highs')),
            ['took 1.00x their committed time at the median cell, and 1.00x to 1.00x in the middle 1 of 1 cells'],
            ['specsolve-in-memory', '0.50x'],
            id='specsolve in memory is neither compared nor counted as another library',
        ),
        pytest.param(
            _pair(case='newcase'),
            _pair(),
            ['**newcase — highs**', '| m | 1k | — → 1 s | — → 1 GB |'],
            [],
            id='a model the base never ran',
        ),
        pytest.param(
            _pair(size='xl'), _pair(), ['| xl | 1k | — → 1 s |', '| m | 1k | 1 s → — |'], [], id='other rungs'
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', wall_seconds=float('nan')), _pair()[1]),
            _pair(),
            ['| m | 1k | 1 s → — |'],
            [],
            id='a wall time that is not a number',
        ),
        pytest.param(
            (_timing('specsolve', sink='highs', wall_seconds=None), _pair()[1]),
            _pair(),
            ['| m | 1k | 1 s → — |'],
            [],
            id='a wall time that is missing',
        ),
        pytest.param(
            (_pair()[0],),
            _pair(),
            ['No other library ran on both sides, so nothing here says how far the two servers differ.'],
            [],
            id='a library dropped from the run',
        ),
        pytest.param(
            _pair(case='nodal'),
            (*_pair(case='nodal'), *_pair()),
            ['⚠️ **Committed but not in this run:** dispatch — highs'],
            [],
            id='a model the run lost',
        ),
        pytest.param(
            (
                _pair(case='gone')[0],
                {'record': 'ceiling', 'case': 'gone', 'size': 's', 'sink': 'highs', 'arm': 'specsolve', 'budget': 30.0},
            ),
            _pair(case='gone'),
            ['**gone — highs**', '| m | 1k | 1 s → 1 s (1.00x) |'],
            [],
            id='a budget stop on a model the ladder no longer has',
        ),
        pytest.param(
            (*_pair(), {**_timing('specsolve', sink='highs'), 'arm': None}),
            _pair(),
            ['| m | 1k | 1 s → 1 s (1.00x) |'],
            [],
            id='a record with no library',
        ),
        pytest.param(
            _pair(counts=None, size='xl'),
            _pair(),
            ['| m | 1k | 1 s → — |', '| xl | — | — → 1 s |'],
            [],
            id='a record with no counts',
        ),
        pytest.param(
            (*_pair(), _timing('linopy', case='other', sink='highs')),
            (*_pair(), _timing('linopy', case='other', sink='highs')),
            ['**dispatch — highs**'],
            ['**other — highs**'],
            id='a model only another library ran has no table',
        ),
        pytest.param(
            (_pair()[1],),
            _pair(),
            ['This run left no specsolve results to compare.'],
            ['<details>'],
            id='a run with no specsolve cell',
        ),
    ],
)
def test_the_comment_renders_whatever_the_two_runs_hold(
    tmp_path: Path,
    pr: tuple[dict[str, Any], ...],
    base: tuple[dict[str, Any], ...],
    shown: list[str],
    absent: list[str],
) -> None:
    text = comment.render(_results(tmp_path / 'pr', *pr), _results(tmp_path / 'base', *base))
    missing = [line for line in shown if line not in text]
    assert not missing, f'the comment lacks {missing}:\n{text}'
    extra = [line for line in absent if line in text]
    assert not extra, f'the comment holds {extra}, which it should not:\n{text}'


@pytest.mark.parametrize(
    ('setup', 'shown', 'named'),
    [
        pytest.param(
            lambda pr, base: (pr / 'latest-gurobi-sector.json').write_text('{not json'),
            '`latest-gurobi-sector.json`: JSONDecodeError',
            True,
            id='a results file that does not parse',
        ),
        pytest.param(
            lambda pr, base: [p.unlink() for p in base.iterdir()],
            'Committed: no committed results to compare against.',
            False,
            id='no committed results',
        ),
        pytest.param(
            lambda pr, base: [p.unlink() for p in pr.iterdir()],
            'This run left no specsolve results to compare.',
            False,
            id='a run that wrote nothing',
        ),
        pytest.param(
            lambda pr, base: [p.unlink() for p in base.iterdir()] and base.rmdir(),
            'Committed: no committed results to compare against.',
            False,
            id='no committed results directory at all',
        ),
    ],
)
def test_a_file_that_is_broken_or_absent_is_named_and_the_comment_still_renders(
    tmp_path: Path, setup: Any, shown: str, named: bool
) -> None:
    pr, base = _results(tmp_path / 'pr', *_pair()), _results(tmp_path / 'base', *_pair())
    setup(pr, base)
    out = tmp_path / 'comment.md'
    assert comment.main([str(pr), str(base), '--out', str(out)]) == 0, 'the comment never fails the job'
    text = out.read_text()
    assert shown in text
    assert text.startswith(comment.MARKER), 'the workflow finds its comment again by the marker'
    assert ('did not read' in text) is named, 'a file is named as unreadable only where one is there and broken'


def test_the_comment_moved_table_stops_at_its_row_limit_and_counts_the_rest(tmp_path: Path) -> None:
    cases = [f'c{i:02d}' for i in range(comment.SHOWN + 3)]
    pr = [_timing('specsolve', case=c, sink='highs', wall_seconds=2.0) for c in cases]
    base = [_timing('specsolve', case=c, sink='highs') for c in cases]
    text = comment.render(_results(tmp_path / 'pr', *pr), _results(tmp_path / 'base', *base))
    summary = text.split('<details>')[0]
    assert summary.count('| 🔴 1 s → 2 s') == comment.SHOWN, f'the moved table holds {comment.SHOWN} rows'
    assert 'The tables below hold 3 more.' in summary


def test_a_comment_too_long_for_github_drops_the_full_tables(tmp_path: Path) -> None:
    many = [t for i in range(1000) for t in _pair(case=f'case{i:04d}')]
    text = comment.render(_results(tmp_path / 'pr', *many), _results(tmp_path / 'base'))
    assert len(text) <= comment.LIMIT, f'{len(text)} characters is over the {comment.LIMIT} GitHub takes'
    assert '<details>' not in text, 'the per-rung tables are the first thing to go'
