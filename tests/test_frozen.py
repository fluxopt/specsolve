"""The frozen cases: one model, its data, one call, and what came back.

Each file under ``tests/frozen/`` holds the cases of one construct. A case
names a spec, its data and a call, and states what the call gives: an
objective, a row count, a table of values, or a refusal and its words. The
runner below is the only code a case needs, so a new case is an entry in a
file. ``tests/README.md`` has the words a case is written in.
"""

from __future__ import annotations

import builtins
import copy
import re
from pathlib import Path
from typing import Any

import mathspec.errors
import polars as pl
import pytest
import yaml

import specsolve as sps
import specsolve.errors
from specsolve._sinks import SOLVERS
from tests.fixtures import override

FROZEN = Path(__file__).parent / 'frozen'
REPO = Path(__file__).parent.parent

#: The words a group and a case are written in, and the calls a case can make.
#: A word outside these is refused when the file is read, so no expectation is
#: skipped unseen.
SECTIONS = ('contract', 'refusals', 'edge_cases')
GROUP_WORDS = frozenset({'spec', 'sources', *SECTIONS})
CALLS = ('check', 'build', 'solve', 'both', 'evaluate')
CASE_WORDS = frozenset({'why', 'patch', 'sources', 'over', 'xfail', 'lp', 'solver', 'options', 'tolerance', *CALLS})
#: What a solve states of itself, by the attribute that holds it.
STATED = {'status': 'status', 'termination': 'termination_condition'}
#: The tables a solve can be read by, each by the method that reads it.
READS = {'primal': 'primal', 'dual': 'dual', 'expression': 'evaluate'}
EXPECT_WORDS = frozenset(
    {'raises', 'says', 'matches', 'unsaid', 'message', 'warns', 'rows', 'columns', 'objective', 'objectives'}
    | {'keys', 'value', 'linopy', *STATED, *READS}
)
ERRORS = (specsolve.errors, mathspec.errors, builtins)


def _cases(section: str) -> list[Any]:
    """Every case filed under *section*, as parameters named ``<file>/<id>``; a file that does not read fails in each."""
    found = []
    for path in sorted(FROZEN.glob('*.yaml')):
        try:
            found += [
                pytest.param(case, id=f'{path.stem}/{id_}', marks=marks)
                for id_, (filed, case, marks) in _of(path).items()
                if filed == section
            ]
        except Exception as unread:  # whatever stops a file reading is reported as that file's failure
            found.append(pytest.param({'unread': f'{path.name}: {unread!r}'}, id=f'{path.stem}/unread'))
    return found


def _of(path: Path) -> dict[str, tuple[str, dict[str, Any], list[Any]]]:
    """The file's cases by id, each with its section, its group's spec and sources merged in, and its xfail mark."""
    found, groups = {}, yaml.safe_load(path.read_text())
    for name, group in groups.items():
        if unknown := set(group) - GROUP_WORDS:
            raise ValueError(f'group {name!r} is written in words the runner does not read: {sorted(unknown)}')
        spec = group['spec']
        spec = groups[spec]['spec'] if isinstance(spec, str) and spec in groups else spec
        for section in SECTIONS:
            for id_, case in (group.get(section) or {}).items():
                if id_ in found:
                    raise ValueError(f'case {id_!r} repeats an id of its file')
                found[id_] = (section, *_case(id_, spec, group.get('sources') or {}, case))
    return found


def _case(id_: str, spec: Any, sources: dict[str, Any], case: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    """The case as the runner reads it, and its xfail mark; a word it does not read, or a call it cannot make, refuses the file."""
    at = f'case {id_!r}'
    calls = [call for call in CALLS if call in case]
    if unknown := (set(case) - CASE_WORDS) | {word for call in calls for word in set(case[call] or {}) - EXPECT_WORDS}:
        raise ValueError(f'{at} is written in words the runner does not read: {sorted(unknown)}')
    if len(calls) != 1:
        raise ValueError(f'{at} makes {len(calls)} calls; a case makes one of {list(CALLS)}')
    (call,) = calls
    expect = dict(case[call] or {})
    if call != 'both' and 'lp' in case:
        raise ValueError(f'{at} asks for `lp`, which only `both` re-solves')
    if call == 'both' and expect.get('raises', 'DataError') != 'DataError':
        raise ValueError(f'{at} names an error both lanes cannot share: the two refuse data with a DataError')
    built = {**case, 'spec': spec, 'sources': {**sources, **(case.get('sources') or {})}}
    built |= {'call': call, 'expect': expect}
    return built, [pytest.mark.xfail(reason=case['xfail'], strict=True)] if 'xfail' in case else []


def _spec(case: dict[str, Any]) -> Any:
    """The case's spec: a mapping, or a file of the repository, with the case's patch applied."""
    spec = case['spec']
    if isinstance(spec, str):
        spec = yaml.safe_load((REPO / spec).read_text())
    return override(copy.deepcopy(spec), **case.get('patch', {}))


def _sources(case: dict[str, Any]) -> dict[str, Any]:
    """The case's data: a mapping of columns is a table, and labels and scalars stay as written."""
    return {
        name: pl.DataFrame(value) if isinstance(value, dict) else value
        for name, value in (case.get('sources') or {}).items()
    }


def _error(name: str) -> type[BaseException]:
    return next(getattr(module, name) for module in ERRORS if hasattr(module, name))


def _by_coordinate(table: pl.DataFrame) -> dict[str, Any]:
    """*table*'s values keyed by its labels, dimensions in name order, as ``'a,0'``; a scalar's key is ``''``."""
    dims = sorted(column for column in table.columns if column != 'value')
    return {','.join(str(label) for label in row[:-1]): row[-1] for row in table.select(*dims, 'value').iter_rows()}


def _near(expected: Any, tolerance: float | None) -> Any:
    """*expected* to the case's relative tolerance: 1e-9 where it states none, and exactly at ``0``."""
    if tolerance == 0:
        return expected
    return pytest.approx(expected, rel=1e-9 if tolerance is None else tolerance, abs=1e-9)


def _reads(table: pl.DataFrame, expected: Any, what: str, tolerance: float | None = None) -> None:
    """*table* holds *expected*: a mapping by coordinate, or the values in coordinate order."""
    got = _by_coordinate(table)
    if isinstance(expected, dict):
        expected = {str(key): value for key, value in expected.items()}
    else:
        expected = expected if isinstance(expected, list) else [expected]
        got = [got[key] for key in sorted(got, key=lambda key: _order(table, key))]
    numbers = all(isinstance(value, int | float) and not isinstance(value, bool) for value in _flat(expected))
    assert got == (_near(expected, tolerance) if numbers else expected), f'{what} reads {got}'


def _flat(expected: Any) -> list[Any]:
    return list(expected.values()) if isinstance(expected, dict) else expected


def _order(table: pl.DataFrame, key: str) -> int:
    """Where *key*'s row falls when *table* is sorted by its dimensions in name order."""
    dims = sorted(column for column in table.columns if column != 'value')
    keys = [','.join(str(label) for label in row) for row in table.sort(dims).select(dims).iter_rows()]
    return keys.index(key) if dims else 0


def _refused(expect: dict[str, Any], call: Any) -> None:
    """*call* raises the error the case names, in the words the case holds it to."""
    with pytest.raises(_error(expect['raises'])) as refused:
        call()
    _worded(expect, str(refused.value))


def _worded(expect: dict[str, Any], message: str) -> None:
    """*message* says each thing the case lists, matches each pattern, leaves unsaid what it must, and is the case's whole message."""
    for words in _listed(expect.get('says')):
        assert words in message, f'the refusal does not say {words!r}: {message}'
    for pattern in _listed(expect.get('matches')):
        assert re.search(pattern, message), f'the refusal does not match {pattern!r}: {message}'
    for words in _listed(expect.get('unsaid')):
        assert words not in message, f'the refusal says {words!r}, which it must not: {message}'
    if 'message' in expect:
        assert message == expect['message'].strip(), 'the refusal is this sentence, to the letter'


def _listed(value: Any) -> list[Any]:
    return [] if value is None else value if isinstance(value, list) else [value]


def _answered(expect: dict[str, Any], metrics: Any, answer: Any, tolerance: float | None = None) -> None:
    """What the model built and the solve left is what the case states; *answer* is a result or a sweep."""
    for word in ('rows', 'columns'):
        if word in expect:
            assert getattr(metrics, word) == expect[word], f'the model has {getattr(metrics, word)} {word}'
    if answer is None:
        return
    for word, attribute in STATED.items():
        if word in expect:
            assert getattr(answer, attribute) == expect[word], f'the solve states its {attribute}'
    if 'objective' in expect:
        assert answer.objective == _near(expect['objective'], tolerance), 'the objective'
    if 'keys' in expect:
        assert answer.keys == expect['keys'], 'the keys of the sweep, in the order it holds them'
    if 'objectives' in expect:
        assert answer.records['objective'].to_list() == _near(expect['objectives'], tolerance), 'an objective a slice'
    for kind in READS.keys() & expect.keys():
        for name, expected in expect[kind].items():
            _reads(getattr(answer, READS[kind])(name), expected, f'the {kind} of {name!r}', tolerance)


def _on_the_linopy_lane(expect: dict[str, Any], linopy_model: Any) -> None:
    """A constraint's dimensions and the rows it built, as the reference lane holds them."""
    for name, stated in (expect.get('linopy') or {}).items():
        constraint = linopy_model.constraints[name]
        if 'dims' in stated:
            assert list(constraint.coords) == stated['dims'], f'{name!r} is over {list(constraint.coords)}'
        if 'rows' in stated:
            built = int((constraint.labels != -1).sum())
            assert built == stated['rows'], f'the linopy lane built {built} rows of {name!r}'
        if 'absent' in stated:
            labels = constraint.labels.values.ravel()
            assert [int(labels[at]) for at in stated['absent']] == [-1] * len(stated['absent']), (
                f'the linopy lane built a row of {name!r} at one of the positions {stated["absent"]}'
            )


def _run(case: dict[str, Any]) -> None:
    spec, sources, expect = _spec(case), _sources(case), case.get('expect') or {}
    call = case['call']
    if call == 'both':
        from tests.differential import both_lanes_refuse, differential

        if 'raises' in expect:
            return _worded(expect, both_lanes_refuse(spec, sources, re.escape(_listed(expect['says'])[0])))
        with differential(spec, sources, lp=case.get('lp', False)) as run:
            _answered(expect, run.relational.metrics(), run.result, case.get('tolerance'))
            return _on_the_linopy_lane(expect, run.model)
    if call == 'check':
        act = lambda: sps.check(spec)  # noqa: E731
    elif call == 'evaluate':
        act = lambda: _reads(  # noqa: E731
            sps.evaluate(spec, sources, expect['expression']),
            expect['value'],
            f'`{expect["expression"]}`',
            case.get('tolerance'),
        )
    else:
        act = lambda: _built(case, spec, sources, expect)  # noqa: E731
    if 'raises' in expect:
        return _refused(expect, act)
    if 'warns' not in expect:
        return act()
    with pytest.warns(_error(expect['warns']['category'])) as warned:
        act()
    return _worded(expect['warns'], ' '.join(str(warning.message) for warning in warned))


def _built(case: dict[str, Any], spec: Any, sources: dict[str, Any], expect: dict[str, Any]) -> None:
    if case['call'] == 'build':
        with sps.build(spec, sources) as model:
            return _answered(expect, model.metrics(), None)
    asked: dict[str, Any] = {'solver_name': case['solver']} if 'solver' in case else {}
    asked |= {'solver_options': case['options']} if 'options' in case else {}
    if 'over' in case:
        return _answered(expect, None, sps.solve_over(spec, sources, case['over'], **asked), case.get('tolerance'))
    with sps.solve(spec, sources, **asked) as result:
        return _answered(expect, result.metrics, result, case.get('tolerance'))


def _gives(case: dict[str, Any]) -> None:
    """Run the case on its solver, skipped where that solver is not installed."""
    assert 'unread' not in case, case.get('unread')
    solver = SOLVERS.get(case.get('solver', 'highs'))
    if solver is not None and not solver.is_available():
        pytest.skip(f'{case["solver"]} is not installed')
    _run(case)


class TestContract:
    @pytest.mark.parametrize('case', _cases('contract'))
    def test_a_case_gives_what_its_file_states(self, case: dict[str, Any]) -> None:
        _gives(case)


class TestRefusals:
    @pytest.mark.parametrize('case', _cases('refusals'))
    def test_a_case_gives_what_its_file_states(self, case: dict[str, Any]) -> None:
        _gives(case)


class TestEdgeCases:
    @pytest.mark.parametrize('case', _cases('edge_cases'))
    def test_a_case_gives_what_its_file_states(self, case: dict[str, Any]) -> None:
        _gives(case)
