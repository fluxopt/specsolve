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

#: The calls a case can make, and the words it can be written in. A word outside
#: these is refused when the file is read, so no expectation is skipped unseen.
CALLS = frozenset({'check', 'build', 'solve', 'both', 'evaluate'})
CASE_WORDS = frozenset(
    {'id', 'why', 'spec', 'patch', 'sources', 'call', 'over', 'expect', 'xfail', 'lp', 'outputs', 'solver', 'options'}
    | {'tolerance', 'start'}
)
#: What a solve states of itself, by the attribute that holds it.
STATED = {'status': 'status', 'termination': 'termination_condition', 'has_primal': 'has_primal'}
#: The tables a solve can be read by, each by the method that reads it.
READS = {name: name for name in ('primal', 'dual', 'reduced_cost', 'dual_ray', 'activity', 'slack')}
READS |= {'variable_basis': 'variable_basis', 'constraint_basis': 'constraint_basis', 'expression': 'evaluate'}
EXPECT_WORDS = frozenset(
    {'raises', 'says', 'matches', 'unsaid', 'message', 'warns', 'rows', 'columns', 'objective', 'objectives'}
    | {'keys', 'record', 'value', 'linopy', *STATED, *READS}
)
ERRORS = (specsolve.errors, mathspec.errors, builtins)


def _cases() -> list[Any]:
    """Every case of every file, as parameters named ``<file>/<id>``; a file that does not read is one failing case."""
    found = []
    for path in sorted(FROZEN.glob('*.yaml')):
        try:
            found += _of(path)
        except Exception as unread:  # whatever stops a file reading is reported as that file's failure
            found.append(pytest.param({'unread': f'{path.name}: {unread!r}'}, id=f'{path.stem}/unread'))
    return found


def _of(path: Path) -> list[Any]:
    found, ids = [], set()
    for case in yaml.safe_load(path.read_text())['cases']:
        at = f'case {case.get("id")!r}'
        if unknown := (set(case) - CASE_WORDS) | (set(case.get('expect') or {}) - EXPECT_WORDS):
            raise ValueError(f'{at} is written in words the runner does not read: {sorted(unknown)}')
        if case['id'] in ids or not (isinstance(case['call'], dict) or case['call'] in CALLS):
            raise ValueError(f'{at} repeats an id of its file, or makes a call that is none of {sorted(CALLS)}')
        if case['call'] != 'both' and 'lp' in case:
            raise ValueError(f'{at} asks for `lp`, which only `call: both` re-solves')
        if case['call'] == 'both' and (case.get('expect') or {}).get('raises', 'DataError') != 'DataError':
            raise ValueError(f'{at} names an error both lanes cannot share: the two refuse data with a DataError')
        ids.add(case['id'])
        marks = [pytest.mark.xfail(reason=case['xfail'], strict=True)] if 'xfail' in case else []
        found.append(pytest.param(case, id=f'{path.stem}/{case["id"]}', marks=marks))
    return found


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


def _start(start: Any) -> Any:
    """A start as the case writes it: a number or a word as written, and a table wherever it holds columns."""
    if not isinstance(start, dict):
        return start
    return {reader: {name: pl.DataFrame(table) for name, table in tables.items()} for reader, tables in start.items()}


def _error(name: str) -> type[BaseException]:
    return next(getattr(module, name) for module in ERRORS if hasattr(module, name))


def _by_coordinate(table: pl.DataFrame) -> dict[str, Any]:
    """*table*'s values keyed by its labels, dimensions in name order, as ``'a,0'``; a scalar's key is ``''``."""
    dims = sorted(column for column in table.columns if column != 'value')
    return {','.join(str(label) for label in row[:-1]): row[-1] for row in table.select(*dims, 'value').iter_rows()}


def _near(expected: Any, tolerance: float | None) -> Any:
    """*expected* to the case's relative tolerance: pytest's own 1e-6 where it states none, and exactly at ``0``.

    A ``.nan`` is met by a NaN, which is how an objective with no solution reads.
    """
    if tolerance == 0:
        return expected
    return pytest.approx(expected, rel=1e-6 if tolerance is None else tolerance, abs=1e-9, nan_ok=True)


def _reads(read: Any, expected: Any, what: str, tolerance: float | None = None) -> None:
    """The table *read* gives holds *expected*, or the read is refused as *expected* says.

    A table is stated whole, as a mapping by coordinate or as its values in
    coordinate order, or in part under ``some``, as a mapping by coordinate.
    """
    if isinstance(expected, dict) and 'raises' in expected:
        _refused(expected, read)
        return
    table = read()
    got = _by_coordinate(table)
    if isinstance(expected, dict):
        part = expected.get('some') if set(expected) == {'some'} else None
        expected = {str(key): value for key, value in (expected if part is None else part).items()}
        got = got if part is None else {key: got.get(key) for key in expected}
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
    """*message* says each thing the case lists, matches each pattern, and leaves unsaid what it must."""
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
    for field, recorded in (expect.get('record') or {}).items():
        assert getattr(answer.record, field) == (recorded if recorded is None else _near(recorded, tolerance)), (
            f'the record holds {field}={getattr(answer.record, field)}'
        )
    for kind in READS.keys() & expect.keys():
        for name, expected in expect[kind].items():
            _reads(lambda: getattr(answer, READS[kind])(name), expected, f'the {kind} of {name!r}', tolerance)  # noqa: B023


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
    if isinstance(call, dict):
        call, expression = 'evaluate', call['evaluate']
    if call == 'both':
        from tests.differential import both_lanes_refuse, differential

        if 'raises' in expect:
            return _worded(expect, both_lanes_refuse(spec, sources, re.escape(_listed(expect['says'])[0])))
        with differential(spec, sources, lp=case.get('lp', False), outputs=frozenset(case.get('outputs', ()))) as run:
            _answered(expect, run.relational.metrics(), run.result, case.get('tolerance'))
            return _on_the_linopy_lane(expect, run.model)
    if call == 'check':
        act = lambda: sps.check(spec)  # noqa: E731
    elif call == 'evaluate':
        act = lambda: _reads(  # noqa: E731
            lambda: sps.evaluate(spec, sources, expression),
            expect.get('value'),
            f'`{expression}`',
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
    asked: dict[str, Any] = {'outputs': frozenset(case.get('outputs', ()))}
    asked |= {'solver_name': case['solver']} if 'solver' in case else {}
    asked |= {'solver_options': case['options']} if 'options' in case else {}
    asked |= {'start': _start(case['start'])} if 'start' in case else {}
    if 'over' in case:
        return _answered(expect, None, sps.solve_over(spec, sources, case['over'], **asked), case.get('tolerance'))
    with sps.solve(spec, sources, **asked) as result:
        return _answered(expect, result.metrics, result, case.get('tolerance'))


class TestTheFrozenCases:
    @pytest.mark.parametrize('case', _cases())
    def test_a_case_gives_what_its_file_states(self, case: dict[str, Any]) -> None:
        assert 'unread' not in case, case.get('unread')
        solver = SOLVERS.get(case.get('solver', 'highs'))
        if solver is not None and not solver.is_available():
            pytest.skip(f'{case["solver"]} is not installed')
        _run(case)
