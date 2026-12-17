"""The engine, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml
from mathspec import program as mp

import specsolve as sps
from specsolve._engine import assembly, queries
from specsolve._names import InternalColumn
from specsolve._sinks.highs import Highs
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import (
    EXPRESSION_READER_SPEC,
    PORT_REFERENCES,
    build_program,
    dispatch_spec_path,
    expanded,
    expression_reader_sources,
    port_sources,
    port_spec,
)
from tests.differential import RTOL, differential
from tests.fixtures import raw_of
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.models import (
    COEFFICIENT_FOLD_SOURCES,
    COEFFICIENT_FOLD_SPEC,
    EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
    QUADRATIC_ROW,
    RESOLUTION_PARITY_ACCEPTED,
    corpus_parity_check_recorded_duals,
)
from tests.oracle import specsolve_linopy

if TYPE_CHECKING:
    from pathlib import Path


# --- entries that hold no row ---

#: `e` with labels and `size` over them, so `y`, `over_nothing` and `sized` hold rows.
GROWN = {'e': ['p', 'q'], 'size': pl.DataFrame({'e': ['p', 'q'], 'value': [0.5, 0.25]})}
#: `y` and three constraints over `(g, e)`, where `e` has no label.
UNLABELLED = EMPTY_ENTRIES_TABLED_SPEC | {
    'variables': EMPTY_ENTRIES_TABLED_SPEC['variables'] | {'y': {'dims': ['g', 'e'], 'bounds': {'lower': 0}}},
    'constraints': {f'unlabelled_{i}': {'dims': ['g', 'e'], 'expression': 'y >= 0'} for i in range(3)},
}


def _written(tmp_path: Path, name: str, spec: dict, sources: dict) -> str:
    sps.write(spec, sources, tmp_path / f'{name}.lp')
    return (tmp_path / f'{name}.lp').read_text()


class TestAnEntryThatHoldsNoRow:
    @pytest.mark.parametrize(('spec', 'sources', 'without'), [
        pytest.param(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SPEC | {
            'constraints': {'live': EMPTY_ENTRIES_SPEC['constraints']['live']}, 'assumptions': {}},
                     id='a-constraint-and-an-assumption-over-nothing'),
        pytest.param(UNLABELLED, EMPTY_ENTRIES_TABLED_SOURCES, EMPTY_ENTRIES_TABLED_SPEC,
                     id='a-variable-and-constraints-sharing-a-dimension-without-a-label'),
    ])  # fmt: skip
    def test_entries_that_hold_no_row_write_the_model_without_them(self, tmp_path, spec, sources, without):
        assert _written(tmp_path, 'with', spec, sources) == _written(tmp_path, 'without', without, sources)

    def test_a_model_with_entries_that_hold_no_row_is_the_model_without_them(self, tmp_path: Path):
        without = {
            **EMPTY_ENTRIES_SPEC,
            'constraints': {'live': EMPTY_ENTRIES_SPEC['constraints']['live']},
            'assumptions': {},
        }
        sps.write(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES, tmp_path / 'with.lp')
        sps.write(without, EMPTY_ENTRIES_SOURCES, tmp_path / 'without.lp')
        assert (tmp_path / 'with.lp').read_text() == (tmp_path / 'without.lp').read_text(), (
            'an entry without a row changed the written model'
        )
        assert sps.solve(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES).objective == pytest.approx(2.0), (
            'each x is capped at 1 by `live` alone'
        )

    def test_a_where_that_holds_everywhere_builds_the_model_without_it(self, tmp_path: Path):
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS}
        gated = {**spec, 'constraints': {'probe': {'dims': ['g', 't'], 'where': 'active', 'expression': 'x <= 0.5'}}}
        plain = {**spec, 'constraints': {'probe': {'dims': ['g', 't'], 'expression': 'x <= 0.5'}}}
        sps.write(gated, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'gated.lp')
        sps.write(plain, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'plain.lp')
        assert (tmp_path / 'gated.lp').read_text() == (tmp_path / 'plain.lp').read_text(), (
            'a where that holds everywhere changed the written model'
        )

    @pytest.mark.parametrize(('first', 'then'), [
        pytest.param(EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SOURCES | GROWN, id='a-dimension-gains-labels'),
        pytest.param(EMPTY_ENTRIES_SOURCES | GROWN, EMPTY_ENTRIES_SOURCES, id='a-dimension-loses-its-labels'),
        pytest.param(EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SOURCES | {'cap': [200.0, 3.0]}, id='a-where-gains-a-row'),
    ])  # fmt: skip
    def test_an_update_across_what_holds_no_row_is_the_model_a_fresh_build_gives(self, tmp_path: Path, first, then):
        with sps.build(EMPTY_ENTRIES_SPEC, first) as model:
            model.update(then)
            model.write(tmp_path / 'updated.lp')
        updated = (tmp_path / 'updated.lp').read_text()
        assert updated == _written(tmp_path, 'fresh', EMPTY_ENTRIES_SPEC, then), 'the update kept a skip it undoes'

    @pytest.mark.parametrize(('where', 'rows'), [
        pytest.param('count(on, over=e) > 0', 0, id='a-count-along-a-dimension-without-a-label'),
        pytest.param('NOT flag', 6, id='a-negation-of-a-parameter-without-a-row-admits-every-row'),
        pytest.param('unset != 1', 6, id='no-row-and-the-missing-value-passes-fuzz-441'),
        pytest.param('level < 1', 5, id='every-row-fails-and-the-missing-value-passes-fuzz-884'),
    ])  # fmt: skip
    def test_a_where_the_data_settles_admits_what_its_missing_values_admit(self, where, rows):
        gated = {'dims': ['g', 't'], 'where': where, 'bounds': {'lower': 0, 'upper': 1}}
        spec = EMPTY_ENTRIES_TABLED_SPEC | {
            'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS | {'unset': {'dims': ['g', 't'], 'missing': 0.0}},
            'variables': EMPTY_ENTRIES_TABLED_SPEC['variables'] | {'gated': gated},
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(gated)'},
        }
        unset = pl.DataFrame(schema={'g': pl.String, 't': pl.Int64, 'value': pl.Float64})
        with sps.build(spec, EMPTY_ENTRIES_EVERYWHERE_SOURCES | {'unset': unset}) as model:
            metrics = model.metrics()
        assert (metrics.columns, metrics.rows) == (6 + rows, rows), f'`{where}` admits {rows} of the 6 of each entry'


#: `delayed` claims a unit only where its `delay` is positive, as PyPSA's links
#: read a port's flow an earlier snapshot only where the port has a delay.
DELAYED = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {}},
    'parameters': {'delay': {'dims': ['g'], 'dtype': 'int'}},
    'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'expressions': {
        'arrival': {
            'dims': ['t', 'g'],
            'cases': {'delayed': {'when': 'delay > 0', 'expression': 'shift(p, along=t, offset=1, edge=0)'}},
            'otherwise': 'p',
        }
    },
    'constraints': {'capped': {'dims': ['t', 'g'], 'expression': 'arrival <= 0.5'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
}


def _delayed_sources(delay: list[int]) -> dict[str, Any]:
    return {'t': [0, 1, 2, 3], 'g': ['a', 'b'], 'delay': pl.DataFrame({'g': ['a', 'b'], 'value': delay})}


class TestWhatABuildSkips:
    """A region that claims no coordinate builds no term, and one the data settles is not read."""

    @pytest.mark.parametrize(('delay', 'terms', 'objective'), [
        pytest.param([0, 0], 1, 4.0, id='a-region-that-claims-no-unit-builds-no-term'),
        pytest.param([1, 0], 2, 4.5, id='a-region-that-claims-a-unit-builds-its-term'),
    ])  # fmt: skip
    def test_a_region_builds_a_term_only_where_it_claims_a_coordinate(self, monkeypatch, delay, terms, objective):
        """A region claiming nothing read the full product of its dimensions to cut it away, as most PyPSA links do."""
        built, expression = [], queries.QueryBuilder.expression

        def spied(self, e, what, **kwargs):
            found = expression(self, e, what, **kwargs)
            if what == "constraint 'capped' lhs":
                built.append(len(found.linear))
            return found

        monkeypatch.setattr(queries.QueryBuilder, 'expression', spied)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), 'a delayed unit frees its last p up to 1'
        assert built == [terms], f'`capped` builds {terms} term(s): one per region that claims a unit'

    @pytest.mark.parametrize(('delay', 'objective'), [
        pytest.param([0, 0], 4.0, id='settled-false'),
        pytest.param([1, 1], 5.0, id='settled-true'),
    ])  # fmt: skip
    def test_a_region_the_data_settles_is_written_out_without_reading_its_condition(
        self, monkeypatch, delay, objective
    ):
        """`delay > 0` holds at no unit or at every unit, so `specialized` leaves no `cases:` and no region is read."""
        read, narrowed, programs, init = [], queries.narrowed, [], assembly.Assembly.__init__

        def spied_narrowed(scope, dims, where):
            read.append(tuple(dims))
            return narrowed(scope, dims, where)

        def spied_init(self, attached, *args):
            programs.append(attached.program)
            init(self, attached, *args)

        monkeypatch.setattr(queries, 'narrowed', spied_narrowed)
        monkeypatch.setattr(assembly.Assembly, '__init__', spied_init)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), 'a delayed unit frees its last p up to 1'
        assert not read, f'a region whose condition the data settles was read over {read}'
        capped = programs[0].constraints['capped']
        left = [e for e in mp.walk(capped.lhs, capped.rhs) if isinstance(e, mp.Cases)]
        assert not left, f'the build reads {left}, where the data settled every region of it'


#: `a` is zero at `i = 1` and `z` everywhere; `za` is zero where it has a row, `d` a zero divisor, `big` an infinity.
ZERO_TERMS_SPEC = {
    'dimensions': {'i': {'dtype': 'int', 'ordered': True}},
    'parameters': {
        'a': {'dims': ['i']},
        'z': {'dims': ['i']},
        'za': {'dims': ['i'], 'missing': 'absent'},
        'd': {'dims': ['i']},
        'big': {'dims': ['i']},
    },
    'variables': {
        'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 10}},
        'v': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 10}},
        'w': {'dims': ['i'], 'where': 'a > 0', 'missing': 0, 'bounds': {'lower': 0, 'upper': 10}},
    },
    'expressions': {
        'av': {'dims': ['i'], 'expression': 'a * v'},
        'k': {'dims': ['i'], 'cases': {'positive': {'when': 'a > 0', 'expression': 'v'}}, 'otherwise': '(v / d) * z'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(v)'},
}
ZERO_TERMS_SOURCES = {
    'i': [0, 1, 2],
    'a': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 0.0, 2.0]}),
    'z': pl.DataFrame({'i': [0, 1, 2], 'value': [0.0, 0.0, 0.0]}),
    'za': pl.DataFrame({'i': [0, 1], 'value': [0.0, 0.0]}),
    'd': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 0.0, 1.0]}),
    'big': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, math.inf, 1.0]}),
}


def _stacked(monkeypatch: pytest.MonkeyPatch, spec: dict, sources: dict, rows: bool) -> list[int]:
    """Per constraint share, the terms stacked: as rows of the placed query, or as tables handed in."""
    stacked, query = [], assembly.Assembly._linear_query

    def spied(self, held, linear):
        placed = query(self, held, linear)
        stacked.append(placed.collect().height if rows else len(linear))
        return placed

    monkeypatch.setattr(assembly.Assembly, '_linear_query', spied)
    sps.build(spec, sources).close()
    return stacked


class TestWhatABuildStacks:
    @pytest.mark.parametrize(('expression', 'terms'), [
        pytest.param('x >= a * v', 5, id='held-by-x-the-zero-at-1-left-out'),
        pytest.param('x >= z * v', 3, id='held-by-x-a-zero-factor-stacks-nothing'),
        pytest.param('a * v >= 1', 2, id='no-bare-variable-the-zero-left-out-too'),
    ])  # fmt: skip
    def test_a_zero_term_is_not_stacked(self, monkeypatch, expression, terms):
        """The matrix share stacks the terms a row is built from; a zero left out is one fewer."""
        spec = ZERO_TERMS_SPEC | {'constraints': {'row': {'dims': ['i'], 'expression': expression}}}
        stacked = _stacked(monkeypatch, spec, ZERO_TERMS_SOURCES, rows=True)
        assert stacked == [terms], f'{expression} stacked {stacked} terms, not {terms}'

    def test_only_an_exact_zero_leaves_a_term(self):
        """A null and a NaN are coefficients the refusals read, so they stay; no spec here reaches a null, so this asks the filter."""
        terms = pl.LazyFrame({InternalColumn.COEFFICIENT: [0.0, None, math.nan, 2.0, -0.0]})
        kept = assembly._without_zeros(terms).collect()[InternalColumn.COEFFICIENT].to_list()
        assert kept[0] is None, 'a null stays for the refusal of a divisor with no value'
        assert math.isnan(kept[1]), 'a NaN stays for the refusal of a coefficient that is not finite'
        assert kept[2:] == [2.0], 'every zero leaves, a negative zero too'

    def test_a_variable_times_a_difference_stacks_one_term_per_cell(self, monkeypatch):
        """Distributed, the row stacked one table per parameter and summed the copies at assembly."""
        spec = {**COEFFICIENT_FOLD_SPEC, 'constraints': {'row': {'dims': ['i'], 'expression': 'x * (a - b) <= 10'}}}
        stacked = _stacked(monkeypatch, spec, COEFFICIENT_FOLD_SOURCES, rows=False)
        assert stacked == [1], f'x * (a - b) stacked {stacked} tables, not one'

    def test_a_build_queries_no_expression_and_a_read_queries_exactly_one(self, monkeypatch):
        """Fifty declared expressions and none read must cost a build nothing; a read queries the one it reads."""
        queried, original = [], queries.QueryBuilder.expression

        def counting(self, expr, context, **kwargs):
            queried.append(context)
            return original(self, expr, context, **kwargs)

        def named() -> list[str]:
            return [c for c in queried if c.startswith('named expression')]

        monkeypatch.setattr(queries.QueryBuilder, 'expression', counting)
        with sps.build(EXPRESSION_READER_SPEC, expression_reader_sources()) as model:
            assert named() == [], 'a build queries no named expression'
            assert len(queried) == 2 * len(EXPRESSION_READER_SPEC['constraints']) + 1, (
                'a model declaring expressions queries what one without them queries: each constraint side, the objective'
            )
            outcome = model.solve()
            assert named() == [], 'a solve queries none either: the readers it hands out are thunks'
            outcome.evaluate('spend')
            assert named() == ["named expression 'spend'"], 'reading one expression queries that one expression'


# --- shortcuts ---


def _folded(row: str, objective: str | None = None, **expressions: Any) -> Any:
    """`COEFFICIENT_FOLD_SPEC` with *row* as its one constraint, for `_one_coefficient` switched off."""
    spec = COEFFICIENT_FOLD_SPEC | {
        'constraints': {'row': {'dims': ['i', 'j'] if 'y' in row else ['i'], 'expression': row}}
    }
    spec['expressions'] = {**COEFFICIENT_FOLD_SPEC['expressions'], **expressions}
    if objective:
        spec['objective'] = {'sense': 'minimize', 'expression': objective}
    return pytest.param(spec, COEFFICIENT_FOLD_SOURCES, queries, '_one_coefficient')


def _zeros(constraints: str | dict, objective: str | None = None) -> Any:
    """`ZERO_TERMS_SPEC` with *constraints*, for `_without_zeros` switched off."""
    rows = {'row': {'dims': ['i'], 'expression': constraints}} if isinstance(constraints, str) else constraints
    spec = ZERO_TERMS_SPEC | {'constraints': rows}
    if objective:
        spec['objective'] = {'sense': 'minimize', 'expression': objective}
    return pytest.param(spec, ZERO_TERMS_SOURCES, assembly, '_without_zeros')


REGION_K = {'k': {'dims': ['i'], 'cases': {'flagged': {'when': 'flag', 'expression': 'a + b'}}, 'otherwise': 0}}
SHORTCUTS = {
    'folded-a-difference-over-one-set-of-dimensions': _folded('x * (a - b) <= 10'),
    'folded-terms-over-different-dimensions': _folded('y * (a + c) <= 10'),
    'folded-a-term-absent-at-a-coordinate': _folded('x * (a + d) <= 10'),
    'folded-terms-from-regions-of-cases': _folded('x * (capped + b) <= 10'),
    'folded-scalars': _folded('x * (s + r) <= 10'),
    'folded-the-sum-on-the-left': _folded('(a - b) * x <= 10'),
    'folded-a-divisor-over-a-missing-row': _folded('x * (a + b / (1 + e)) <= 10'),
    'folded-a-constant-beside-the-variable-reads-each-term': _folded('(x + s) * (a + e) <= 10'),
    'folded-a-constant-beside-the-variable-keeps-each-region': _folded('x + (x + s) * k <= 10', **REGION_K),
    'folded-a-quadratic-times-a-folded-sum': _folded('x >= 1', 'sum(x * x * (a - b))'),
    'zero-a-row-held-by-its-own-variable': _zeros('x >= a * v'),
    'zero-a-factor-zero-at-every-row': _zeros('x >= z * v'),
    'zero-a-factor-zero-at-every-row-it-has-keeps-its-presence': _zeros('x >= za * v'),
    'zero-a-row-of-only-zeros-with-no-variable-of-its-own': _zeros('a * v >= 1'),
    'zero-a-variable-that-reads-zero-where-it-is-absent': _zeros('w + a * v >= 1'),
    'zero-a-named-product-the-row-it-holds-built-first': _zeros(
        {'held': {'dims': ['i'], 'expression': 'x >= av'}, 'unheld': {'dims': ['i'], 'expression': 'av >= 1'}}
    ),
    'zero-an-objective': _zeros('x >= 1', 'sum(x * x * z) + sum(v * a)'),
    'zero-over-a-zero-divisor': _zeros('x >= (v * a) / d'),
    'zero-an-infinite-coefficient-times-zero': _zeros('x >= (v / d) * a'),
    'zero-an-infinite-factor-then-zero': _zeros('x >= (v * big) * a'),
    'zero-then-an-infinite-factor': _zeros('x >= (v * a) * big'),
    'zero-an-infinite-objective-coefficient-times-zero': _zeros('x >= 1', 'sum(v * a * big)'),
    'zero-a-region-zero-times-an-infinity-then-zero': _zeros('x >= k * a'),
}


class TestAShortcutWritesTheModelTheLongWayWrites:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'owner', 'shortcut'),
        [pytest.param(*case.values, id=name) for name, case in SHORTCUTS.items()],
    )
    def test_the_shortcut_switched_off_writes_the_same_model_or_the_same_refusal(
        self, monkeypatch, tmp_path, spec, sources, owner, shortcut
    ):
        def outcome(name: str) -> str:
            try:
                return _written(tmp_path, name, spec, sources)
            except DataError as error:
                return f'{type(error).__name__}: {error}'

        short = outcome('short')
        monkeypatch.setattr(owner, shortcut, lambda terms: terms)
        assert short == outcome('long'), 'the shortcut changed what the build does'


# --- corpus parity ---

#: What the linopy lane accepts and cannot build, keyed by model; a strict xfail on `OracleCannotBuildError`.
LANE_GAPS: dict[str, str] = {
    'osemosys_utopia': '#894 — linopy holds no objective constant',
}


def _canonical_rows(rows: list[list[float]]) -> list[tuple[float, ...]]:
    """Each row as the sorted multiset of its coefficients, the rows sorted, since the lanes number them apart."""
    return sorted(tuple(sorted(r)) for r in rows)


def _linopy_rows(linopy_lane: Any, constraint: str) -> list[list[float]]:
    """A constraint's rows off linopy's dense arrays, duplicate terms collapsed first, as the relational lane does."""
    c = linopy_lane.constraints[constraint]
    labels = np.asarray(c.labels).reshape(-1)
    variables = np.asarray(c.vars).reshape(len(labels), -1)
    coefficients = np.asarray(c.coeffs).reshape(len(labels), -1)
    rows = []
    for i in np.flatnonzero(labels >= 0):
        collapsed: dict[int, float] = {}
        for column, coefficient in zip(variables[i], coefficients[i], strict=True):
            if column >= 0:
                collapsed[int(column)] = collapsed.get(int(column), 0.0) + float(coefficient)
        rows.append([v for v in collapsed.values() if round(v, 12) != 0])
    return rows


class TestEveryReferencedModelOnBothLanes:
    @pytest.mark.parametrize(
        'name',
        [
            pytest.param(
                n,
                marks=[pytest.mark.xfail(reason=LANE_GAPS[n], raises=OracleCannotBuildError, strict=True)]
                if n in LANE_GAPS
                else [],
                id=n,
            )
            for n in sorted(PORT_REFERENCES)
        ],
    )
    def test_both_lanes_write_one_matrix_and_reach_one_objective(self, name: str) -> None:
        """Structure exactly and coefficients to a tolerance, and the linopy lane against a recorded dual (#992, #938)."""
        with differential(port_spec(name), port_sources(name), lp=True) as run:
            tables = run.relational._built.tables
            for constraint, indexed in run.relational._built.constraints.items():
                if not indexed.height:
                    continue
                chunk = tables.matrix_chunk(indexed.start, indexed.start + indexed.height)
                got = _canonical_rows(
                    chunk.group_by(InternalColumn.ROW)
                    .agg(pl.col(InternalColumn.COEFFICIENT))
                    .get_column(InternalColumn.COEFFICIENT)
                    .to_list()
                )
                want = _canonical_rows(_linopy_rows(run.model, constraint))
                assert [len(r) for r in got] == [len(r) for r in want], f'{name}.{constraint}: terms per row differ'
                assert [c for r in got for c in r] == pytest.approx(
                    [c for r in want for c in r], rel=1e-9, abs=1e-12
                ), f'{name}.{constraint}: the lanes wrote different coefficients'
            corpus_parity_check_recorded_duals(name, PORT_REFERENCES[name], run)


# --- order ---

#: polars 1.x runs ``auto`` in memory, so only polars 2 streams a build above the limit.
AUTO_STREAMS = int(pl.__version__.split('.')[0]) >= 2


#: A model whose build moves when its rows do, and why.
MOVES = {'osemosys_utopia': 'a cost or a constant summed over rows in no fixed order differs in its last bit (#1898)'}


def _built(spec: Any, given: dict[str, Any]) -> tuple[bytes, ...]:
    """The built model to the last bit, the objective through the dense cost vector, since ``obj`` has no order."""
    with sps.build(expanded(spec), given) as model:
        tables = model._built.tables
        numbers = (
            tables.matrix[InternalColumn.COEFFICIENT],
            tables.cols[InternalColumn.LB],
            tables.cols[InternalColumn.UB],
            tables.quad[InternalColumn.COEFFICIENT],
            tables.rows[InternalColumn.ROW],
            tables.rows[InternalColumn.CONSTANT],
        )
        return (
            tables.structure,
            f'{tables.objective_constant}'.encode(),
            tables.dense_columns(float('inf')).cost.tobytes(),
            *(column.to_numpy().tobytes() for column in numbers),
        )


class TestRowOrderCarriesNoMeaning:
    @pytest.mark.parametrize(
        ('above_the_limit', 'seed'),
        [
            pytest.param(False, None, id='below-the-limit'),
            pytest.param(True, None, id='above-the-limit'),
            pytest.param(False, 0, id='shuffled-0'),
            pytest.param(False, 1, id='shuffled-1'),
        ],
    )
    def test_the_same_sources_build_the_same_model(self, port, above_the_limit, seed, monkeypatch, request) -> None:
        """Every port holds below `IN_MEMORY_REACH`, where the build runs in memory, and with its rows shuffled."""
        if reason := MOVES.get(port['name']):
            if seed is not None:
                request.applymarker(pytest.mark.xfail(reason=reason))
            elif above_the_limit and AUTO_STREAMS:
                request.applymarker(pytest.mark.xfail(reason=reason, strict=True))
        given = port_sources(port['name'])
        if above_the_limit:
            monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', 0)
        dimensions = sps.check(expanded(port['spec'])).dimensions
        again = {
            key: table.sample(fraction=1.0, shuffle=True, seed=seed)
            if seed is not None and isinstance(table, pl.DataFrame) and key not in dimensions
            else table
            for key, table in given.items()
        }
        assert _built(port['spec'], again) == _built(port['spec'], given), 'the rows of a table built another model'

    def test_a_parameter_filled_with_its_declared_value_builds_the_same_model(self) -> None:
        """The rows that fill a missing value come back from two joins in no fixed order, and the build still holds."""
        rng = np.random.default_rng(0)
        items, periods = 200, 50
        spec = {
            'dimensions': {'i': {'dtype': 'int'}, 't': {'dtype': 'int'}},
            'parameters': {'cost': {'dims': ['i', 't'], 'missing': 1}},
            'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}}},
            'constraints': {'budget': {'dims': [], 'expression': 'sum(x) <= 10'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(cost * x)'},
        }
        rows = rng.random(items * periods) < 0.5
        cost = pl.DataFrame(
            {
                'i': np.repeat(np.arange(items), periods)[rows],
                't': np.tile(np.arange(periods), items)[rows],
                'value': rng.uniform(0.0, 1e3, rows.sum()) * 10.0 ** rng.integers(-6, 6, rows.sum()),
            }
        )
        given = {'i': list(range(items)), 't': list(range(periods)), 'cost': cost}
        builds = {_built(spec, given) for _ in range(5)}
        assert len(builds) == 1, 'five builds from the same sources gave more than one model'


# --- what the plan refuses ---


class TestWhatCannotBeBuilt:
    def test_a_power_over_a_variable_is_refused_at_the_plan_boundary(self):
        """`check` refuses it before a program exists, so the program is built by hand."""
        spec = raw_of("""
        dimensions: {g: {dtype: str}}
        parameters: {growth: {dims: []}}
        variables: {p: {dims: [g], bounds: {lower: 0, upper: 10}}}
        constraints: {meet: {dims: [], expression: sum(p) >= 1}}
        objective: {sense: minimize, expression: sum(p * growth)}
        """)
        model = sps.build(spec, {'g': ['a'], 'growth': 1.1})
        expression = mp.Power(mp.VariableReference('p', dims=('g',)), mp.Constant(2.0, dims=()), dims=('g',))
        objective = dataclasses.replace(model._program.objective, expression=expression)
        with pytest.raises((LanguageError, AssertionError), match='power over variables'):
            build_program(dataclasses.replace(model._program, objective=objective), dict(model._sources))

    def test_neither_highs_nor_the_linopy_lane_builds_a_quadratic_constraint(self, tmp_path):
        """`Highs` reached past the capability check would load the linear rows as another model."""
        with (
            sps.build(*QUADRATIC_ROW.inputs) as model,
            pytest.raises(SpecsolveError, match='no quadratic-constraint concept'),
        ):
            Highs(model._built.tables)
        path = tmp_path / 'spec.yaml'
        path.write_text(pyyaml.safe_dump(QUADRATIC_ROW.spec))
        with pytest.raises(OracleCannotBuildError, match='linopy lane cannot build'):
            specsolve_linopy.build(path, QUADRATIC_ROW.sources)


# --- resolution parity ---


class TestBothLanesResolveAConditionAlike:
    @pytest.mark.parametrize(
        'patch',
        [pytest.param({'variables.p.where': w}, id=w) for w in RESOLUTION_PARITY_ACCEPTED if w != 'False']
        + [
            pytest.param(
                {'conditions.generates': {'condition': 'p_max > 150'}, 'variables.p.where': 'NOT generates'},
                id='a-named-condition',
            )
        ],
    )
    def test_both_lanes_build_the_same_model(self, tmp_path, dispatch_spec_inputs, patch):
        """Both lanes agree on *which* model they built, feasible or not, a named condition as its condition."""
        path = dispatch_spec_path(tmp_path, **patch)
        m = specsolve_linopy.build(path, dispatch_spec_inputs)
        linopy = (int((m.variables['p'].labels != -1).sum()), m.solve(solver_name='highs')[1])
        with sps.build(path, dispatch_spec_inputs) as model:
            rows = model._built.variables['p'].table.select(pl.len()).collect().item()
            assert (rows, model.solve().termination_condition) == linopy, 'the variables `p` holds, and the status'
