"""The engine, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec import program as mp

import specsolve as sps
from specsolve import _api as api
from specsolve._engine import assembly, queries, readback
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sinks import SOLVERS, solver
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
    recomputed_row_values,
)
from tests.differential import RTOL, differential
from tests.fixtures import raw_of
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.models import (
    ACTIVITY_ONLY,
    ACTIVITY_RTOL,
    COEFFICIENT_FOLD_SOURCES,
    COEFFICIENT_FOLD_SPEC,
    COMMITMENT_YAML,
    QUADRATIC_COST,
    RESOLUTION_PARITY_ACCEPTED,
    ROW_READER_COMMITMENT,
    ROW_READER_COMMITMENT_DATA,
    SOS_CAP,
    SOS_DATA,
    SOS_SITES,
    SOS_SIZES,
    SOS_VALUE,
    by_site_and_size,
    cases_tables,
    corpus_parity_check_recorded_duals,
    evaluate_on_the_spec,
    quadratic_objective_spec,
    slack_spec,
    sos_spec,
)
from tests.oracle import specsolve_linopy

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


# --- activity ---


def _agrees_with_csr(run) -> None:
    """Each constraint's activity against its slice of ``xᵀQx + Ax`` recomputed from the model's own CSR."""
    recomputed = recomputed_row_values(run.relational._built, run.result)
    for name, indexed in run.relational._built.constraints.items():
        got = run.result.activity(name)['value'].to_numpy()
        assert got == pytest.approx(recomputed[indexed.start : indexed.start + indexed.height], rel=ACTIVITY_RTOL), (
            f'the solver judged feasibility against different {name!r} row values than its CSR rows hold'
        )


class TestWhatAnActivityIs:
    def test_activity_matches_the_csr_recomputation_and_a_milp_has_it_where_dual_refuses(
        self, dispatch_yaml, dispatch_inputs, commitment_inputs
    ):
        """Activity is gated on `has_primal` alone, which an integer incumbent has."""
        with differential(dispatch_yaml, dispatch_inputs, outputs=ACTIVITY_ONLY) as run:
            got = run.result.activity('power_balance')
            assert got.columns == ['snapshot', 'value'], 'an activity is keyed by the row it is the value of'
            assert got.height == len(dispatch_inputs['snapshot']), 'one row value per snapshot'
            _agrees_with_csr(run)
        with differential(COMMITMENT_YAML, commitment_inputs, outputs=ACTIVITY_ONLY) as run:
            assert run.result.has_primal
            _agrees_with_csr(run)
            balance = run.result.activity('balance').sort('snapshot')['value'].to_numpy()
            assert balance == pytest.approx(commitment_inputs['load'].sort_index().to_numpy(), rel=ACTIVITY_RTOL), (
                'the == balance row is met exactly at any feasible incumbent, so its activity is the load'
            )
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                run.result.dual('balance')


# --- cases ---

#: `delayed` claims a unit only where its `delay` is positive, as PyPSA's links read a delayed port.
DELAYED = raw_of("""
dimensions: {t: {dtype: int, ordered: true}, g: {}}
parameters: {delay: {dims: [g], dtype: int}}
variables: {p: {dims: [t, g], bounds: {lower: 0, upper: 1}}}
expressions:
  arrival: {dims: [t, g], cases: {delayed: {when: delay > 0, expression: 'shift(p, along=t, offset=1, edge=0)'}}, otherwise: p}
constraints: {capped: {dims: [t, g], expression: arrival <= 0.5}}
objective: {sense: maximize, expression: sum(p)}
""")


class TestWhatABuildSkips:
    """A region that claims no coordinate builds no term, and one the data settles is neither read nor kept."""

    @pytest.mark.parametrize(('delay', 'terms', 'objective', 'settled'), [
        pytest.param([0, 0], 1, 4.0, True, id='no-unit-is-delayed-so-every-p-is-capped'),
        pytest.param([1, 0], 2, 4.5, False, id='a-reads-p-one-step-late-so-its-last-p-is-free'),
        pytest.param([1, 1], 1, 5.0, True, id='every-unit-is-delayed-so-each-last-p-is-free'),
    ])  # fmt: skip
    def test_a_region_builds_a_term_only_where_it_claims_a_coordinate(self, spy, delay, terms, objective, settled):
        """A region claiming nothing read the full product of its dimensions to cut it away, as most PyPSA links do."""
        built = spy(
            queries.QueryBuilder,
            'expression',
            lambda out, self, e, what, **k: len(out.linear) if what == "constraint 'capped' lhs" else None,
            returned=True,
        )
        read = spy(queries, 'narrowed')
        programs = spy(assembly.Assembly, '__init__', lambda self, attached, *args: attached.program)
        sources = cases_tables({'t': [0, 1, 2, 3], 'g': ['a', 'b'], 'delay': {'g': ['a', 'b'], 'value': delay}})
        with differential(DELAYED, sources) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), 'each unit capped at 0.5 where it arrives'
        assert built == [terms], f'`capped` builds {terms} term(s): one per region that claims a unit'
        if settled:
            capped = programs[0].constraints['capped']
            left = [e for e in mp.walk(capped.lhs, capped.rhs) if isinstance(e, mp.Cases)]
            assert not read, f'a region whose condition the data settles was read over {read}'
            assert not left, f'the build reads {left}, where the data settled every region of it'


# --- shortcuts ---


def _folded(row: str, *, dims=('i',), expressions=None, objective=None, id: str) -> Any:
    """A case of `x * (a - b)`, written with the parameters added up first and with the product distributed."""
    spec = {
        **COEFFICIENT_FOLD_SPEC,
        'expressions': {**COEFFICIENT_FOLD_SPEC['expressions'], **(expressions or {})},
        'constraints': {'row': {'dims': list(dims), 'expression': row}},
    }
    if objective:
        spec['objective'] = {'sense': 'minimize', 'expression': objective}
    return pytest.param(spec, COEFFICIENT_FOLD_SOURCES, queries, '_one_coefficient', id=f'fold-{id}')


ZEROS_SPEC = raw_of("""
dimensions: {i: {dtype: int, ordered: true}}
parameters: {a: {dims: [i]}, z: {dims: [i]}, za: {dims: [i], missing: absent}, d: {dims: [i]}, big: {dims: [i]}}
variables:
  x: {dims: [i], bounds: {lower: 0, upper: 10}}
  v: {dims: [i], bounds: {lower: 0, upper: 10}}
  w: {dims: [i], where: a > 0, missing: 0, bounds: {lower: 0, upper: 10}}
expressions:
  av: {dims: [i], expression: a * v}
  k: {dims: [i], cases: {positive: {when: a > 0, expression: v}}, otherwise: (v / d) * z}
objective: {sense: minimize, expression: sum(x) + sum(v)}
""")
ZEROS_SOURCES = {
    'i': [0, 1, 2],
    'a': [1.0, 0.0, 2.0],
    'z': [0.0] * 3,
    'd': [1.0, 0.0, 1.0],
    'big': [1.0, math.inf, 1.0],
}
ZEROS_SOURCES['za'] = pl.DataFrame({'i': [0, 1], 'value': [0.0, 0.0]})


def _zeroed(*rows: str, objective=None, id: str) -> Any:
    """A case of a term whose coefficient is exactly zero, written with it left out early and with it kept."""
    spec = {**ZEROS_SPEC, 'constraints': {f'row{n}': {'dims': ['i'], 'expression': r} for n, r in enumerate(rows)}}
    if objective:
        spec['objective'] = {'sense': 'minimize', 'expression': objective}
    return pytest.param(spec, ZEROS_SOURCES, assembly, '_without_zeros', id=f'zero-{id}')


class TestAShortcutWritesTheModelTheLongWayWrites:
    """A variable times a sum of parameters is added up first, and an exact zero term is left out before its row."""

    @pytest.mark.parametrize(
        ('spec', 'sources', 'owner', 'shortcut'),
        [
            _folded('x * (a - b) <= 10', id='a-difference-over-one-set-of-dimensions'),
            _folded('y * (a + c) <= 10', dims=('i', 'j'), id='terms-over-different-dimensions'),
            _folded('x * (a + d) <= 10', id='a-term-absent-at-a-coordinate'),
            _folded('x * (capped + b) <= 10', id='terms-from-regions-of-cases'),
            _folded('x * (s + r) <= 10', id='scalars'),
            _folded('(a - b) * x <= 10', id='the-sum-on-the-left'),
            _folded('x * (a + b / (1 + e)) <= 10', id='a-divisor-over-a-missing-row'),
            _folded('(x + s) * (a + e) <= 10', id='a-constant-beside-the-variable-reads-each-term'),
            _folded(
                'x + (x + s) * k <= 10',
                expressions={
                    'k': {'dims': ['i'], 'cases': {'flagged': {'when': 'flag', 'expression': 'a + b'}}, 'otherwise': 0}
                },
                id='a-constant-beside-the-variable-keeps-each-region',
            ),
            _folded('x >= 1', objective='sum(x * x * (a - b))', id='a-quadratic-times-a-folded-sum'),
            _zeroed('x >= a * v', id='a-row-held-by-its-own-variable'),
            _zeroed('x >= z * v', id='a-factor-zero-at-every-row'),
            _zeroed('x >= za * v', id='a-factor-zero-at-every-row-it-has-keeps-its-presence'),
            _zeroed('a * v >= 1', id='a-row-of-only-zeros-with-no-variable-of-its-own'),
            _zeroed('w + a * v >= 1', id='a-variable-that-reads-zero-where-it-is-absent'),
            _zeroed('x >= av', 'av >= 1', id='a-named-product-the-row-it-holds-built-first'),
            _zeroed('x >= 1', objective='sum(x * x * z) + sum(v * a)', id='an-objective'),
            _zeroed('x >= (v * a) / d', id='zero-over-a-zero-divisor'),
            _zeroed('x >= (v / d) * a', id='an-infinite-coefficient-times-zero'),
            _zeroed('x >= (v * big) * a', id='an-infinite-factor-then-zero'),
            _zeroed('x >= (v * a) * big', id='zero-then-an-infinite-factor'),
            _zeroed('x >= 1', objective='sum(v * a * big)', id='an-infinite-objective-coefficient-times-zero'),
            _zeroed('x >= k * a', id='a-region-zero-times-an-infinity-then-zero'),
        ],
    )
    def test_the_shortcut_switched_off_writes_the_same_model_or_the_same_refusal(
        self, monkeypatch, tmp_path: Path, spec, sources, owner, shortcut
    ) -> None:
        """A zero left out early can cost a row its only term, or hide a coefficient zero times an infinity makes undefined."""

        def outcome(path: Path) -> str:
            try:
                sps.write(spec, sources, path)
            except DataError as error:
                return f'{type(error).__name__}: {error}'
            return path.read_text()

        short = outcome(tmp_path / 'short.lp')
        monkeypatch.setattr(owner, shortcut, lambda terms: terms)
        assert short == outcome(tmp_path / 'long.lp'), 'the shortcut changed what the build does'

    @pytest.mark.parametrize(('spec', 'sources', 'row', 'stacked'), [

        pytest.param(COEFFICIENT_FOLD_SPEC, COEFFICIENT_FOLD_SOURCES, 'x * (a - b) <= 10', (1, 2), id='a-variable-times-a-difference-stacks-one-term-per-cell'),
        pytest.param(ZEROS_SPEC, ZEROS_SOURCES, 'x >= a * v', (2, 5), id='held-by-x-the-zero-at-1-left-out'),
        pytest.param(ZEROS_SPEC, ZEROS_SOURCES, 'x >= z * v', (2, 3), id='held-by-x-a-zero-factor-stacks-nothing'),
        pytest.param(ZEROS_SPEC, ZEROS_SOURCES, 'a * v >= 1', (1, 2), id='no-bare-variable-the-zero-left-out-too'),
    ])  # fmt: skip
    def test_a_skipped_term_is_not_stacked(self, spy, spec, sources, row, stacked) -> None:
        """The matrix share stacks the tables a row is built from, and their rows; a skipped term is neither."""
        counted = spy(
            assembly.Assembly, '_linear_query', lambda out, *a: (len(a[-1]), out.collect().height), returned=True
        )
        sps.build(spec | {'constraints': {'row': {'dims': ['i'], 'expression': row}}}, sources).close()
        assert counted == [stacked], 'tables and rows stacked for the one row'

    def test_only_an_exact_zero_leaves_a_term(self) -> None:
        """A null and a NaN are coefficients the refusals read, so they stay; no spec here reaches a null."""
        terms = pl.LazyFrame({COEFF: [0.0, None, math.nan, 2.0, -0.0]})
        kept = assembly._without_zeros(terms).collect()[COEFF].to_list()
        assert kept[0] is None, 'a null stays for the refusal of a divisor with no value'
        assert math.isnan(kept[1]), 'a NaN stays for the refusal of a coefficient that is not finite'
        assert kept[2:] == [2.0], 'every zero leaves, a negative zero too'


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
                got = _canonical_rows(chunk.group_by(ROW).agg(pl.col(COEFF)).get_column(COEFF).to_list())
                want = _canonical_rows(_linopy_rows(run.model, constraint))
                assert [len(r) for r in got] == [len(r) for r in want], f'{name}.{constraint}: terms per row differ'
                assert [c for r in got for c in r] == pytest.approx(
                    [c for r in want for c in r], rel=1e-9, abs=1e-12
                ), f'{name}.{constraint}: the lanes wrote different coefficients'
            corpus_parity_check_recorded_duals(name, PORT_REFERENCES[name], run)


# --- diagnostics ---


class TestARowWithNoTerm:
    """A declared row the data leaves with no variable is built, and every solver hands back plain vectors."""

    @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
    def test_a_row_with_no_terms_reaches_every_solver(self, solver_name):
        """A solution is positional, so a sink's answer is a `value` series spanning the model, with no index."""
        spec = raw_of("""
        dimensions: {t: {dtype: int, ordered: true}, g: {dtype: str}}
        parameters: {load: {dims: [t]}}
        variables: {p: {dims: [t, g], where: t > 0, bounds: {lower: 0, upper: 100}}}
        constraints: {balance: {dims: [t], expression: 'sum(p, over=g) == load'}}
        objective: {sense: minimize, expression: 'sum(sum(p, over=g), over=t)'}
        """)
        data = {'t': [0, 1, 2], 'g': ['a', 'b'], 'load': [0.0, 4.0, 6.0]}
        with sps.build(spec, data) as model:
            tables = model._built.tables
            occupied = sorted(set(tables.matrix_chunk(0, tables.row_count)[ROW].to_list()))
            assert (tables.row_count, occupied) == (3, [1, 2]), 'row 0 is built as 0 == 0 and holds no coefficient'
            assert model.diagnostics().omissions.is_empty(), 'a row with no term is not an omission'
            assert model.solve(solver_name=solver_name).is_ok
            assert model._solver is not None, 'a solve leaves the solver holding the model'
            with solver(solver_name)(tables) as sink:
                answer = sink.run(tables)
            assert answer.status.termination_condition == 'optimal'
            assert answer.objective == pytest.approx(4.0 + 6.0, rel=RTOL), 'the two rows with a term still bind'
            for values, count in ((answer.primal, tables.column_count), (answer.dual, tables.row_count)):
                assert isinstance(values, pl.Series), 'a table here is an index column nothing reads'
                assert values.name == 'value'
                assert len(values) == count, 'the read-back slices it positionally, so it spans the model'


# --- expression reader ---


class TestANamedExpressionIsQueriedOnlyWhenRead:
    def test_a_build_queries_none_a_read_queries_one_and_an_archive_compiles_none(
        self, spy, monkeypatch, expression_reader_archived
    ):
        """Fifty declared and none read must cost none: the readers a solve hands out are thunks, and an archive holds the table."""
        queried = spy(queries.QueryBuilder, 'expression', lambda self, expr, context, **k: context)
        evaluate_on_the_spec('served')
        assert queried == ["named expression 'served'"], 'four are declared and one asked for, so that one is queried'
        queried.clear()
        with sps.build(EXPRESSION_READER_SPEC, expression_reader_sources()) as model:
            assert not [c for c in queried if c.startswith('named expression')], 'a build queries no named expression'
            assert len(queried) == 2 * len(EXPRESSION_READER_SPEC['constraints']) + 1, (
                'each constraint side and the objective, as a model without expressions queries'
            )
            outcome = model.solve()
            assert not [c for c in queried if c.startswith('named expression')], 'a solve queries none either'
            outcome.evaluate('spend')
            named = [c for c in queried if c.startswith('named expression')]
            assert named == ["named expression 'spend'"], 'reading one expression queries that one expression'
        monkeypatch.setattr(api, 'expression_node', lambda *a, **k: pytest.fail('a declared name must not lower'))
        table = sps.read_archive(expression_reader_archived).evaluate('total_gen')
        assert table.columns == ['snapshot', 'value'], 'a declared name off an archive reads its written table'


# --- order ---

#: Ports whose model moves when the rows of a table are shuffled, and why.
MOVES = {
    'osemosys_utopia': ('a cost or a constant summed over rows in no fixed order differs in its last bit (#1898)'),
}

#: polars 1.x runs ``auto`` in memory, so only polars 2 streams a build above the limit.
AUTO_STREAMS = int(pl.__version__.split('.')[0]) >= 2


def _built(spec: Any, given: Mapping[str, Any]) -> tuple[bytes, ...]:
    """The built model to the last bit, the objective through the dense cost vector, since ``obj`` has no order."""
    with sps.build(expanded(spec), given) as model:
        tables = model._built.tables
        numbers = (
            tables.matrix[COEFF],
            tables.cols['lb'],
            tables.cols['ub'],
            tables.quad[COEFF],
            tables.rows[ROW],
            tables.rows['constant'],
        )
        return (
            tables.structure,
            f'{tables.objective_constant}'.encode(),
            tables._dense_cost().tobytes(),
            *(column.to_numpy().tobytes() for column in numbers),
        )


class TestRowOrderCarriesNoMeaning:
    @pytest.mark.parametrize(('above_the_limit', 'seed'), [
        pytest.param(False, None, id='below-the-limit'),
        pytest.param(True, None, id='above-the-limit'),
        pytest.param(False, 0, id='shuffled-0'),
        pytest.param(False, 1, id='shuffled-1'),
    ])  # fmt: skip
    def test_the_same_sources_build_the_same_model(self, port, above_the_limit, seed, monkeypatch, request) -> None:
        """Below `IN_MEMORY_REACH` the build runs in memory; above it, or shuffled, a ``MOVES`` port moves."""
        reason = MOVES.get(port['name'])
        if above_the_limit:
            monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', 0)
            if reason and AUTO_STREAMS:
                request.applymarker(pytest.mark.xfail(reason=reason, strict=True))
        elif seed is not None and reason:
            request.applymarker(pytest.mark.xfail(reason=reason))
        given = port_sources(port['name'])
        dimensions = sps.check(expanded(port['spec'])).dimensions
        again = {
            name: table.sample(fraction=1.0, shuffle=True, seed=seed)
            if seed is not None and isinstance(table, pl.DataFrame) and name not in dimensions
            else table
            for name, table in given.items()
        }
        assert _built(port['spec'], again) == _built(port['spec'], given), 'the rows of a table built another model'

    def test_a_parameter_filled_with_its_declared_value_builds_the_same_model(self) -> None:
        """The rows that fill a missing value come back from two joins in no fixed order, and the build still holds."""
        rng = np.random.default_rng(0)
        items, periods = 200, 50
        spec = raw_of("""
        dimensions: {i: {dtype: int}, t: {dtype: int}}
        parameters: {cost: {dims: [i, t], missing: 1}}
        variables: {x: {dims: [i], bounds: {lower: 0, upper: 1}}}
        constraints: {budget: {dims: [], expression: sum(x) <= 10}}
        objective: {sense: minimize, expression: sum(cost * x)}
        """)
        rows = rng.random(items * periods) < 0.5
        value = rng.uniform(0.0, 1e3, rows.sum()) * 10.0 ** rng.integers(-6, 6, rows.sum())
        cost = pl.DataFrame(
            {
                'i': np.repeat(np.arange(items), periods)[rows],
                't': np.tile(np.arange(periods), items)[rows],
                'value': value,
            }
        )
        given = {'i': list(range(items)), 't': list(range(periods)), 'cost': cost}
        assert len({_built(spec, given) for _ in range(5)}) == 1, 'five builds from the same sources gave two models'


# --- power ---


class TestAPowerOverParameters:
    def test_a_power_over_a_variable_is_refused_at_the_plan_boundary(self):
        """`check` refuses it before a program exists, so the program is built by hand."""
        spec = raw_of("""
        dimensions: {g: {dtype: str}}
        parameters: {growth: {dims: []}, period: {dims: [g]}}
        variables: {p: {dims: [g], bounds: {lower: 0, upper: 10}}}
        constraints: {meet: {dims: [], expression: sum(p) >= 1}}
        objective: {sense: minimize, expression: sum(p * growth)}
        """)
        sources = {
            'g': ['a'],
            'growth': pl.DataFrame({'value': [1.1]}),
            'period': pl.DataFrame({'g': ['a'], 'value': [2.0]}),
        }
        model = sps.build(spec, sources)
        expression = mp.Power(mp.VariableReference('p', dims=('g',)), mp.Constant(2.0, dims=()), dims=('g',))
        objective = dataclasses.replace(model._program.objective, expression=expression)
        with pytest.raises((LanguageError, AssertionError), match='power over variables'):
            build_program(dataclasses.replace(model._program, objective=objective), dict(model._sources))


# --- quadratic objective ---

#: `q` only where `weight > 2`, at one generator of two.
MASKED_Q = {
    'variables': {
        **QUADRATIC_COST.spec['variables'],
        'q': {**QUADRATIC_COST.spec['variables']['q'], 'where': 'weight > 2'},
    }
}


def _tables(expression: str, sources=QUADRATIC_COST.sources, **patch) -> Any:
    """The tables a sink is handed, the quadratic stream left unsorted so the order contract is what a test sees."""
    with sps.build(quadratic_objective_spec(expression, **patch), dict(sources)) as model:
        return model._built.tables


class TestAQuadraticObjective:
    def test_a_pair_is_one_sorted_nonzero_coefficient_absent_where_either_factor_is(self):
        """``x·y`` and ``y·x`` are one, a repeat is summed, the stream leaves sorted, and absence follows the rules every term follows."""
        written, reversed_ = _tables('sum(p * q, over=g)').quad, _tables('sum(q * p, over=g)').quad
        assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
        assert (written[COL_L] <= written[COL_R]).all(), 'a pair is ordered by column index'
        once, twice = _tables('sum(p * p, over=g)').quad, _tables('sum(p * p + p * p, over=g)').quad
        assert twice.height == once.height, 'a repeated pair collapses to one row, since a sink keeps the last write'
        assert twice[COEFF].to_list() == pytest.approx([2 * c for c in once[COEFF].to_list()]), 'p·p + p·p is 2p²'
        backwards = _tables('sum(q * q, over=g) + sum(p * p, over=g)').quad
        assert backwards[COL_L].to_list() == [0, 1, 2, 3], (
            'the stream leaves in (col_l, col_r) order, or `structure` moves'
        )
        zeroed = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
        assert _tables('sum(p * p * weight, over=g)', zeroed).quad.height == 1, 'a zero costs a Hessian coefficient'
        masked = quadratic_objective_spec('sum(p * p + p * q + q * q, over=g)', **MASKED_Q)
        with differential(masked, QUADRATIC_COST.sources, lp=True):
            pass
        cross = _tables('sum(p * p + p * q + q * q, over=g)', **MASKED_Q).quad.filter(pl.col(COL_L) != pl.col(COL_R))
        assert cross.height == 1, "the cross term exists only where 'q' does, one coordinate of two"
        assert _tables('sum(p * q + p, over=g)', **MASKED_Q).obj.height == 1, (
            "the lone 'p' survives only where 'q' does: the product's absence reaches the terms summed beside it"
        )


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

    def test_a_condition_that_leaves_no_column_leaves_every_row_on_its_constants(self, tmp_path, dispatch_spec_inputs):
        """``where: False`` leaves ``0 == demand`` at every balance row; the linopy lane holds no row without a column."""
        with sps.build(dispatch_spec_path(tmp_path, **{'variables.p.where': 'False'}), dispatch_spec_inputs) as model:
            assert (model.metrics().columns, model.metrics().rows > 0) == (0, True), 'rows with no column at all'
            assert model.diagnostics().omissions.is_empty(), 'no row was left out'


# --- row reader and slack ---


class TestWhatARowSays:
    def test_the_row_read_is_the_row_the_solver_was_given(self) -> None:
        """Every term of every row is the matrix handed to the sink; a wrong row index would still look plausible."""
        with sps.build(ROW_READER_COMMITMENT, ROW_READER_COMMITMENT_DATA) as model:
            tables = model._built.tables
            for name in ('commit', 'balance'):
                indexed = model._built.constraints[name]
                coordinates = indexed.table.collect()
                for offset in range(indexed.height):
                    given = tables.matrix_chunk(indexed.start + offset, indexed.start + offset + 1)
                    where = {d: coordinates.item(offset, d) for d in coordinates.columns if d != ROW}
                    read = model.row(name, **where)
                    assert read.terms['coefficient'].to_list() == pytest.approx(given[COEFF].to_list()), (
                        f'{name} at {where} does not carry the coefficients the sink was handed'
                    )
                    assert read.terms.height == given.height

    def test_an_equality_off_its_constant_reads_below_zero_either_way(self) -> None:
        """``==`` holds only at zero, so a residual of either sign is a violation of that size."""
        with sps.build(slack_spec({'fixed': 'y == 2'}), {}) as model:
            over = readback.slacks(model._built.tables, pl.Series('value', [2.5]))
            under = readback.slacks(model._built.tables, pl.Series('value', [1.5]))
        assert (over.item(), under.item()) == pytest.approx((-0.5, -0.5)), 'the residual, signed as a violation'


# --- sos ---


def _live(values: dict[tuple[str, int], bool]) -> pl.DataFrame:
    return by_site_and_size(values).with_columns(pl.col('value').cast(pl.Boolean))


def _gated(sos_type: int, where: str) -> dict[str, Any]:
    """`take` under *where*, with `live` declared where *where* reads it."""
    raw = sos_spec(sos_type)
    take = {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': where}
    live = {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}} if 'live' in where else {}
    return raw | {'variables': {'take': take}, 'parameters': raw['parameters'] | live}


BY_UNIT = {'unit': SOS_SITES, 'size': SOS_SIZES} | {
    name: by_site_and_size(values).rename({'site': 'unit'}) for name, values in (('value', SOS_VALUE), ('cap', SOS_CAP))
}


class TestWhatASetDoesToTheRestOfTheModel:
    @pytest.mark.parametrize(
        ('raw', 'data', 'sets', 'weights', 'columns'),
        [
            pytest.param(_gated(2, 'size != 1'), SOS_DATA, [0, 0, 0, 1, 1, 1], [1, 3, 4] * 2, [0, 1, 2, 3, 4, 5],
                         id='an-absent-member-leaves-the-set-and-its-neighbours-adjacent'),
            pytest.param(_gated(1, 'live'), SOS_DATA | {'live': _live({(s, k): s == 'south' for s in SOS_SITES for k in SOS_SIZES})},
                         [0, 0, 0, 0], [1, 2, 3, 4], [0, 1, 2, 3], id='emptying-the-first-set-leaves-the-numbering-dense'),
            pytest.param(json.loads(json.dumps(sos_spec(1)).replace('site', 'unit')), BY_UNIT, [0, 0, 0, 0, 1, 1, 1, 1], [1, 2, 3, 4] * 2,
                         [0, 2, 4, 6, 1, 3, 5, 7], id='a-set-along-the-leading-dim-interleaves-and-still-arrives-grouped'),
        ],
    )  # fmt: skip
    def test_a_set_is_numbered_densely_in_weight_order_on_its_own_columns(self, raw, data, sets, weights, columns):
        """A set is renumbered where a row was dropped, and a weight orders its members without closing a gap."""
        with sps.build(raw, data) as model:
            table = model._built.tables.sos
        assert table['set'].to_list() == sets, 'the members of a set end up together, numbered without a gap'
        assert table['weight'].to_list() == weights, 'a set is in weight order, an absent member still absent'
        assert table[COL].to_list() == columns, 'a member is the column its coordinate got'

    def test_regrouping_the_members_is_a_different_model_to_a_loaded_solver(self):
        """Two builds that differ only in which sets their columns fall into have different structure digests."""
        raw = raw_of("""
        dimensions: {site: {dtype: str}, size: {dtype: int, ordered: true}}
        parameters: {worth: {dims: [site, size]}, live: {dims: [site, size], dtype: bool, missing: false}}
        variables: {take: {dims: [site, size], bounds: {lower: 0, upper: 1}, where: live}}
        sos: {pick: {variable: take, along: size, type: 1}}
        objective: {sense: maximize, expression: 'sum(sum(take * worth, over=site), over=size)'}
        """)
        worth = by_site_and_size({('north', 0): 3.0, ('north', 1): 5.0, ('south', 0): 5.0, ('south', 1): 0.0})

        def sources(mask: dict[str, list[bool]]) -> dict[str, Any]:
            live = by_site_and_size({(s, k): mask[s][k] for s in SOS_SITES for k in (0, 1)})
            return {'site': SOS_SITES, 'size': [0, 1], 'worth': worth, 'live': live}

        with sps.build(raw, sources({'north': [True, True], 'south': [False, False]})) as model:
            one_set = model._built.tables
            model.update(sources({'north': [True, False], 'south': [True, False]}))
            two_sets = model._built.tables
            assert (one_set.cols.equals(two_sets.cols), one_set.column_count, one_set.row_count) == (True, 2, 0), (
                'the two builds differ in something other than their sets, so this proves nothing'
            )
            assert two_sets.structure != one_set.structure, 'the digest calls a regrouped set the same model'

    @pytest.mark.parametrize('dims', [['site', 'size'], ['size', 'site']], ids=['over-last', 'over-first'])
    def test_a_condition_that_drops_nothing_places_the_sets_where_the_arithmetic_does(self, dims: list[str]):
        """A condition that drops nothing sends one model down the counted path and the arithmetic one, to one table."""
        take = {'dims': dims, 'bounds': {'lower': 0, 'upper': 'cap'}}
        raw = sos_spec(2) | {'variables': {'take': take}}
        masked = _gated(2, 'live') | {'variables': {'take': take | {'where': 'live'}}}
        live = _live(dict.fromkeys(((s, k) for s in SOS_SITES for k in SOS_SIZES), True))
        with sps.build(raw, SOS_DATA) as placed, sps.build(masked, SOS_DATA | {'live': live}) as counted:
            assert placed._built.tables.sos.equals(counted._built.tables.sos), (
                'the two placements disagree about which coordinate is in which set, or at which weight'
            )


class TestTheRowStarts:
    @pytest.mark.parametrize(('chunks', 'row_count', 'starts'), [
        pytest.param([[0, 0, 2, 2, 2, 5]], 7, [0, 2, 2, 5, 5, 5, 6, 6], id='rows-without-a-coefficient'),
        pytest.param([[0, 0, 2], [2, 2, 5]], 7, [0, 2, 2, 5, 5, 5, 6, 6], id='a-row-across-two-chunks'),
        pytest.param([[]], 3, [0, 0, 0, 0], id='no-coefficient'),
    ])  # fmt: skip
    def test_each_row_starts_at_its_first_coefficient(self, chunks, row_count, starts):
        """A row with no coefficient starts where the next one does, whatever chunks the matrix arrived in."""
        matrix = pl.concat([pl.DataFrame({ROW: rows}, schema={ROW: pl.Int64}) for rows in chunks], rechunk=False)
        assert assembly._row_starts(matrix, row_count).tolist() == starts, 'one start per row and one past the last'
