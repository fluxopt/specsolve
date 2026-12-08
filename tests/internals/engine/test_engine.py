"""The engine, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec.program import (
    Constant,
    Power,
    VariableReference,
)

import specsolve as sps
from specsolve import _api as api
from specsolve import _collect
from specsolve._engine import assembly, queries, readback
from specsolve._engine.queries import QueryBuilder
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
    override,
    port_sources,
    port_spec,
    recomputed_row_values,
)
from tests.conftest import port_sources as sources
from tests.differential import RTOL, differential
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
from tests.oracle import (
    specsolve_linopy,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


# --- activity ---


def _agrees_with_csr(run) -> None:
    """Each constraint's activity against its slice of the recomputation."""
    recomputed = recomputed_row_values(run.relational._built, run.result)
    for name, indexed in run.relational._built.constraints.items():
        got = run.result.activity(name)['value'].to_numpy()
        assert got == pytest.approx(recomputed[indexed.start : indexed.start + indexed.height], rel=ACTIVITY_RTOL), (
            f'the solver judged feasibility against different {name!r} row values than its CSR rows hold. '
            f'Activity is the value of *all* the terms of a row, which is Ax on a linear row and x^T Q x + Ax '
            f'on a quadratic one — `recomputed_row_values` adds both, and this disagreement is that '
            f'invariant failing.'
        )


class TestWhatAnActivityIs:
    def test_activity_matches_the_csr_recomputation(self, dispatch_yaml, dispatch_inputs):
        """The solver's row values against Ax recomputed from the model's own CSR."""
        data = dispatch_inputs
        with differential(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as run:
            got = run.result.activity('power_balance')
            assert got.columns == ['snapshot', 'value']
            assert got.height == len(data['snapshot'])
            _agrees_with_csr(run)

    def test_a_milp_returns_activity_where_dual_refuses(self, commitment_inputs):
        """Activity is gated on `has_primal` alone: an integer incumbent has one."""
        data = commitment_inputs
        with differential(COMMITMENT_YAML, data, outputs=ACTIVITY_ONLY) as run:
            assert run.result.has_primal
            _agrees_with_csr(run)

            balance = run.result.activity('balance').sort('snapshot')['value'].to_numpy()
            assert balance == pytest.approx(data['load'].sort_index().to_numpy(), rel=ACTIVITY_RTOL), (
                'the == balance row is met exactly at any feasible incumbent, so its activity is the load'
            )
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                run.result.dual('balance')


# --- cases ---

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


def _delayed_sources(delay):
    return cases_tables({'t': [0, 1, 2, 3], 'g': ['a', 'b'], 'delay': {'g': ['a', 'b'], 'value': delay}})


class TestWhatABuildSkips:
    """A region that claims no coordinate builds no term, and one the data settles is not read."""

    @pytest.mark.parametrize(
        ('delay', 'terms', 'objective', 'reads'),
        [
            pytest.param([0, 0], 1, 4.0, 'every p is capped at 0.5', id='a-region-that-claims-no-unit-builds-no-term'),
            pytest.param(
                [1, 0],
                2,
                4.5,
                'a reads p one step late, so its last p is free up to 1',
                id='a-region-that-claims-a-unit-builds-its-term',
            ),
        ],
    )
    def test_a_region_builds_a_term_only_where_it_claims_a_coordinate(
        self, monkeypatch, delay, terms, objective, reads
    ):
        """A region claiming nothing read the full product of its dimensions to cut it away, as most PyPSA links do."""
        from specsolve._engine import queries as queries_module

        built = []
        expression = queries_module.QueryBuilder.expression

        def spied(self, e, what, **kwargs):
            terms = expression(self, e, what, **kwargs)
            if what == "constraint 'capped' lhs":
                built.append(len(terms.linear))
            return terms

        monkeypatch.setattr(queries_module.QueryBuilder, 'expression', spied)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), reads
        assert built == [terms], f'`capped` builds {terms} term(s): one per region that claims a unit'

    @pytest.mark.parametrize(
        ('delay', 'objective', 'reads'),
        [
            pytest.param([0, 0], 4.0, 'no unit is delayed, so every p is capped at 0.5', id='settled-false'),
            pytest.param(
                [1, 1], 5.0, 'every unit reads p one step late, so each last p is free up to 1', id='settled-true'
            ),
        ],
    )
    def test_a_region_the_data_settles_is_built_without_reading_its_condition(
        self, monkeypatch, delay, objective, reads
    ):
        """`delay > 0` holds at no unit, or at every unit, and either is read once for the build, not once a region."""
        from specsolve._engine import queries as queries_module

        read, real = [], queries_module.narrowed

        def spied(scope, dims, where):
            read.append(tuple(dims))
            return real(scope, dims, where)

        monkeypatch.setattr(queries_module, 'narrowed', spied)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), reads
        assert not read, f'a region whose condition the data settles was read over {read}'

    @pytest.mark.parametrize(
        'delay', [pytest.param([0, 0], id='settled-false'), pytest.param([1, 1], id='settled-true')]
    )
    def test_a_region_the_data_settles_is_written_out_of_the_program_a_build_reads(self, monkeypatch, delay):
        """One region of `arrival` settles false and the other true, so `specialized` leaves no `cases:` to build."""
        from mathspec import program

        from specsolve._engine import assembly as assembly_module

        programs, real = [], assembly_module.Assembly.__init__

        def spied(self, attached, *args):
            programs.append(attached.program)
            real(self, attached, *args)

        monkeypatch.setattr(assembly_module.Assembly, '__init__', spied)
        sps.build(DELAYED, _delayed_sources(delay)).close()
        capped = programs[0].constraints['capped']
        left = [e for e in program.walk(capped.lhs, capped.rhs) if isinstance(e, program.Cases)]
        assert not left, f'the build reads {left}, where the data settled every region of it'


# --- coefficient fold ---


def _written(constraint: dict, path: Path) -> str:
    sps.write({**COEFFICIENT_FOLD_SPEC, 'constraints': {'row': constraint}}, COEFFICIENT_FOLD_SOURCES, path)
    return path.read_text()


def _outcome(spec: dict, path: Path) -> str:
    """The written model, or the class and first line of the refusal."""
    try:
        sps.write(spec, COEFFICIENT_FOLD_SOURCES, path)
    except DataError as error:
        return f'{type(error).__name__}: {str(error).splitlines()[0]}'
    return path.read_text()


class TestAVariableTimesASumOfParameters:
    @pytest.mark.parametrize(
        'constraint',
        [
            pytest.param(
                {'dims': ['i'], 'expression': 'x * (a - b) <= 10'}, id='a-difference-over-one-set-of-dimensions'
            ),
            pytest.param({'dims': ['i', 'j'], 'expression': 'y * (a + c) <= 10'}, id='terms-over-different-dimensions'),
            pytest.param({'dims': ['i'], 'expression': 'x * (a + d) <= 10'}, id='a-term-absent-at-a-coordinate'),
            pytest.param({'dims': ['i'], 'expression': 'x * (capped + b) <= 10'}, id='terms-from-regions-of-cases'),
            pytest.param({'dims': ['i'], 'expression': 'x * (s + r) <= 10'}, id='scalars'),
            pytest.param({'dims': ['i'], 'expression': '(a - b) * x <= 10'}, id='the-sum-on-the-left'),
            pytest.param(
                {'dims': ['i'], 'expression': 'x * (a + b / (1 + e)) <= 10'}, id='a-divisor-over-a-missing-row'
            ),
        ],
    )
    def test_a_folded_coefficient_writes_the_model_the_distributed_product_writes(
        self, monkeypatch, tmp_path: Path, constraint: dict
    ) -> None:
        folded = _written(constraint, tmp_path / 'folded.lp')
        monkeypatch.setattr(queries, '_one_coefficient', lambda terms: terms)
        distributed = _written(constraint, tmp_path / 'distributed.lp')
        assert folded == distributed, 'adding the parameters up first changed the written model'

    def test_a_variable_times_a_difference_stacks_one_term_per_cell(self, monkeypatch) -> None:
        """Distributed, the row stacked one table per parameter and summed the copies at assembly."""
        stacked = []
        query = assembly.Assembly._linear_query

        def spied(self, held, linear):
            stacked.append(len(linear))
            return query(self, held, linear)

        monkeypatch.setattr(assembly.Assembly, '_linear_query', spied)
        spec = {**COEFFICIENT_FOLD_SPEC, 'constraints': {'row': {'dims': ['i'], 'expression': 'x * (a - b) <= 10'}}}
        sps.build(spec, COEFFICIENT_FOLD_SOURCES).close()
        assert stacked == [1], f'x * (a - b) stacked {stacked} tables, not one'

    @pytest.mark.parametrize(
        ('expressions', 'constraint'),
        [
            pytest.param(
                {},
                {'dims': ['i'], 'expression': '(x + s) * (a + e) <= 10'},
                id='a-constant-beside-the-variable-reads-each-term',
            ),
            pytest.param(
                {'k': {'dims': ['i'], 'cases': {'flagged': {'when': 'flag', 'expression': 'a + b'}}, 'otherwise': 0}},
                {'dims': ['i'], 'expression': 'x + (x + s) * k <= 10'},
                id='a-constant-beside-the-variable-keeps-each-region',
            ),
        ],
    )
    def test_a_factor_with_a_constant_beside_its_variable_builds_as_distributed(
        self, monkeypatch, tmp_path: Path, expressions: dict, constraint: dict
    ) -> None:
        """Folding beside a constant keeps each constant product, and each region's claim, on its own."""
        spec = {
            **COEFFICIENT_FOLD_SPEC,
            'expressions': {**COEFFICIENT_FOLD_SPEC['expressions'], **expressions},
            'constraints': {'row': constraint},
        }
        folded = _outcome(spec, tmp_path / 'folded.lp')
        monkeypatch.setattr(queries, '_one_coefficient', lambda terms: terms)
        distributed = _outcome(spec, tmp_path / 'distributed.lp')
        assert folded == distributed, 'folding beside a constant changed what the build does'

    def test_a_quadratic_times_a_folded_sum_writes_the_model_the_distributed_product_writes(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """`x * x` meets `a - b` as the linear terms do, added up once."""
        spec = {
            **COEFFICIENT_FOLD_SPEC,
            'constraints': {'row': {'dims': ['i'], 'expression': 'x >= 1'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x * x * (a - b))'},
        }
        sps.write(spec, COEFFICIENT_FOLD_SOURCES, tmp_path / 'folded.lp')
        monkeypatch.setattr(queries, '_one_coefficient', lambda terms: terms)
        sps.write(spec, COEFFICIENT_FOLD_SOURCES, tmp_path / 'distributed.lp')
        folded, distributed = ((tmp_path / f'{n}.lp').read_text() for n in ('folded', 'distributed'))
        assert folded == distributed, 'adding the parameters up first changed the quadratic objective'


# --- corpus parity ---

#: What the linopy lane accepts and cannot build, keyed by model; a strict xfail on `OracleCannotBuildError`.
LANE_GAPS: dict[str, str] = {
    'osemosys_utopia': '#894 — linopy holds no objective constant',
}


def _case(name: str) -> Any:
    reason = LANE_GAPS.get(name)
    marks = [pytest.mark.xfail(reason=reason, raises=OracleCannotBuildError, strict=True)] if reason else []
    return pytest.param(name, marks=marks, id=name)


def _same_matrix(name: str, run: Any) -> None:
    """The two lanes wrote the same coefficients, not merely the same shape.

    Each constraint becomes the sorted multiset of its rows, each row the
    sorted multiset of its coefficients, since the lanes number rows and
    columns differently. Structure is compared exactly and values
    approximately, since the lanes reach a coefficient by a different order of
    operations.
    """
    tables = run.relational._built.tables
    for constraint, indexed in run.relational._built.constraints.items():
        if not indexed.height:
            continue
        got = _canonical(tables.matrix_chunk(indexed.start, indexed.start + indexed.height))
        want = _linopy_matrix(run.model, constraint)
        assert [len(r) for r in got] == [len(r) for r in want], (
            f'{name}.{constraint}: the lanes wrote a different number of terms per row'
        )
        flat, expected = [c for r in got for c in r], [c for r in want for c in r]
        assert flat == pytest.approx(expected, rel=1e-9, abs=1e-12), (
            f'{name}.{constraint}: the lanes wrote different coefficients'
        )


def _canonical(matrix: pl.DataFrame) -> list[tuple[float, ...]]:
    """``(row, col, coeff)`` as a sorted multiset of sorted coefficient rows."""
    rows = matrix.group_by(ROW).agg(pl.col(COEFF).sort()).get_column(COEFF).to_list()
    return sorted(tuple(r) for r in rows)


def _linopy_matrix(linopy_lane: Any, constraint: str) -> list[tuple[float, ...]]:
    """The same, off linopy's dense arrays — duplicate terms collapsed first, as the relational lane does."""
    import numpy as np

    c = linopy_lane.constraints[constraint]
    labels = np.asarray(c.labels).reshape(-1)
    variables = np.asarray(c.vars).reshape(len(labels), -1)
    coefficients = np.asarray(c.coeffs).reshape(len(labels), -1)

    rows = []
    for i, label in enumerate(labels):
        if label < 0:
            continue
        collapsed: dict[int, float] = {}
        for column, coefficient in zip(variables[i], coefficients[i], strict=True):
            if column >= 0:
                collapsed[int(column)] = collapsed.get(int(column), 0.0) + float(coefficient)
        rows.append(tuple(sorted(v for v in collapsed.values() if round(v, 12) != 0)))
    return sorted(rows)


def _linopy_matches_the_recorded_duals(name: str, run: Any) -> None:
    """The linopy lane against the published price, where there is one.

    Against the recording rather than the other lane: a recorded dual claims
    this instance has a unique one, where two lanes need not agree on a dual.
    """
    corpus_parity_check_recorded_duals(name, PORT_REFERENCES[name], run)


class TestEveryReferencedModelOnBothLanes:
    @pytest.mark.parametrize('name', [_case(n) for n in sorted(PORT_REFERENCES)])
    def test_both_lanes_and_the_lp_file_reach_one_objective(self, name: str) -> None:
        """The harness is the whole assertion: it builds both lanes and re-solves the LP."""
        with differential(port_spec(name), port_sources(name), lp=True) as run:
            _same_matrix(name, run)
            _linopy_matches_the_recorded_duals(name, run)


# --- diagnostics ---


class TestARowWithNoTerm:
    """A declared row the data leaves with no variable is built."""

    @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
    def test_a_row_with_no_terms_reaches_every_solver(self, solver_name):
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t', 'g'], 'where': 't > 0', 'bounds': {'lower': 0, 'upper': 100}}},
            'constraints': {'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) == load'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(sum(p, over=g), over=t)'},
        }
        data = {'t': [0, 1, 2], 'g': ['a', 'b'], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [0.0, 4.0, 6.0]})}
        with sps.build(spec, data) as model:
            tables = model._built.tables
            occupied = sorted(set(tables.matrix_chunk(0, tables.row_count)[ROW].to_list()))
            assert (tables.row_count, occupied) == (3, [1, 2]), 'row 0 is built as 0 == 0 and holds no coefficient'
            assert model.diagnostics().omissions.is_empty(), 'a row with no term is not an omission'
            with solver(solver_name)(tables) as sink:
                answer = sink.run(tables)
            assert answer.status.termination_condition == 'optimal'
            assert answer.objective == pytest.approx(4.0 + 6.0, rel=RTOL), 'the two rows with a term still bind'


# --- evaluate ---


class TestWhatEvaluateRefusesAndSkips:
    def test_only_the_expression_asked_for_is_queried(self, monkeypatch):
        queried = []
        original = QueryBuilder.expression

        def counting(self, expr, context, **kwargs):
            queried.append(context)
            return original(self, expr, context, **kwargs)

        monkeypatch.setattr(QueryBuilder, 'expression', counting)
        evaluate_on_the_spec('served')
        assert queried == ["named expression 'served'"], (
            'four expressions are declared and one is asked for, so exactly that one is queried'
        )


# --- expression reader ---


class TestADeclaredName:
    def test_a_build_queries_no_expression_and_a_read_queries_exactly_one(self, monkeypatch):
        queried = []
        original = QueryBuilder.expression

        def counting(self, expr, context, **kwargs):
            queried.append(context)
            return original(self, expr, context, **kwargs)

        monkeypatch.setattr(QueryBuilder, 'expression', counting)
        with sps.build(EXPRESSION_READER_SPEC, expression_reader_sources()) as model:
            named = [c for c in queried if c.startswith('named expression')]
            assert named == [], 'a build queries no named expression — fifty declared and none read must cost none'
            assert len(queried) == 2 * len(EXPRESSION_READER_SPEC['constraints']) + 1, (
                'a model declaring expressions queries exactly what one without them queries: '
                'each constraint side, and the objective'
            )
            outcome = model.solve()
            named = [c for c in queried if c.startswith('named expression')]
            assert named == [], 'a solve queries none either — the readers it hands out are thunks'
            outcome.evaluate('spend')
            named = [c for c in queried if c.startswith('named expression')]
            assert named == ["named expression 'spend'"], 'reading one expression queries that one expression'


class TestOffAnArchive:
    def test_a_declared_name_off_an_archive_is_served_from_disk_not_compiled(
        self, expression_reader_archived, monkeypatch
    ):
        """A declared name was written, so it reads back without a rebuild; only another name reaches the reader."""
        monkeypatch.setattr(api, 'expression_node', lambda *a, **k: pytest.fail('a declared name must not lower'))
        table = sps.read_archive(expression_reader_archived).evaluate('total_gen')
        assert table.columns == ['snapshot', 'value'], 'a declared name off an archive reads its written table'


# --- grouped sum ---

BROADCAST_GROUP_SUM = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
        'bus': {'dtype': 'str'},
    },
    'relations': {'gen_bus': {'key': 'generator', 'values': 'bus'}},
    'parameters': {'w': {'dims': ['generator']}, 'limit': {'dims': ['snapshot', 'bus']}},
    'variables': {'x': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {
        'cap': {
            'dims': ['snapshot', 'bus'],
            'expression': 'sum(x * w, over=generator, by=gen_bus[bus]) <= limit',
        }
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

#: g1 and g2 share a bus, so grouping merges two rows carrying the *same*
#: variable — which is the case a broadcast `over` creates and a `dims:` one
#: cannot.
BROADCAST_SOURCES = {
    'snapshot': [0, 1],
    'w': pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'value': [1.0, 2.0, 5.0]}),
    'limit': pl.DataFrame({'snapshot': [0, 0, 1, 1], 'bus': ['b1', 'b2'] * 2, 'value': [9.0, 100.0, 9.0, 100.0]}),
    'generator': ['g1', 'g2', 'g3'],
    'gen_bus': pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'bus': ['b1', 'b1', 'b2']}),
    'bus': pl.DataFrame({'bus': ['b1', 'b2']}),
}


class TestTheHoleACoordinateCloses:
    """A label that is not a coordinate of its target is refused, and a label in no group is placed nowhere."""

    def test_sum_over_a_broadcast_dim_still_collapses_its_terms(self):
        """`generator` reaches `x` by broadcast from `w`, so two generators on one bus merge into one coefficient."""
        with sps.build(BROADCAST_GROUP_SUM, BROADCAST_SOURCES) as model:
            tables = model._built.tables
            matrix = tables.matrix_chunk(0, tables.row_count).sort(ROW, COL)
            assert matrix.height == 4, 'a column appears twice on a row'
            assert matrix[COEFF].to_list() == [3.0, 3.0, 5.0, 5.0], (
                'the 1.0 and the 2.0 merged, at b1 in both snapshots before b2'
            )

            result = model.solve()
        assert result.termination_condition == 'optimal'
        assert result.objective == pytest.approx(6.0), '3x <= 9 at b1, over two snapshots'

    def test_sum_over_a_declared_dim_needs_no_such_collapse(self):
        """When the variable carries the grouped dimension, each merged row has its own column and nothing is added."""
        spec = override(
            BROADCAST_GROUP_SUM,
            **{
                'variables.x.dims': ['snapshot', 'generator'],
                'constraints.cap.expression': 'sum(x * w, over=generator, by=gen_bus[bus]) <= limit',
            },
        )
        with sps.build(spec, BROADCAST_SOURCES) as model:
            tables = model._built.tables
            matrix = tables.matrix_chunk(0, tables.row_count).sort(ROW, COL)
            assert matrix.height == 6, 'one coefficient per (row, generator-on-that-bus), not one per bus'
            assert model.solve().termination_condition == 'optimal'


#: `y` is indexed by bus and `w` by snapshot, so `y * w` holds one row per
#: (bus, snapshot) and one *column* per bus. It is the objective's projection
#: down to `(col, coeff)` that drops the dimensions and merges those rows.
BROADCAST_OBJECTIVE = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'bus': {'dtype': 'str'}},
    'parameters': {'w': {'dims': ['snapshot']}, 'floor': {'dims': ['bus']}},
    'variables': {'y': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'atleast': {'dims': ['bus'], 'expression': 'y >= floor'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(y * w)'},
}

#: ``w`` is deliberately unequal across snapshots, so last-write-wins is not
#: the same number as the sum.
BROADCAST_OBJECTIVE_SOURCES = {
    'snapshot': [0, 1, 2, 3],
    'w': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [1.0, 10.0, 100.0, 1000.0]}),
    'floor': pl.DataFrame({'bus': ['b0', 'b1', 'b2'], 'value': [1.0, 2.0, 3.0]}),
    'bus': pl.DataFrame({'bus': ['b0', 'b1', 'b2']}),
}


class TestTheObjectivesOwnKey:
    """The projection the matrix does not do."""

    def test_an_objective_term_carrying_dims_is_still_summed_per_column(self):
        """A coefficient is the sum over the dimensions the objective projects away."""
        with sps.build(BROADCAST_OBJECTIVE, BROADCAST_OBJECTIVE_SOURCES) as model:
            obj = model._built.tables.obj.sort(COL)
            assert obj.height == 3, 'one row per column, not one per (bus, snapshot)'
            assert obj[COEFF].to_list() == [1111.0] * 3, 'sum(w), not w[-1]'

    def test_an_objective_over_the_variables_own_dims_keeps_its_coefficients(self):
        """A projection that merges nothing changes nothing: each column holds one row and keeps its coefficient."""
        spec = override(BROADCAST_OBJECTIVE, **{'objective.expression': 'sum(y * floor)'})
        with sps.build(spec, BROADCAST_OBJECTIVE_SOURCES) as model:
            obj = model._built.tables.obj.sort(COL)
            assert obj.height == 3
            assert obj[COEFF].to_list() == [1.0, 2.0, 3.0], 'floor itself, un-summed'


# --- order ---

#: Ports whose model moves when the rows of a table are shuffled, and why.
MOVES = {
    'osemosys_utopia': ('a cost or a constant summed over rows in no fixed order differs in its last bit (#1898)'),
}

#: polars 1.x runs ``auto`` in memory, so only polars 2 streams a build above the limit.
AUTO_STREAMS = int(pl.__version__.split('.')[0]) >= 2


@pytest.fixture
def port_that_holds(port: dict[str, Any], request: pytest.FixtureRequest) -> dict[str, Any]:
    """*port*, expected to fail where ``MOVES`` says its model moves."""
    if reason := MOVES.get(port['name']):
        request.applymarker(pytest.mark.xfail(reason=reason))
    return port


def _built(port: dict[str, Any], given: Mapping[str, Any]) -> tuple[bytes, ...]:
    """The built model to the last bit: what a re-solve may not change, then every number it may.

    The objective is read through the dense cost vector, since ``obj`` carries
    no order contract.
    """
    with sps.build(expanded(port['spec']), given) as model:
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


def _shuffled(port: dict[str, Any], seed: int) -> dict[str, Any]:
    """*port*'s sources with the rows of every table but a dimension's shuffled."""
    dimensions = sps.check(expanded(port['spec'])).dimensions
    return {
        name: table.sample(fraction=1.0, shuffle=True, seed=seed)
        if isinstance(table, pl.DataFrame) and name not in dimensions
        else table
        for name, table in sources(port['name']).items()
    }


class TestRowOrderCarriesNoMeaning:
    @pytest.mark.parametrize('above_the_limit', [False, True], ids=['below-the-limit', 'above-the-limit'])
    def test_the_same_sources_build_the_same_model(
        self,
        port: dict[str, Any],
        above_the_limit: bool,
        monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest,
    ) -> None:
        """Every port holds below `IN_MEMORY_REACH`, where the build runs in memory; above it a ``MOVES`` one moves."""
        if above_the_limit:
            monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', 0)
            if (reason := MOVES.get(port['name'])) and AUTO_STREAMS:
                request.applymarker(pytest.mark.xfail(reason=reason, strict=True))
        given = sources(port['name'])
        assert _built(port, given) == _built(port, given)

    @pytest.mark.parametrize('seed', [0, 1])
    def test_shuffled_tables_build_the_same_model(self, port_that_holds: dict[str, Any], seed: int) -> None:
        plain = _built(port_that_holds, sources(port_that_holds['name']))
        assert _built(port_that_holds, _shuffled(port_that_holds, seed)) == plain, (
            'shuffling the rows of a table built another model'
        )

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
        builds = {_built({'spec': spec}, given) for _ in range(5)}
        assert len(builds) == 1, 'five builds from the same sources gave more than one model'


# --- power ---


class TestAPowerOverParameters:
    def test_a_power_over_a_variable_is_refused_at_the_plan_boundary(self):
        """`check` refuses it before a program exists, so the program is built by hand."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'growth': {'dims': []}, 'period': {'dims': ['g']}},
            'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'meet': {'dims': [], 'expression': 'sum(p) >= 1'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p * growth)'},
        }
        sources = {
            'g': ['a'],
            'growth': pl.DataFrame({'value': [1.1]}),
            'period': pl.DataFrame({'g': ['a'], 'value': [2.0]}),
        }
        model = sps.build(spec, sources)
        program = model._program
        expression = Power(VariableReference('p', dims=('g',)), Constant(2.0, dims=()), dims=('g',))
        patched = dataclasses.replace(program, objective=dataclasses.replace(program.objective, expression=expression))
        with pytest.raises((LanguageError, AssertionError), match='power over variables'):
            build_program(patched, dict(model._sources))


# --- quadratic objective ---


def quad_of(expression: str, sources=None) -> pl.DataFrame:
    """The quadratic stream as a sink is handed it, left unsorted so the order contract is what a test sees."""
    with sps.build(quadratic_objective_spec(expression), dict(sources or QUADRATIC_COST.sources)) as model:
        return model._built.tables.quad


class TestTheFormTheEngineHandsOver:
    """One coefficient per unordered pair, summed, sorted, and never a zero."""

    def test_a_pair_is_stored_once_whichever_order_it_was_written(self):
        """``x·y`` and ``y·x`` are one coefficient, since the LP section would carry two rows as the term twice."""
        written = quad_of('sum(p * q, over=g)')
        reversed_ = quad_of('sum(q * p, over=g)')
        assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
        assert (written[COL_L] <= written[COL_R]).all(), 'a pair is ordered by column index'

    def test_the_same_pair_twice_is_summed_rather_than_repeated(self):
        """``p·p + p·p`` is one row of ``2p²``, since a sink scatters by pair and would keep the last write."""
        once = quad_of('sum(p * p, over=g)')
        twice = quad_of('sum(p * p + p * p, over=g)')
        assert twice.height == once.height, 'a repeated pair collapses to one row'
        assert twice[COEFF].to_list() == pytest.approx([2 * c for c in once[COEFF].to_list()])

    def test_the_stream_leaves_sorted_whatever_order_the_terms_were_written_in(self):
        """Naming the higher-numbered variable first must not arrive unsorted, or `structure` reads a moved pattern."""
        backwards = quad_of('sum(q * q, over=g) + sum(p * p, over=g)')
        assert backwards[COL_L].to_list() == [0, 1, 2, 3], (
            'the quadratic stream leaves in (col_l, col_r) order however the expression was written'
        )

    def test_a_zero_quadratic_coefficient_states_nothing_and_is_dropped(self):
        """As in the matrix, absence already says zero, and a stored one costs the solver a Hessian coefficient."""
        zeroed = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
        assert quad_of('sum(p * p * weight, over=g)', zeroed).height == 1


class TestAbsenceShapeOperatorsAndTheDegreeCeiling:
    """A quadratic term is absent, moved and reloaded by the rules every other term follows."""

    def test_a_quadratic_term_is_absent_where_either_factor_is(self):
        """A `where:` on one factor only makes the presence a conjunction: the term vanishes where ``q`` does."""
        masked = quadratic_objective_spec('sum(p * p + p * q + q * q, over=g)')
        masked['variables'] = {
            **QUADRATIC_COST.spec['variables'],
            'q': {**QUADRATIC_COST.spec['variables']['q'], 'where': 'weight > 2'},
        }
        with differential(masked, QUADRATIC_COST.sources, lp=True):
            pass

        with sps.build(masked, QUADRATIC_COST.sources) as model:
            pairs = model._built.tables.quad
            assert pairs.filter(pl.col(COL_L) != pl.col(COL_R)).height == 1, (
                "the cross term exists only where 'q' does — one coordinate of two"
            )

    def test_absence_under_a_quadratic_term_reaches_its_siblings(self):
        """Where ``q`` is absent the sum takes neither the product nor the lone ``p`` beside it."""
        masked = quadratic_objective_spec('sum(p * q + p, over=g)')
        masked['variables'] = {
            **QUADRATIC_COST.spec['variables'],
            'q': {**QUADRATIC_COST.spec['variables']['q'], 'where': 'weight > 2'},
        }
        with sps.build(masked, QUADRATIC_COST.sources) as model:
            objective = model._built.tables.obj
            assert objective.height == 1, (
                "the lone 'p' survives only where 'q' does — a quadratic term is absent wherever "
                'either of its factors is, and that absence reaches the terms summed beside it'
            )


# --- resolution parity ---


def _both_lanes_agree(path, data, where):
    """Both lanes build the same number of `p` variables from *path*, and end in the same status."""
    m = specsolve_linopy.build(path, data)
    linopy_rows = int((m.variables['p'].labels != -1).sum())
    linopy_status = m.solve(solver_name='highs')[1]

    with sps.build(path, data) as model:
        relational_rows = model._built.variables['p'].table.select(pl.len()).collect().item()
        relational_status = model.solve().termination_condition

    assert linopy_rows == relational_rows, f'{where}: {linopy_rows} vs {relational_rows} variables'
    assert linopy_status == relational_status, f'{where}: {linopy_status} vs {relational_status}'


class TestBothLanesResolveAConditionAlike:
    @pytest.mark.parametrize('where', [w for w in RESOLUTION_PARITY_ACCEPTED if w != 'False'])
    def test_both_lanes_build_the_same_model(self, tmp_path, dispatch_spec_inputs, where):
        """Both lanes agree on *which* model they built, feasible or not."""
        _both_lanes_agree(dispatch_spec_path(tmp_path, **{'variables.p.where': where}), dispatch_spec_inputs, where)

    def test_a_condition_that_leaves_no_column_leaves_every_row_on_its_constants(self, tmp_path, dispatch_spec_inputs):
        """``where: False`` leaves ``0 == demand`` at every balance row; the linopy lane holds no row without a column."""
        with sps.build(dispatch_spec_path(tmp_path, **{'variables.p.where': 'False'}), dispatch_spec_inputs) as model:
            assert (model.metrics().columns, model.metrics().rows > 0) == (0, True), 'rows with no column at all'
            assert model.diagnostics().omissions.is_empty(), 'no row was left out'

    def test_a_named_condition_builds_the_model_its_condition_builds(self, tmp_path, dispatch_spec_inputs):
        """A `conditions:` entry read by name leaves absent what its condition leaves absent, on both lanes."""
        named = dispatch_spec_path(
            tmp_path, **{'conditions.generates': {'condition': 'p_max > 150'}, 'variables.p.where': 'NOT generates'}
        )
        _both_lanes_agree(named, dispatch_spec_inputs, 'NOT generates')


# --- row reader ---


class TestWhatARowSays:
    def test_the_row_read_is_the_row_the_solver_was_given(self) -> None:
        """Every term of every row is the matrix handed to the sink; a wrong row index would still look plausible."""
        with sps.build(ROW_READER_COMMITMENT, ROW_READER_COMMITMENT_DATA) as model:
            tables = model._built.tables
            for name in ('commit', 'balance'):
                indexed = model._built.constraints[name]
                coordinates = indexed.table.collect()
                for offset in range(indexed.height):
                    at = indexed.start + offset
                    given = tables.matrix_chunk(at, at + 1)
                    where = {d: coordinates.item(offset, d) for d in coordinates.columns if d != ROW}
                    read = model.row(name, **where)
                    assert read.terms['coefficient'].to_list() == pytest.approx(given[COEFF].to_list()), (
                        f'{name} at {where} does not carry the coefficients the sink was handed for row {at}'
                    )
                    assert read.terms.height == given.height


# --- slack ---


class TestTheSlackOfOneSolve:
    def test_an_equality_off_its_constant_reads_below_zero_either_way(self) -> None:
        """``==`` holds only at zero, so a residual of either sign is a violation of that size."""
        with sps.build(slack_spec({'fixed': 'y == 2'}), {}) as model:
            tables = model._built.tables
            over = readback.slacks(tables, pl.Series('value', [2.5]))
            under = readback.slacks(tables, pl.Series('value', [1.5]))
        assert (over.item(), under.item()) == pytest.approx((-0.5, -0.5)), 'the residual, signed as a violation'


# --- sos ---


class TestWhatASetDoesToTheRestOfTheModel:
    def test_an_absent_member_leaves_the_set_and_its_neighbours_adjacent(self):
        """With size 1 absent the members are 0, 2 and 3, and a weight orders them without closing the gap."""
        raw = sos_spec(2)
        raw['variables'] = {
            'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': 'size != 1'}
        }
        with sps.build(raw, SOS_DATA) as model:
            sets = model._built.tables.sos
        assert sets['weight'].to_list() == [1, 3, 4] * 2, 'the absent member is still in the list, or the order moved'

    def test_regrouping_the_members_is_a_different_model_to_a_loaded_solver(self):
        """Two builds that differ only in which sets their columns fall into have different structure digests."""
        raw = {
            'dimensions': {'site': {'dtype': 'str'}, 'size': {'dtype': 'int', 'ordered': True}},
            'parameters': {
                'worth': {'dims': ['site', 'size']},
                'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False},
            },
            'variables': {'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 1}, 'where': 'live'}},
            'sos': {'pick': {'variable': 'take', 'along': 'size', 'type': 1}},
            'objective': {'sense': 'maximize', 'expression': 'sum(sum(take * worth, over=site), over=size)'},
        }
        worth = by_site_and_size({('north', 0): 3.0, ('north', 1): 5.0, ('south', 0): 5.0, ('south', 1): 0.0})
        together = {'north': [True, True], 'south': [False, False]}
        apart = {'north': [True, False], 'south': [True, False]}

        def live(mask: dict[str, list[bool]]) -> dict[str, Any]:
            return {
                'site': SOS_SITES,
                'size': [0, 1],
                'worth': worth,
                'live': by_site_and_size({(s, k): mask[s][k] for s in SOS_SITES for k in (0, 1)}),
            }

        with sps.build(raw, live(together)) as model:
            one_set = model._built.tables
            model.update(live(apart))
            two_sets = model._built.tables
            assert (one_set.cols.equals(two_sets.cols), one_set.column_count, one_set.row_count) == (True, 2, 0), (
                'the two builds differ in something other than their sets, so this proves nothing'
            )
            assert two_sets.structure != one_set.structure, 'the digest calls a regrouped set the same model'

    def test_a_set_that_runs_along_a_leading_dim_still_arrives_grouped(self):
        """A set along the leading dim interleaves with every other in index order, and still arrives grouped by set."""
        raw = json.loads(json.dumps(sos_spec(1)).replace('site', 'unit'))
        data = {
            'unit': SOS_SITES,
            'size': SOS_SIZES,
            'value': by_site_and_size(SOS_VALUE).rename({'site': 'unit'}),
            'cap': by_site_and_size(SOS_CAP).rename({'site': 'unit'}),
        }
        assert sps.check(raw).variables['take'].dims == ('size', 'unit'), 'the set runs along the leading dim'
        with sps.build(raw, data) as model:
            sets = model._built.tables.sos
            assert sets['set'].to_list() == [0, 0, 0, 0, 1, 1, 1, 1], 'the members of a set did not end up together'
            assert sets['weight'].to_list() == [1, 2, 3, 4] * 2, 'a set is not in weight order'
            assert sets[COL].to_list() == [0, 2, 4, 6, 1, 3, 5, 7], 'a member is not the column its coordinate got'

    @pytest.mark.parametrize('dims', [['site', 'size'], ['size', 'site']], ids=['over-last', 'over-first'])
    def test_a_condition_that_drops_nothing_places_the_sets_where_the_arithmetic_does(self, dims: list[str]):
        """A condition that drops nothing sends one model down the counted path and the arithmetic one, to one table."""
        take = {'dims': dims, 'bounds': {'lower': 0, 'upper': 'cap'}}
        raw = sos_spec(2) | {'variables': {'take': take}}
        masked = raw | {
            'parameters': raw['parameters'] | {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}},
            'variables': {'take': take | {'where': 'live'}},
        }
        live = by_site_and_size(
            dict.fromkeys(((site, size) for site in SOS_SITES for size in SOS_SIZES), 1.0)
        ).with_columns(pl.col('value').cast(pl.Boolean))
        with sps.build(raw, SOS_DATA) as placed, sps.build(masked, SOS_DATA | {'live': live}) as counted:
            assert placed._built.tables.sos.equals(counted._built.tables.sos), (
                'the two placements disagree about which coordinate is in which set, or at which weight'
            )

    def test_a_condition_that_empties_a_set_leaves_the_numbering_dense(self):
        """A set is renumbered where a row was dropped, so emptying the first set leaves no gap in the numbers."""
        take = {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': 'live'}
        raw = sos_spec(1) | {'variables': {'take': take}}
        raw['parameters'] = raw['parameters'] | {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}}
        live = by_site_and_size(
            {(site, size): float(site == 'south') for site in SOS_SITES for size in SOS_SIZES}
        ).with_columns(pl.col('value').cast(pl.Boolean))
        with sps.build(raw, SOS_DATA | {'live': live}) as model:
            assert model._built.tables.sos['set'].to_list() == [0, 0, 0, 0], (
                'the emptied set left a gap, so a set number is a position rather than an index'
            )


class TestTheRowStarts:
    @pytest.mark.parametrize(
        ('chunks', 'row_count', 'starts'),
        [
            pytest.param([[0, 0, 2, 2, 2, 5]], 7, [0, 2, 2, 5, 5, 5, 6, 6], id='rows-without-a-coefficient'),
            pytest.param([[0, 0, 2], [2, 2, 5]], 7, [0, 2, 2, 5, 5, 5, 6, 6], id='a-row-across-two-chunks'),
            pytest.param([[]], 3, [0, 0, 0, 0], id='no-coefficient'),
        ],
    )
    def test_each_row_starts_at_its_first_coefficient(self, chunks, row_count, starts):
        """A row with no coefficient starts where the next one does, whatever chunks the matrix arrived in."""
        matrix = pl.concat([pl.DataFrame({ROW: rows}, schema={ROW: pl.Int64}) for rows in chunks], rechunk=False)
        assert assembly._row_starts(matrix, row_count).tolist() == starts, 'one start per row and one past the last'


class TestCollectsAnsweredInOneCollect:
    def test_tables_asked_for_in_groups_come_back_in_those_groups(self, monkeypatch):
        """One collect answers every group, and each answer goes back to the group and the place it was asked in."""
        passes = []
        original = pl.collect_all

        def recording(tables, **kwargs):
            passes.append(len(tables))
            return original(tables, **kwargs)

        monkeypatch.setattr(pl, 'collect_all', recording)
        ones, none, pair = _collect.run(
            _collect.ask_groups([pl.LazyFrame({'a': [1]})], [], [pl.LazyFrame({'b': [2]}), pl.LazyFrame({'c': [3]})])
        )
        assert passes == [3], 'the three tables of the three groups are collected in one collect'
        assert [table.columns for table in ones] == [['a']], 'the first group holds its one table'
        assert not none, 'a group that asked for nothing holds nothing'
        assert [table.columns for table in pair] == [['b'], ['c']], 'the last group holds its two, in the order asked'

    def test_attempted_hands_back_what_finished_before_its_first_failure(self):
        """The second of three generators raises: the first's result comes back with the error, and the third never runs."""
        ran = []

        def step(name: str, fails: bool = False):
            ran.append(name)
            (got,) = yield [pl.LazyFrame({name: [1]})]
            if fails:
                raise RuntimeError(f'{name} fails')
            return got.columns

        results, failed = _collect.attempted([step('a'), step('b', fails=True), step('c')])
        assert results == [['a']], 'only the generator before the failure hands back a result'
        assert str(failed) == 'b fails'
        assert ran == ['a', 'b', 'c'], 'every generator starts, since the failure comes a collect later'

    def test_attempted_collects_nothing_for_a_generator_after_the_one_whose_collect_raised(self, monkeypatch):
        """A collect polars refuses runs again one generator at a time, and stops at the one that asked for what it refused (#2308)."""
        collects, original = [], pl.collect_all

        def recording(tables, **kwargs):
            collects.append([name for table in tables for name in table.collect_schema().names()])
            return original(tables, **kwargs)

        def step(name: str, digits: str):
            (got,) = yield [pl.LazyFrame({name: [digits]}).select(pl.col(name).str.to_integer())]
            return got.columns

        monkeypatch.setattr(pl, 'collect_all', recording)
        results, failed = _collect.attempted([step('a', '1'), step('b', 'x'), step('c', '3')])
        assert results == [['a']], 'only the generator before the refusal hands back a result'
        assert isinstance(failed, pl.exceptions.PolarsError), f'polars refused `x` as an integer, not {failed!r}'
        assert collects == [['a', 'b', 'c'], ['a'], ['b']], (
            'all three at once, then one at a time up to the one polars refused'
        )
