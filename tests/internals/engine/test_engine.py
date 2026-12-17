"""The engine, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml
from mathspec import program as mp

import specsolve as sps
from specsolve import _api as api
from specsolve._engine import assembly, queries, readback
from specsolve._engine.queries import QueryBuilder
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS, solver
from specsolve._sinks.highs import Highs
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import (
    EXPRESSION_READER_SPEC,
    PORT_REFERENCES,
    PORTS_DIR,
    build_program,
    dispatch_spec_path,
    expanded,
    expression_reader_sources,
    override,
    port_sources,
    port_spec,
    recomputed_row_values,
)
from tests.differential import RTOL, differential
from tests.fixtures import raw_of
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.models import (
    COEFFICIENT_FOLD_SOURCES,
    COEFFICIENT_FOLD_SPEC,
    COMMITMENT_YAML,
    EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
    QUADRATIC_COST,
    QUADRATIC_ROW,
    RESOLUTION_PARITY_ACCEPTED,
    ROW_READER_COMMITMENT,
    ROW_READER_COMMITMENT_DATA,
    SOS_CAP,
    SOS_DATA,
    SOS_SITES,
    SOS_SIZES,
    SOS_VALUE,
    by_site_and_size,
    corpus_parity_check_recorded_duals,
    slack_spec,
    sos_spec,
)
from tests.oracle import specsolve_linopy

# --- activity ---

ACTIVITY_RTOL = 1e-9
ACTIVITY_ONLY = frozenset({'activity'})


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


# --- corpus parity ---

#: What the linopy lane accepts and cannot build, keyed by model; a strict xfail on `OracleCannotBuildError`.
LANE_GAPS: dict[str, str] = {
    'osemosys_utopia': '#894 — linopy holds no objective constant',
}


#: The instance files the ports attach, unfiltered.
PORTS_DATA = PORTS_DIR / 'data'

#: PyPSA's secant loss mode on ``pypsa_losses``' own network — its default, where
#: the ported tangent mode is deprecated. From
#: ``examples/ports/references/pypsa/pypsa_losses.py``'s ``secant_objective``,
#: pypsa 1.2.4, under the tolerances that script records.
SECANT_OBJECTIVE = 24432.20488089685

#: The loss each lossy line settles on, ``(snapshot, line)`` in sorted order.
#: Three low-demand snapshots make the flows reach the early segments too.
SECANT_LOSSES = [
    4.319999999999999,
    1.6236570501210394,
    4.319999999999999,
    1.2607240286010466,
    4.319999999999999,
    2.034868195461712,
    0.05571402370778852,
    0.031231008229264477,
    0.3029679080268904,
    0.14940704839558197,
    1.4593292560812914,
    0.753085939715055,
]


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


# --- what the plan refuses ---


# --- resolution parity ---


# --- diagnostics ---


# --- evaluate ---


def evaluate_on_the_spec(expression: str | dict) -> pl.DataFrame:
    """*expression* evaluated on the spec and sources of ``tests/frozen/evaluate.yaml``'s ``dispatched`` group."""
    group = pyyaml.safe_load((Path(__file__).parents[2] / 'frozen' / 'evaluate.yaml').read_text())['dispatched']
    sources = {k: pl.DataFrame(v) if isinstance(v, dict) else v for k, v in group['sources'].items()}
    return sps.evaluate(group['spec'], sources, expression)


# --- expression reader ---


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


# --- quadratic objective ---


def quadratic_objective_spec(expression: str, **patch) -> dict:
    """``QUADRATIC_COST.spec`` with another objective."""
    return {**QUADRATIC_COST.spec, 'objective': {'sense': 'minimize', 'expression': expression}, **patch}


def quad_of(expression: str, sources=None) -> pl.DataFrame:
    """The quadratic stream as a sink is handed it, left unsorted so the order contract is what a test sees."""
    with sps.build(quadratic_objective_spec(expression), dict(sources or QUADRATIC_COST.sources)) as model:
        return model._built.tables.quad


# --- row reader ---


# --- slack ---


# --- sos ---


class TestContract:
    class TestWhatAnActivityIs:
        def test_activity_matches_the_csr_recomputation(self, dispatch_yaml, dispatch_inputs):
            """The solver's row values against Ax recomputed from the model's own CSR."""
            data = dispatch_inputs
            with differential(dispatch_yaml, data, outputs=ACTIVITY_ONLY) as run:
                got = run.result.activity('power_balance')
                assert got.columns == ['snapshot', 'value'], "the activity is keyed by the row's own dimension"
                assert got.height == len(data['snapshot']), 'one activity per balance row, a row per snapshot'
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

    class TestAnEntryThatHoldsNoRow:
        def test_a_where_that_holds_everywhere_builds_the_model_without_it(self, tmp_path: Path):
            spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS}
            gated = {
                **spec,
                'constraints': {'probe': {'dims': ['g', 't'], 'where': 'active', 'expression': 'x <= 0.5'}},
            }
            plain = {**spec, 'constraints': {'probe': {'dims': ['g', 't'], 'expression': 'x <= 0.5'}}}
            sps.write(gated, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'gated.lp')
            sps.write(plain, EMPTY_ENTRIES_EVERYWHERE_SOURCES, tmp_path / 'plain.lp')
            assert (tmp_path / 'gated.lp').read_text() == (tmp_path / 'plain.lp').read_text(), (
                'a where that holds everywhere changed the written model'
            )

    class TestEveryReferencedModelOnBothLanes:
        def test_the_two_loss_approximations_are_one_model(self) -> None:
            """PyPSA's other loss mode is the same rows with different numbers in them."""
            sources = dict(port_sources('pypsa_losses'))
            sources |= {
                name: pl.DataFrame(table)
                for name, table in json.loads((PORTS_DATA / 'pypsa_losses_secants.json').read_text()).items()
            }

            with differential(port_spec('pypsa_losses'), sources, lp=True) as run:
                assert run.result.objective == pytest.approx(SECANT_OBJECTIVE, rel=1e-9), (
                    'the secant instance reaches the number PyPSA reaches under its own default mode'
                )
                loss = run.result.primal('loss').sort(['snapshot', 'line'])['value'].to_list()
                assert loss == pytest.approx(SECANT_LOSSES, rel=1e-9), (
                    'and sits where PyPSA sits on the approximated curve, line by line'
                )

    class TestWhatCannotBeBuilt:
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

    class TestBothLanesResolveAConditionAlike:
        def test_a_condition_that_leaves_no_column_leaves_every_row_on_its_constants(
            self, tmp_path, dispatch_spec_inputs
        ):
            """``where: False`` leaves ``0 == demand`` at every balance row; the linopy lane holds no row without a column."""
            with sps.build(
                dispatch_spec_path(tmp_path, **{'variables.p.where': 'False'}), dispatch_spec_inputs
            ) as model:
                assert (model.metrics().columns, model.metrics().rows > 0) == (0, True), 'rows with no column at all'
                assert model.diagnostics().omissions.is_empty(), 'no row was left out'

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
                occupied = sorted(set(tables.matrix_chunk(0, tables.row_count)[InternalColumn.ROW].to_list()))
                assert (tables.row_count, occupied) == (3, [1, 2]), 'row 0 is built as 0 == 0 and holds no coefficient'
                assert model.diagnostics().omissions.is_empty(), 'a row with no term is not an omission'
                with solver(solver_name)(tables) as sink:
                    answer = sink.run(tables)
                assert answer.status.termination_condition == 'optimal'
                assert answer.objective == pytest.approx(4.0 + 6.0, rel=RTOL), 'the two rows with a term still bind'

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
                assert (
                    pairs.filter(pl.col(InternalColumn.SMALLER_COL) != pl.col(InternalColumn.LARGER_COL)).height == 1
                ), "the cross term exists only where 'q' does — one coordinate of two"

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
                        where = {d: coordinates.item(offset, d) for d in coordinates.columns if d != InternalColumn.ROW}
                        read = model.row(name, **where)
                        assert read.terms['coefficient'].to_list() == pytest.approx(
                            given[InternalColumn.COEFFICIENT].to_list()
                        ), f'{name} at {where} does not carry the coefficients the sink was handed for row {at}'
                        assert read.terms.height == given.height

    class TestTheSlackOfOneSolve:
        def test_an_equality_off_its_constant_reads_below_zero_either_way(self) -> None:
            """``==`` holds only at zero, so a residual of either sign is a violation of that size."""
            with sps.build(slack_spec({'fixed': 'y == 2'}), {}) as model:
                tables = model._built.tables
                over = readback.slacks(tables, pl.Series('value', [2.5]))
                under = readback.slacks(tables, pl.Series('value', [1.5]))
            assert (over.item(), under.item()) == pytest.approx((-0.5, -0.5)), 'the residual, signed as a violation'


class TestRefusals:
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


class TestEdgeCases:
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
            assert (metrics.columns, metrics.rows) == (6 + rows, rows), (
                f'`{where}` admits {rows} of the 6 of each entry'
            )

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

        def test_the_linopy_dual_check_would_notice_a_wrong_price(self) -> None:
            """A recording one step from the truth is refused."""
            name = 'monthly_budget'
            recorded = PORT_REFERENCES[name].get('duals')
            assert recorded, f'{name} is the probe because it records duals — give the probe another model'

            constraint, table = next(iter(recorded.items()))
            wrong = {**table, 'value': [v + 1.0 for v in table['value']]}
            reference = {**PORT_REFERENCES[name], 'duals': {constraint: wrong}}

            with (
                differential(port_spec(name), port_sources(name)) as run,
                pytest.raises(AssertionError, match=constraint),
            ):
                corpus_parity_check_recorded_duals(name, reference, run)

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

        def test_the_same_numbers_in_another_row_order_keep_the_loaded_solver(self) -> None:
            """A coefficient summed over rows in another order differs in its last bit, which is no reason to load again."""
            rng = np.random.default_rng(0)
            items, periods = 2_000, 50
            spec = {
                'dimensions': {'i': {'dtype': 'int'}, 't': {'dtype': 'int', 'ordered': True}},
                'parameters': {'cost': {'dims': ['i', 't']}},
                'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}}},
                'constraints': {'budget': {'dims': [], 'expression': 'sum(cost * x) <= 1e6'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
            }
            cost = pl.DataFrame(
                {
                    'i': np.repeat(np.arange(items), periods),
                    't': np.tile(np.arange(periods), items),
                    'value': rng.uniform(0.0, 1e3, items * periods) * 10.0 ** rng.integers(-6, 6, items * periods),
                }
            )
            with sps.build(spec, {'i': list(range(items)), 't': list(range(periods)), 'cost': cost}) as model:
                model.solve()
                for seed in range(3):
                    model.update({'cost': cost.sample(fraction=1.0, shuffle=True, seed=seed)}).solve()
                assert model.metrics().solver_instances == 1, 'the same numbers, shuffled, loaded the solver again'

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

    class TestOffAnArchive:
        def test_a_declared_name_off_an_archive_is_served_from_disk_not_compiled(
            self, expression_reader_archived, monkeypatch
        ):
            """A declared name was written, so it reads back without a rebuild; only another name reaches the reader."""
            monkeypatch.setattr(api, 'expression_node', lambda *a, **k: pytest.fail('a declared name must not lower'))
            table = sps.read_archive(expression_reader_archived).evaluate('total_gen')
            assert table.columns == ['snapshot', 'value'], 'a declared name off an archive reads its written table'

    class TestTheHoleACoordinateCloses:
        """A label that is not a coordinate of its target is refused, and a label in no group is placed nowhere."""

        def test_sum_over_a_broadcast_dim_still_collapses_its_terms(self):
            """`generator` reaches `x` by broadcast from `w`, so two generators on one bus merge into one coefficient."""
            with sps.build(BROADCAST_GROUP_SUM, BROADCAST_SOURCES) as model:
                tables = model._built.tables
                matrix = tables.matrix_chunk(0, tables.row_count).sort(InternalColumn.ROW, InternalColumn.COL)
                assert matrix.height == 4, 'a column appears twice on a row'
                assert matrix[InternalColumn.COEFFICIENT].to_list() == [3.0, 3.0, 5.0, 5.0], (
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
                matrix = tables.matrix_chunk(0, tables.row_count).sort(InternalColumn.ROW, InternalColumn.COL)
                assert matrix.height == 6, 'one coefficient per (row, generator-on-that-bus), not one per bus'
                assert model.solve().termination_condition == 'optimal'

    class TestTheObjectivesOwnKey:
        """The projection the matrix does not do."""

        def test_an_objective_term_carrying_dims_is_still_summed_per_column(self):
            """A coefficient is the sum over the dimensions the objective projects away."""
            with sps.build(BROADCAST_OBJECTIVE, BROADCAST_OBJECTIVE_SOURCES) as model:
                obj = model._built.tables.obj.sort(InternalColumn.COL)
                assert obj.height == 3, 'one row per column, not one per (bus, snapshot)'
                assert obj[InternalColumn.COEFFICIENT].to_list() == [1111.0] * 3, 'sum(w), not w[-1]'

        def test_an_objective_over_the_variables_own_dims_keeps_its_coefficients(self):
            """A projection that merges nothing changes nothing: each column holds one row and keeps its coefficient."""
            spec = override(BROADCAST_OBJECTIVE, **{'objective.expression': 'sum(y * floor)'})
            with sps.build(spec, BROADCAST_OBJECTIVE_SOURCES) as model:
                obj = model._built.tables.obj.sort(InternalColumn.COL)
                assert obj.height == 3
                assert obj[InternalColumn.COEFFICIENT].to_list() == [1.0, 2.0, 3.0], 'floor itself, un-summed'

    class TestTheFormTheEngineHandsOver:
        """One coefficient per unordered pair, summed, sorted, and never a zero."""

        def test_a_pair_is_stored_once_whichever_order_it_was_written(self):
            """``x·y`` and ``y·x`` are one coefficient, since the LP section would carry two rows as the term twice."""
            written = quad_of('sum(p * q, over=g)')
            reversed_ = quad_of('sum(q * p, over=g)')
            assert written.equals(reversed_), 'the order the factors were written in is not part of the model'
            assert (written[InternalColumn.SMALLER_COL] <= written[InternalColumn.LARGER_COL]).all(), (
                'a pair is ordered by column index'
            )

        def test_the_same_pair_twice_is_summed_rather_than_repeated(self):
            """``p·p + p·p`` is one row of ``2p²``, since a sink scatters by pair and would keep the last write."""
            once = quad_of('sum(p * p, over=g)')
            twice = quad_of('sum(p * p + p * p, over=g)')
            assert twice.height == once.height, 'a repeated pair collapses to one row'
            assert twice[InternalColumn.COEFFICIENT].to_list() == pytest.approx(
                [2 * c for c in once[InternalColumn.COEFFICIENT].to_list()]
            ), 'the one row carries the coefficient twice over'

        def test_the_stream_leaves_sorted_whatever_order_the_terms_were_written_in(self):
            """Naming the higher-numbered variable first must not arrive unsorted, or `structure` reads a moved pattern."""
            backwards = quad_of('sum(q * q, over=g) + sum(p * p, over=g)')
            assert backwards[InternalColumn.SMALLER_COL].to_list() == [0, 1, 2, 3], (
                'the quadratic stream leaves in (col_l, col_r) order however the expression was written'
            )

        def test_a_zero_quadratic_coefficient_states_nothing_and_is_dropped(self):
            """As in the matrix, absence already says zero, and a stored one costs the solver a Hessian coefficient."""
            zeroed = {**QUADRATIC_COST.sources, 'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 3.0]})}
            assert quad_of('sum(p * p * weight, over=g)', zeroed).height == 1

    class TestWhatASetDoesToTheRestOfTheModel:
        def test_an_absent_member_leaves_the_set_and_its_neighbours_adjacent(self):
            """With size 1 absent the members are 0, 2 and 3, and a weight orders them without closing the gap."""
            raw = sos_spec(2)
            raw['variables'] = {
                'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': 'size != 1'}
            }
            with sps.build(raw, SOS_DATA) as model:
                sets = model._built.tables.sos
            assert sets[InternalColumn.SOS_WEIGHT].to_list() == [1, 3, 4] * 2, (
                'the absent member is still in the list, or the order moved'
            )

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
            """A set along the leading dimension interleaves with every other in index order, and still arrives grouped by set."""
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
                assert sets[InternalColumn.SOS_SET].to_list() == [0, 0, 0, 0, 1, 1, 1, 1], (
                    'the members of a set did not end up together'
                )
                assert sets[InternalColumn.SOS_WEIGHT].to_list() == [1, 2, 3, 4] * 2, 'a set is not in weight order'
                assert sets[InternalColumn.COL].to_list() == [0, 2, 4, 6, 1, 3, 5, 7], (
                    'a member is not the column its coordinate got'
                )

        @pytest.mark.parametrize('dims', [['site', 'size'], ['size', 'site']], ids=['over-last', 'over-first'])
        def test_a_condition_that_drops_nothing_places_the_sets_where_the_arithmetic_does(self, dims: list[str]):
            """A condition that drops nothing sends one model down the counted path and the arithmetic one, to one table."""
            take = {'dims': dims, 'bounds': {'lower': 0, 'upper': 'cap'}}
            raw = sos_spec(2) | {'variables': {'take': take}}
            masked = raw | {
                'parameters': raw['parameters']
                | {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}},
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
            raw['parameters'] = raw['parameters'] | {
                'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}
            }
            live = by_site_and_size(
                {(site, size): float(site == 'south') for site in SOS_SITES for size in SOS_SIZES}
            ).with_columns(pl.col('value').cast(pl.Boolean))
            with sps.build(raw, SOS_DATA | {'live': live}) as model:
                assert model._built.tables.sos[InternalColumn.SOS_SET].to_list() == [0, 0, 0, 0], (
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
            matrix = pl.concat(
                [pl.DataFrame({InternalColumn.ROW: rows}, schema={InternalColumn.ROW: pl.Int64}) for rows in chunks],
                rechunk=False,
            )
            assert assembly._row_starts(matrix, row_count).tolist() == starts, 'one start per row and one past the last'
