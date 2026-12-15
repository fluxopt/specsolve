"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._engine import assembly
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS
from tests.conftest import (
    UPDATE_COORDINATES,
    UPDATE_GENERATORS,
    UPDATE_SNAPSHOTS,
    expanded,
    override,
    port_sources,
    update_sources,
)
from tests.models import (
    UPDATE_PER_ROW,
    UPDATE_PLANTS,
    UPDATE_REACH,
    UPDATE_ROLE_DATA,
    UPDATE_ROLE_GENERATORS,
    UPDATE_ROLES,
    update_reach_sources,
)

# ---------------------------------------------------------------------------
# the same oracle, over models nobody here wrote
# ---------------------------------------------------------------------------

#: One walk over a port's own data. **1.0 first** pins determinism: two builds
#: of one model have to hash alike or no driver takes the fast path. Then two
#: scalings, each updated off the state the last one left.
WALK = [1.0, 1.25, 0.8]

#: `tsp_mtz` walks nowhere: gr17's branch-and-bound is seconds a solve and a
#: walk takes three of them per model, which is a third of the suite's runtime
#: for one port. The other three discrete ports reach the same paths in a tenth
#: of the time.
TOO_SLOW_TO_WALK = {'tsp_mtz'}

#: `transport_modes` prices two of its eleven connections at 12 — `d1_c1_road`
#: and `d2_c2_rail` — so once the walk scales the stocks the optimum is reached
#: at more than one vertex, and which one a solve lands on is a simplex route
#: rather than an answer, so its primal values are not compared. Book data, so
#: the tie is not ours to perturb away.
ALTERNATE_OPTIMA = {'transport_modes'}

#: Constraints whose prices the walk compares for layout but not for numbers.
#: An investment optimum sits on a kink of the piecewise-linear value of
#: capacity — the marginal MW is worth more than capex on one side of a load
#: level and less on the other — so how the capacity rent splits across the
#: snapshots binding there is a free dual ray, and a warm-started re-solve
#: legitimately lands on a different split than a cold one. The objective, the
#: layouts and every other price (`balance`, whose degeneracy would move the
#: objective) stay exact.
NONUNIQUE_PRICES: dict[str, set[str]] = {'multi_period': {'within_cap'}}


def _declared(given: dict[str, Any], program: Any) -> dict[str, Any]:
    """*given* less the names the model never declares, which `update` refuses and `build` ignores."""
    declared = {*program.parameters, *program.dimensions, *program.relations}
    return {name: value for name, value in given.items() if name in declared}


def _scaled(given: dict[str, Any], by: float) -> dict[str, Any]:
    """*given* with every dimensioned real-valued table scaled, and nothing else.

    Dimensioned, because a **scalar** in this corpus is as often a formulation
    constant as a quantity — `tsp_mtz`'s ``n`` is the Miller-Tucker-Zemlin
    bound — and scaling one of those writes a different *model* rather than
    different numbers for the same one. Real-valued for the same reason: an
    integer index or a label is structure.
    """
    scalable = pl.col('value') * by
    return {
        name: value.with_columns(scalable)
        if isinstance(value, pl.DataFrame) and value.schema.get('value') == pl.Float64 and len(value.columns) > 1
        else value
        for name, value in given.items()
    }


def _prices(result: Any, program: Any) -> dict[str, pl.DataFrame] | None:
    """Every constraint's prices, or ``None`` where this answer carries none."""
    try:
        return {name: result.dual(name) for name in program.constraints}
    except sps.errors.SpecsolveError:
        return None


def _alike_by_coordinate(got: pl.DataFrame, want: pl.DataFrame, *, values: bool, where: str) -> None:
    """*got* is *want*'s table: same coordinates in the same order, same numbers."""
    assert got.drop('value').equals(want.drop('value')), f'{where}: came back keyed or ordered differently'
    if values:
        assert got['value'].to_list() == pytest.approx(want['value'].to_list()), f'{where}: different numbers'


class TestAnUpdateAnswersWhatAFreshBuildAnswers:
    def test_a_update_walk_answers_what_a_fresh_build_answers(self, port):
        """The oracle again, over ported models, three updates deep."""
        if port['name'] in TOO_SLOW_TO_WALK:
            pytest.skip(f'{port["name"]} is too slow to walk — see TOO_SLOW_TO_WALK')

        program = expanded(port['spec']).program
        given = _declared(port_sources(port['name']), program)

        with sps.build(expanded(port['spec']), given) as model:
            model.solve()
            for step, factor in enumerate(WALK):
                change = _scaled(given, factor)
                where = f'{port["name"]} x{factor}'
                with sps.solve(expanded(port['spec']), change) as reference:
                    got = model.update(change).solve(start=None)

                    assert got.termination_condition == reference.termination_condition, (
                        f'{where}: terminated differently'
                    )
                    assert got.has_primal == reference.has_primal, f'{where}: one left values and the other did not'
                    if reference.has_primal:
                        assert got.objective == pytest.approx(reference.objective), f'{where}: a different optimum'
                        wanted = _prices(reference, program)
                        assert (_prices(got, program) is None) == (wanted is None), (
                            f'{where}: one is priced and one is not'
                        )
                        unique = port['name'] not in ALTERNATE_OPTIMA
                        for name in program.variables:
                            _alike_by_coordinate(
                                got.primal(name),
                                reference.primal(name),
                                values=wanted is not None and unique,
                                where=f'{where} {name}',
                            )
                        for name in wanted or {}:
                            exact = name not in NONUNIQUE_PRICES.get(port['name'], set())
                            _alike_by_coordinate(
                                got.dual(name), wanted[name], values=exact, where=f'{where} {name} price'
                            )

                if not step:
                    assert model.metrics().solver_instances == 1, (
                        'the same numbers updated have to hash alike, or no driver ever takes the fast path'
                    )


def _same_tables(got: Any, want: Any, where: str) -> None:
    """Two sets of sink tables hold the same model: every table alike, a sum in another order alike to its last bits."""
    for table in ('cols', 'rows', 'matrix', 'qmatrix', 'quad', 'sos'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert_frame_equal(got.obj.sort(InternalColumn.COL), want.obj.sort(InternalColumn.COL), rel_tol=1e-12, abs_tol=0.0)
    assert (got.row_starts == want.row_starts).all(), f'{where}: the matrix rows start elsewhere'
    assert (got.column_count, got.row_count) == (want.column_count, want.row_count), f'{where}: another shape'
    assert got.objective_constant == pytest.approx(want.objective_constant, rel=1e-12), f'{where}: another constant'


def _same_diagnostics(model: Any, reference: Any, where: str) -> None:
    """Two models report the same shape and the same ranges, an entry at a time in build order."""
    shapes = [(m.columns, m.rows, m.nonzeros) for m in (model.metrics(), reference.metrics())]
    assert shapes[0] == shapes[1], f'{where}: another shape'
    got, want = model.diagnostics(), reference.diagnostics()
    for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert got.objective_range == pytest.approx(want.objective_range, rel=1e-12), f'{where}: another objective range'


@pytest.fixture
def spliced(monkeypatch) -> list[bool]:
    """One entry per update that read new numbers onto the standing build rather than building again."""
    real = assembly.Assembly.splice
    took: list[bool] = []
    monkeypatch.setattr(assembly.Assembly, 'splice', lambda *args: took.append(True) or real(*args))
    return took


#: Where a coefficient changes, the loaded solver still loads again: it takes
#: bounds, costs and constants by value, and its matrix whole.
COEFFICIENT = 'sum(eff * p, over=generator) >= demand'

#: A variable whose coefficient a `cases:` condition picks: 2 where `flag`
#: holds, 1 elsewhere.
CASES_ON_A_VARIABLE = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'flag': {'dims': ['t'], 'dtype': 'bool'}},
    'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
    'expressions': {
        'scaled': {'dims': ['t'], 'cases': {'flagged': {'when': 'flag', 'expression': '2 * x'}}, 'otherwise': 'x'}
    },
    'constraints': {'under': {'dims': ['t'], 'expression': 'scaled <= 10'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

#: A shift whose offset is a parameter, so `lead` picks which column each row reads.
SHIFT_BY_A_PARAMETER = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'lead': {'dims': ['g'], 'dtype': 'int'}},
    'variables': {
        'level': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}},
        'take': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'constraints': {'link': {'dims': ['g', 't'], 'expression': 'take <= shift(level, along=t, offset=lead, edge=0)'}},
    'objective': {
        'sense': 'maximize',
        'expression': 'sum(sum(take, over=g), over=t) - sum(sum(level, over=g), over=t)',
    },
}

#: `cap` never exceeds 100, so `idle` holds no column and `unmet` no row; `floor`
#: and `ceiling` feed only them, so changing their numbers splices them without a build.
IDLE = {
    'dimensions': {'g': {}},
    'parameters': {'cap': {'dims': ['g']}, 'floor': {'dims': ['g']}, 'ceiling': {'dims': ['g']}},
    'variables': {
        'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}},
        'idle': {'dims': ['g'], 'where': 'cap > 100', 'bounds': {'lower': 0, 'upper': 'ceiling'}},
    },
    'constraints': {'unmet': {'dims': ['g'], 'where': 'cap > 100', 'expression': 'x >= floor'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


def _idle_data(floor: float, ceiling: float) -> dict[str, object]:
    labels = ['a', 'b']
    return {
        'g': labels,
        'cap': pl.DataFrame({'g': labels, 'value': [2.0, 3.0]}),
        'floor': pl.DataFrame({'g': labels, 'value': [floor] * 2}),
        'ceiling': pl.DataFrame({'g': labels, 'value': [ceiling] * 2}),
    }


#: `on` is false at every generator, so `used` is 0 and `unmet` is built with no variable: `0 <= floor`.
NO_VARIABLE_LEFT = {
    'dimensions': {'g': {}},
    'parameters': {'floor': {'dims': ['g']}, 'on': {'dims': ['g'], 'dtype': 'bool'}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
    'expressions': {'used': {'dims': ['g'], 'cases': {'running': {'when': 'on', 'expression': 'x'}}, 'otherwise': '0'}},
    'constraints': {'unmet': {'dims': ['g'], 'expression': 'used <= floor'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


def _no_variable_data(floor: float) -> dict[str, object]:
    labels = ['a', 'b']
    return {
        'g': labels,
        'on': pl.DataFrame({'g': labels, 'value': [False, False]}),
        'floor': pl.DataFrame({'g': labels, 'value': [floor] * 2}),
    }


#: `on` is 1 at every generator, so the data settles every atom of it true and the build drops it.
FLAGGED = {
    'a constraint where': {
        'constraints.floor': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'p >= 1'},
    },
    'a cases condition in the objective': {
        'expressions.charge': {
            'dims': ['generator'],
            'cases': {'cheap': {'when': 'on > 0', 'expression': 'price'}},
            'otherwise': '3 * price',
        },
        'objective.expression': 'sum(p * charge)',
    },
}


class TestAChangeOfNumbersAlone:
    """New numbers at the coordinates they had are read onto the standing build, and anything else builds in full."""

    def test_a_change_of_numbers_alone_hands_over_what_a_fresh_build_does(self, port):
        """Each real-valued parameter of a port, its numbers changed alone, gives a fresh build's tables and diagnostics, whichever way the update went."""
        if port['name'] in TOO_SLOW_TO_WALK:
            pytest.skip(f'{port["name"]} is too slow to walk — see TOO_SLOW_TO_WALK')
        spec = expanded(port['spec'])
        given = _declared(port_sources(port['name']), spec.program)
        with sps.build(spec, given) as model:
            for name, value in given.items():
                if not (isinstance(value, pl.DataFrame) and value.schema.get('value') == pl.Float64):
                    continue
                change = {name: value.with_columns(pl.col('value') * 1.25 + 0.5)}
                try:
                    reference = sps.build(spec, given | change)
                except sps.errors.SpecsolveError:
                    continue
                with reference:
                    model.update(change)
                    where = f'{port["name"]} {name}'
                    _same_tables(model._built.tables, reference._built.tables, where)
                    _same_diagnostics(model, reference, where)
                model.update({name: value})

    @pytest.mark.parametrize(
        ('entries', 'change', 'skips', 'loads'),
        [
            pytest.param({}, {'cap': [8.0, 9.0]}, True, 1, id='a bound'),
            pytest.param({}, {'demand': [5.0]}, True, 1, id='a constant'),
            pytest.param({}, {'price': [3.0, 1.0]}, True, 1, id='a cost'),
            pytest.param(
                {'constraints.meet.expression': COEFFICIENT}, {'eff': [0.5, 2.0]}, True, 1, id='a coefficient'
            ),
            pytest.param(
                {
                    'constraints.meet.expression': COEFFICIENT,
                    'constraints.each': {'dims': ['generator'], 'expression': 'p <= cap'},
                },
                {'eff': [0.0, 2.0]},
                True,
                2,
                id='a coefficient to zero before another constraint',
            ),
            pytest.param(
                {'constraints.meet.expression': 'sum(p / eff, over=generator) >= demand'},
                {'eff': [0.5, 2.0]},
                True,
                1,
                id='a divisor',
            ),
            pytest.param({'variables.p.where': 'on > 0'}, {'on': [0.0, 1.0]}, False, 2, id='a variable where'),
            pytest.param(
                {'constraints.meet.where': 'demand > 10'}, {'demand': [15.0]}, False, 2, id='a constraint where'
            ),
            pytest.param(
                {'parameters.cap.missing': 'absent'},
                {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                False,
                1,
                id='fewer coordinates',
            ),
            pytest.param({}, {'generator': UPDATE_ROLE_GENERATORS}, False, 1, id='a dimension'),
        ],
    )
    def test_new_numbers_are_read_again_on_the_old_indices_only_where_nothing_else_can_change(
        self, spliced, entries, change, skips, loads
    ):
        """Numbers that feed bounds, constants, linear coefficients and costs, at the coordinates they had, skip the build; a change that can move a column or a row builds in full."""
        spec = override(UPDATE_ROLES, **entries)
        new = {
            name: UPDATE_ROLE_DATA[name].with_columns(pl.Series('value', value))
            if name in UPDATE_ROLES['parameters'] and isinstance(value, list)
            else value
            for name, value in change.items()
        }
        with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | new) as reference:
            model.solve()
            model.update(new)
            _same_tables(model._built.tables, reference._built.tables, str(change))
            assert model.solve().objective == pytest.approx(reference.solve().objective), 'a fresh build answers alike'
            assert bool(spliced) is skips, f'the update {"skipped" if spliced else "ran"} the build'
            assert model.metrics().solver_instances == loads, (
                f'the solver was loaded {model.metrics().solver_instances} times'
            )

    def test_a_row_with_no_variable_reports_its_constant_built_or_spliced(self, spliced):
        """A build left a row with no variable out of `constant_range`, and a splice of the same row reported it."""
        with (
            sps.build(NO_VARIABLE_LEFT, _no_variable_data(1.0)) as model,
            sps.build(NO_VARIABLE_LEFT, _no_variable_data(4.0)) as reference,
        ):
            model.update({'floor': _no_variable_data(4.0)['floor']})
            assert spliced, 'the constant changed alone, so the update spliced it'
            _same_diagnostics(model, reference, 'a row with no variable')
            assert reference.diagnostics().constant_range.to_dicts() == [
                {'constraint': 'unmet', 'smallest': 4.0, 'largest': 4.0}
            ], 'the row reaches the solver, so its constant is in the range'

    def test_a_coefficient_of_a_quadratic_constraint_builds_in_full(self, spliced):
        """A quadratic row goes to a sink whole, coefficients and all, so its coefficients are not read again."""
        spec = override(UPDATE_ROLES, **{'constraints.meet.expression': 'sum(eff * p * p, over=generator) <= demand'})
        change = {'eff': UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [0.5, 2.0]))}
        with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | change) as reference:
            model.update(change)
            _same_tables(model._built.tables, reference._built.tables, 'eff on a quadratic row')
        assert not spliced, 'a quadratic row was read again on the old indices'

    @pytest.mark.parametrize(
        ('spec', 'data', 'change'),
        [
            pytest.param(
                CASES_ON_A_VARIABLE,
                {'t': [0, 1, 2, 3], 'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [True, False, True, False]})},
                {'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [False, False, True, True]})},
                id='a cases condition',
            ),
            pytest.param(
                SHIFT_BY_A_PARAMETER,
                {
                    'g': ['a', 'b'],
                    't': [0, 1, 2],
                    'lead': pl.DataFrame(
                        {'g': ['a', 'b'], 'value': [1, 1]}, schema={'g': pl.String, 'value': pl.Int64}
                    ),
                },
                {'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [0, 1]}, schema={'g': pl.String, 'value': pl.Int64})},
                id='a shift offset',
            ),
        ],
    )
    def test_a_parameter_that_picks_which_coefficients_exist_is_built_again(self, spliced, spec, data, change):
        """A `cases:` condition over variables, or a shift's named offset, decides which coefficients exist without scaling a variable."""
        with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
            model.update(change)
            _same_tables(model._built.tables, reference._built.tables, str(change))
        assert not spliced, 'a parameter that decides which coefficients exist was read again on the old indices'

    def test_as_many_coordinates_but_other_ones_build_in_full(self, spliced):
        """A `missing: absent` bound moved from generator `a` to `b` keeps its height and still moves which side is open."""
        spec = override(UPDATE_ROLES, **{'parameters.cap.missing': 'absent'})
        before = UPDATE_ROLE_DATA | {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})}
        change = {'cap': pl.DataFrame({'generator': ['b'], 'value': [8.0]})}
        with sps.build(spec, before) as model, sps.build(spec, before | change) as reference:
            model.update(change)
            _same_tables(model._built.tables, reference._built.tables, 'cap moved to b')
        assert not spliced, 'other coordinates were read again on the old indices'

    def test_a_splice_reads_nothing_for_an_entry_without_an_index(self, monkeypatch):
        """A variable or constraint that holds nothing has no share to splice, so the splice queries none of it."""
        read: list[str] = []
        terms, columns = assembly.Assembly._lhs_minus_rhs, assembly.Assembly._bounds

        def spied_terms(self, name, *args, **kwargs):
            read.append(name)
            return terms(self, name, *args, **kwargs)

        def spied_columns(self, name, *args, **kwargs):
            read.append(name)
            return columns(self, name, *args, **kwargs)

        with sps.build(IDLE, _idle_data(1.0, 5.0)) as model, sps.build(IDLE, _idle_data(0.5, 9.0)) as reference:
            monkeypatch.setattr(assembly.Assembly, '_lhs_minus_rhs', spied_terms)
            monkeypatch.setattr(assembly.Assembly, '_bounds', spied_columns)
            model.update({'floor': _idle_data(0.5, 9.0)['floor'], 'ceiling': _idle_data(0.5, 9.0)['ceiling']})
            _same_tables(model._built.tables, reference._built.tables, 'floor and ceiling')
        assert not {'idle', 'unmet'} & set(read), f'the splice read {sorted(set(read))}, which hold no index'

    @pytest.mark.parametrize('overrides', [pytest.param(v, id=k) for k, v in FLAGGED.items()])
    def test_a_flag_the_build_settled_builds_again_when_it_changes(self, overrides):
        """`on` drops from 1 to 0 at every generator, so the flag the build settled true and wrote out of its program now settles false."""
        spec = override(UPDATE_ROLES, **overrides)
        off = {'on': UPDATE_ROLE_DATA['on'].with_columns(pl.Series('value', [0.0, 0.0]))}
        with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | off) as reference:
            model.update(off)
            _same_tables(model._built.tables, reference._built.tables, 'on switched off')


def _tables(spec: Any) -> Any:
    """*model*'s solver tables, read off it built on the reach data."""
    with sps.build(spec, update_reach_sources()) as built:
        return built._built.tables


#: The three fields of the digest **no rung above can reach**: a variable's
#: type, a row's comparison and the objective's direction all come from the
#: YAML, so they are pinned one edit of the entry apart.
DECLARED = [
    pytest.param({'variables.p.domain': 'integer'}, id='a variable type'),
    pytest.param({'constraints.meet.expression': 'sum(reach * p, over=plant) == demand'}, id="a row's comparison"),
    pytest.param({'objective.sense': 'maximize'}, id='the sense'),
]


#: The counts, which no edit of an entry reaches either.
COUNTS = [pytest.param('column_count', id='the column count'), pytest.param('row_count', id='the row count')]


def _hashes(monkeypatch) -> list[int]:
    """A counter of every ask for a digest, from however many objects ask.

    A plain property in place of the `cached_property`, so one object asked
    twice counts twice. Each count below is one object asked once.
    """
    from specsolve._sinks.tables import SinkTables

    taken: list[int] = []
    real = SinkTables.structure.func
    monkeypatch.setattr(
        SinkTables,
        'structure',
        property(lambda self: (taken.append(1), real(self))[1]),
    )
    return taken


class TestWhenTheSolverIsLoadedAgain:
    """Only an update that moves a solver index loads the solver again."""

    @pytest.mark.parametrize('edited', DECLARED)
    def test_the_digest_moves_where_an_entry_moved(self, edited):
        """What a re-solve may not change, checked directly for want of a rung."""
        assert _tables(UPDATE_REACH).structure != _tables(override(UPDATE_REACH, **edited)).structure, (
            'a model a re-solve may not be pushed onto has to hash differently'
        )

    @pytest.mark.parametrize('count', COUNTS)
    def test_the_digest_reads_the_counts_that_frame_its_vectors(self, count):
        """The counts say where one hashed vector ends and the next begins."""
        tables = _tables(UPDATE_REACH)
        moved = replace(tables, **{count: getattr(tables, count) + 1})
        assert moved.structure != tables.structure, (
            f'{count} is framing, not decoration: the same bytes split elsewhere'
        )

    def test_a_solve_that_is_never_rebuilt_never_hashes_the_model(self, update_model, monkeypatch):
        """One solve, no digest — the comparison it would feed does not exist (#1608)."""
        taken = _hashes(monkeypatch)
        update_model.solve()
        assert taken == [], (
            f'a first solve has nothing to compare against, so it hashed {len(taken)} time(s) for nothing'
        )

    def test_a_rebuild_takes_the_evidence_and_the_fast_path_still_holds(self, update_model, monkeypatch):
        """One digest per solve, and the fast path still holds (#1608)."""
        taken = _hashes(monkeypatch)
        update_model.solve()
        update_model.update(
            {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 40.0]})}
        ).solve()
        assert update_model.metrics().solver_instances == 1, 'a pushable update still takes the fast path'
        assert len(taken) == 2, (
            f'two solves take two digests — the outgoing model at the rebuild and the incoming one at the '
            f'comparison — and not {len(taken)}'
        )

        update_model.update(
            {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [11.0, 21.0, 31.0, 41.0]})}
        ).solve()
        assert update_model.metrics().solver_instances == 1, 'and again'
        assert len(taken) == 3, f'each further solve adds one, not two: {len(taken)} after three solves'

    def test_solving_the_same_model_twice_keeps_it_without_a_rebuild_between(self, update_model, monkeypatch):
        """A second solve of an *unchanged* model still takes the fast path (#1608)."""
        taken = _hashes(monkeypatch)
        update_model.solve()
        update_model.solve()
        assert update_model.metrics().solver_instances == 1, 'and keeping it means not loading it twice'
        assert len(taken) == 2, f'the outgoing model and the incoming one, as ever, not {len(taken)}'

    def test_a_rebuild_leaves_the_held_solver_pinning_none_of_the_old_model(self, update_model):
        """What outlives a build is the digest, never the rows a new `load` replaces (#1608)."""
        update_model.solve()
        released = weakref.ref(update_model._built.tables.rows)
        update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [12.0, 22.0, 32.0, 42.0]})})
        gc.collect()
        assert released() is None, "the rebuilt-over model's rows are still reachable, so the solver kept a whole model"

    def test_a_cost_falling_to_zero_shrinks_the_objective_and_keeps_the_solver(self):
        """The objective table may change height across an update, and the solver is not loaded again for it."""
        given = update_reach_sources()
        with sps.build(UPDATE_REACH, given) as model:
            model.solve()
            before = model._built.tables.obj.height
            assert model.metrics().solver_instances == 1, 'the first solve has nothing loaded to keep'

            zeroed = pl.DataFrame({'plant': UPDATE_PLANTS, 'value': [0.0, 2.0, 3.0, 4.0]})
            updated = model.update({'cost': zeroed}).solve()

            assert model._built.tables.obj.height == before - 1, 'the zero cost should have left the objective table'
            assert model.metrics().solver_instances == 1, 'a cost is pushed, so a cost falling to zero may not reload'

        with sps.build(UPDATE_REACH, {**given, 'cost': zeroed}) as fresh:
            assert updated.objective == fresh.solve().objective, (
                'the pushed cost vector disagrees with the one a cold build hands over'
            )

    def test_a_coefficient_changed_by_one_part_in_a_billion_reaches_the_loaded_solver(self) -> None:
        """Only a last-bit difference stays as loaded; a change the data made, however small, reaches the solver."""
        spec = {
            'dimensions': {'i': {'dtype': 'int'}},
            'parameters': {'cost': {'dims': ['i']}},
            'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}}},
            'constraints': {'budget': {'dims': [], 'expression': 'sum(cost * x) <= 10'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        cost = pl.DataFrame({'i': [0, 1, 2], 'value': [3.0, 4.0, 5.0]})
        with sps.build(spec, {'i': [0, 1, 2], 'cost': cost}) as model:
            model.solve()
            changed = cost.with_columns(pl.col('value') * (1 + 1e-9))
            model.update({'cost': changed}).solve()
            held = sorted(model._solver.handle.getLp().a_matrix_.value_)
            assert held == changed['value'].to_list(), 'a coefficient changed by 1e-9 relative did not reach the solver'
            assert model.metrics().solver_instances == 1, 'the coefficient was taken in place, not loaded again'


class TestAPushThatRaises:
    def test_a_push_that_stops_part_way_drops_the_solver(self, monkeypatch, solver_name):
        """A push that raised after one coefficient left the loaded solver with a stale copy, so the change undone pushed nothing."""
        member = SOLVERS[solver_name]
        push = member._push

        def stop_after_one(self, tables, rows, cols, values):
            push(self, tables, rows[:1], cols[:1], values[:1])
            raise KeyboardInterrupt

        with (
            sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model,
            sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as reference,
        ):
            model.solve(solver_name=solver_name)
            doubled = UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [2.0, 2.0]))
            with monkeypatch.context() as patched:
                patched.setattr(member, '_push', stop_after_one)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'eff': doubled}).solve(solver_name=solver_name)
            got = model.update({'eff': UPDATE_ROLE_DATA['eff']}).solve(solver_name=solver_name).objective
            assert got == pytest.approx(reference.solve(solver_name=solver_name).objective), (
                'a fresh build answers alike'
            )

    def test_a_push_that_raises_closes_the_solver_it_drops(self, monkeypatch, solver_name):
        """A solver whose push raised is closed, not left for the finalizer with its licence and its memory."""
        member = SOLVERS[solver_name]
        close, closed = member.close, []

        def interrupted(self, tables, rows, cols, values):
            raise KeyboardInterrupt

        def counted(self):
            closed.append(self)
            close(self)

        with sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model:
            model.solve(solver_name=solver_name)
            doubled = UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [2.0, 2.0]))
            with monkeypatch.context() as patched:
                patched.setattr(member, '_push', interrupted)
                patched.setattr(member, 'close', counted)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'eff': doubled}).solve(solver_name=solver_name)
            assert len(closed) == 1, 'the solver the push stopped on was closed once'


class TestWhatAnUpdateReadsAgain:
    @pytest.mark.parametrize(
        ('change', 'checked'),
        [
            pytest.param(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})},
                {'load'},
                id='a parameter alone',
            ),
            pytest.param({'snapshot': UPDATE_SNAPSHOTS}, {'load'}, id='a dimension and the parameter over it'),
            pytest.param(
                {'generator': UPDATE_GENERATORS}, {'p_max', 'cost'}, id='a dimension and the parameters over it'
            ),
        ],
    )
    @pytest.mark.parametrize(
        ('held', 'check'),
        [
            pytest.param(_sources, 'checked_parameter', id='shape'),
            pytest.param(_encoding, '_refuse_unknown_or_repeated_coordinates', id='content'),
        ],
    )
    def test_an_update_checks_again_only_the_parameters_it_can_change(
        self, update_model, monkeypatch, change, checked, held, check
    ):
        """A parameter whose own source and whose dimensions' labels an update leaves alone is neither shaped nor checked again."""
        real = getattr(held, check)
        seen: list[str] = []

        def spy(name, *args, **kwargs):
            seen.append(name)
            return real(name, *args, **kwargs)

        monkeypatch.setattr(held, check, spy)
        update_model.update(change)
        assert set(seen) == checked, f'the update checked {sorted(seen)} again'

    def test_an_update_of_a_constant_reads_no_coefficient_again(self, update_model, monkeypatch):
        """A parameter that scales no variable changes no coefficient, so the constraint that reads it hands over no linear term."""
        real = assembly.Assembly._linear_query
        handed: list[int] = []

        def spy(self, placement, linear):
            handed.append(len(linear))
            return real(self, placement, linear)

        monkeypatch.setattr(assembly.Assembly, '_linear_query', spy)
        update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})})
        assert handed == [0], '`balance` reads `load` in its constant alone, and was handed no linear term'

    def test_an_update_interrupted_while_choosing_what_to_keep_reads_every_source_again(
        self, update_model, dispatch_yaml, monkeypatch
    ):
        """An update stopped after its `load` joined the sources leaves no build to keep from, so the next reads that `load`."""
        load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 40.0]})
        cost = pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 60.0]})
        tidy = _api.tidy_sources

        def interrupted(*args):
            monkeypatch.setattr(_api, 'tidy_sources', tidy)
            raise KeyboardInterrupt

        monkeypatch.setattr(_api, 'tidy_sources', interrupted)
        with pytest.raises(KeyboardInterrupt):
            update_model.update({'load': load})
        update_model.update({'cost': cost})
        given = update_sources() | UPDATE_COORDINATES | {'load': load, 'cost': cost}
        with sps.build(dispatch_yaml, given) as fresh:
            expected = fresh.solve().objective
        assert update_model.solve().objective == pytest.approx(expected), (
            'the load given last, not the one built before it'
        )
