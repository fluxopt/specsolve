"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from typing import Any

import polars as pl
import pytest

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._sinks import SOLVERS
from specsolve._sources import attachable
from tests.conftest import (
    UPDATE_COORDINATES,
    UPDATE_GENERATORS,
    UPDATE_SNAPSHOTS,
    expanded,
    override,
    port_sources,
    update_sources,
)
from tests.models import UPDATE_PER_ROW, UPDATE_PLANTS, UPDATE_REACH, UPDATE_ROLE_DATA, update_reach_sources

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
    return {name: value for name, value in given.items() if name in attachable(program)}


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


def _laid_out_alike(got: pl.DataFrame, want: pl.DataFrame, *, values: bool, where: str) -> None:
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
                            _laid_out_alike(
                                got.primal(name),
                                reference.primal(name),
                                values=wanted is not None and unique,
                                where=f'{where} {name}',
                            )
                        for name in wanted or {}:
                            exact = name not in NONUNIQUE_PRICES.get(port['name'], set())
                            _laid_out_alike(got.dual(name), wanted[name], values=exact, where=f'{where} {name} price')

                if not step:
                    assert model.metrics().solver_instances == 1, (
                        'the same numbers updated have to hash alike, or no driver ever takes the fast path'
                    )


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
        """What outlives a build is the digest, never the tables it was read from (#1608)."""
        update_model.solve()
        released = weakref.ref(update_model._built.tables.matrix)
        update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [12.0, 22.0, 32.0, 42.0]})})
        gc.collect()
        assert released() is None, (
            "the rebuilt-over model's matrix is still reachable, so the solver kept a whole model"
        )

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
        """A push that raised after one coefficient left the solver held with a stale copy, so the change undone pushed nothing."""
        member = SOLVERS[solver_name]
        change = member._change_coefficients

        def stop_after_one(self, rows, cols, values):
            change(self, rows[:1], cols[:1], values[:1])
            raise KeyboardInterrupt

        with (
            sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model,
            sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as reference,
        ):
            model.solve(solver_name)
            doubled = UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [2.0, 2.0]))
            with monkeypatch.context() as patched:
                patched.setattr(member, '_change_coefficients', stop_after_one)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'eff': doubled}).solve(solver_name)
            got = model.update({'eff': UPDATE_ROLE_DATA['eff']}).solve(solver_name).objective
            assert got == pytest.approx(reference.solve(solver_name).objective), 'a fresh build answers alike'

    def test_a_push_that_raises_closes_the_solver_it_drops(self, monkeypatch, solver_name):
        """A solver whose push raised is closed, not left for the finalizer with its licence and its memory."""
        member = SOLVERS[solver_name]
        close, closed = member.close, []

        def interrupted(self, rows, cols, values):
            raise KeyboardInterrupt

        def counted(self):
            closed.append(self)
            close(self)

        with sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model:
            model.solve(solver_name)
            doubled = UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [2.0, 2.0]))
            with monkeypatch.context() as patched:
                patched.setattr(member, '_change_coefficients', interrupted)
                patched.setattr(member, 'close', counted)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'eff': doubled}).solve(solver_name)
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

    def test_an_update_interrupted_while_choosing_what_to_keep_reads_every_source_again(
        self, update_model, dispatch_yaml, monkeypatch
    ):
        """An update stopped after its `load` joined the sources leaves no build to keep from, so the next reads that `load`."""
        load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 40.0]})
        cost = pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 60.0]})
        choose = _api._unchanged

        def interrupted(*args):
            monkeypatch.setattr(_api, '_unchanged', choose)
            raise KeyboardInterrupt

        monkeypatch.setattr(_api, '_unchanged', interrupted)
        with pytest.raises(KeyboardInterrupt):
            update_model.update({'load': load})
        update_model.update({'cost': cost})
        given = update_sources() | UPDATE_COORDINATES | {'load': load, 'cost': cost}
        with sps.build(dispatch_yaml, given) as fresh:
            expected = fresh.solve().objective
        assert update_model.solve().objective == pytest.approx(expected), (
            'the load given last, not the one built before it'
        )
