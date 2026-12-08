"""The sinks, from the inside, a topic to a class: what a sink holds, writes, declares and refuses."""

from __future__ import annotations

import gc
import re
import weakref
from functools import partial
from typing import Any, get_args

import numpy as np
import polars as pl
import pytest
from mathspec import program

import specsolve as sps
from specsolve import _sinks as sinks
from specsolve._sinks import SOLVERS, WRITERS, lp_file, mps_file
from specsolve._sinks.capabilities import ALL_CAPABILITIES, Capabilities
from specsolve._sinks.highs import Highs
from specsolve._sinks.lp_file import _signed
from specsolve._sinks.text import number
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.conftest import override, scaled_dispatch
from tests.differential import differential
from tests.models import (
    COMMITMENT_YAML,
    INFEASIBLE_SUBSYSTEM_SHORT,
    INFEASIBLE_SUBSYSTEM_SOURCES,
    LP,
    MPS_TEXT_COMMITMENT,
    MPS_TEXT_COMMITMENT_DATA,
    REDUCED_COST_CASES,
    REDUCED_COST_ONLY,
    REDUCED_COST_RTOL,
    REDUCED_COST_SOURCES,
    SINK_REFUSAL_INTEGRAL,
    SINK_REFUSAL_PLAIN,
    SINK_REFUSAL_SOURCES,
    SINK_REFUSAL_WITH_A_SET,
    lp_text_bits,
    reduced_cost_spec,
    sink_refusal_of,
)

# --- highs sink ---


class TestTheCoefficientsHighsKeepsAndDrops:
    @pytest.mark.parametrize(
        ('constraints', 'objective', 'held'),
        [
            pytest.param(
                {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
                'x',
                lambda model: model.lp_.a_matrix_.value_,
                id='constraint',
            ),
            pytest.param({}, 'a * x * x - x', lambda model: model.hessian_.value_, id='quadratic-objective'),
        ],
    )
    def test_highs_holds_a_coefficient_below_its_default(self, constraints, objective, held):
        """A square term is loaded as ``2a``, 1e-9, which the default cut drops too."""
        spec = {
            'parameters': {'a': {'dims': []}},
            'variables': {'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': constraints,
            'objective': {'sense': 'minimize', 'expression': objective},
        }
        with sps.build(spec, {'a': pl.DataFrame({'value': [5e-10]})}) as model, Highs(model._built.tables) as solver:
            assert len(held(solver.handle.getModel())) == 1, 'the 5e-10 coefficient is in the loaded model'

    def test_a_coefficient_of_exactly_zero_is_not_counted(self):
        """The engine leaves a zero out before any sink, so only a direct call reaches the zero the check passes over."""
        import highspy

        from specsolve._sinks.highs import _SMALLEST_MATRIX_VALUE, _warn_dropped

        h = highspy.Highs()
        h.setOptionValue('small_matrix_value', _SMALLEST_MATRIX_VALUE)
        coefficients = pl.Series([0.0, 5e-13, 1.0])
        with pytest.warns(
            SpecsolveWarning,
            match=re.escape('drops 1 constraint coefficient(s) with an absolute value in [5e-13, 5e-13]'),
        ):
            _warn_dropped(h, coefficients, coefficients, 'constraint')


# --- infeasible subsystem ---


def _solved_then(then: str, model: Any) -> None:
    """Solve, then leave the model with nothing to explain: updated, closed, or after a solve that raised."""
    model.solve()
    if then == 'updated':
        model.update({'demand': INFEASIBLE_SUBSYSTEM_SOURCES['demand']})
    elif then == 'closed':
        model.close()
    elif then == 'raised':

        def broken(self: Highs, tables: object) -> None:
            raise RuntimeError('the run broke')

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Highs, '_solve', broken)
            with pytest.raises(RuntimeError, match='the run broke'):
                model.solve(start=None)


def _solved_feasible(model: Any) -> None:
    model.update({'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [60.0, 120.0]})})
    assert model.solve().termination_condition == 'optimal'


class _StoppedShort:
    """A gurobi model whose IIS search a limit stopped: ``IISMinimal`` reads *minimal*, or nothing where ``None``."""

    def __init__(self, held: Any, minimal: int | None) -> None:
        self._held, self._minimal = held, minimal

    def __getattr__(self, name: str) -> Any:
        if name != 'IISMinimal':
            return getattr(self._held, name)
        if self._minimal is None:
            raise AttributeError("Unable to retrieve attribute 'IISMinimal'")
        return self._minimal


def _gurobi_stopped_short(minimal: int | None, model: Any) -> None:
    """A time limit can stop ``computeIIS`` early, which no small model does reliably, so one is stood in for."""
    if not SOLVERS['gurobi'].is_available():
        pytest.skip('gurobi is not installed here')
    model.solve('gurobi')
    model._solver._m = _StoppedShort(model._solver._m, minimal)


UNSOLVED = 'not been solved since it was built, updated or closed'


class TestWhereThereIsNoSubsystemToRead:
    @pytest.mark.parametrize(
        ('since', 'refusal'),
        [
            pytest.param(lambda model: None, UNSOLVED, id='never-solved'),
            pytest.param(partial(_solved_then, 'updated'), UNSOLVED, id='updated'),
            pytest.param(partial(_solved_then, 'closed'), UNSOLVED, id='closed'),
            pytest.param(partial(_solved_then, 'raised'), UNSOLVED, id='a-solve-that-raised'),
            pytest.param(_solved_feasible, "terminated 'optimal'", id='feasible'),
            pytest.param(partial(_gurobi_stopped_short, 0), 'found no subsystem', id='gurobi-not-minimal'),
            pytest.param(partial(_gurobi_stopped_short, None), 'found no subsystem', id='gurobi-nothing-readable'),
        ],
    )
    def test_a_model_with_nothing_to_explain_is_refused(self, since: Any, refusal: str) -> None:
        model = sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES)
        since(model)
        with pytest.raises(SpecsolveError, match=refusal):
            model.infeasible_subsystem()
        model.close()


# --- lp and mps text ---


class TestWhatTheTextWritersWrite:
    @pytest.mark.parametrize(
        'value',
        [
            0.1,
            1 / 3,
            2 / 3,
            0.3,
            1e-17,
            1.7976931348623157e308,
            2.2250738585072014e-308,
            5e-324,
            123456789.12345679,
            1e20,
            -0.0,
            0.0,
        ],
        ids=repr,
    )
    def test_every_number_round_trips(self, value: float) -> None:
        """``number`` writes bounds and constants bit for bit; ``_signed`` writes a coefficient with exactly one sign."""
        table = pl.DataFrame({'v': [value]}, schema={'v': pl.Float64})
        plain = table.select(number(pl.col('v'))).item()
        signed = table.select(pl.concat_str(*_signed(pl.col('v')))).item()
        assert lp_text_bits(float(plain)) == lp_text_bits(value), 'an extreme that became inf or 0 differs in bits'
        assert signed[0] in '+-', f'coefficient {signed!r} carries no explicit sign'
        assert signed[:2] != '+-', f'coefficient {signed!r} carries two signs'
        assert float(signed) == value, '-0.0 == 0.0, so -0.0 round-trips on magnitude alone'
        if value == 0.0:
            assert signed == '+0.0', '-0.0 satisfies >= 0, so it is written once, as +0.0'

    @pytest.mark.parametrize(
        ('writer', 'budget', 'inputs'),
        [
            pytest.param(lp_file, 3, scaled_dispatch(n_generators=5, n_snapshots=40), id='lp-budget-3'),
            *(
                pytest.param(mps_file, n, (MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA), id=f'mps-budget-{n}')
                for n in (1, 3, 10, 2_000_000)
            ),
        ],
    )
    def test_chunking_a_section_leaves_the_bytes_alone(self, writer, budget, inputs, tmp_path, monkeypatch) -> None:
        """The chunk width bounds the writer's peak, and is a memory knob and nothing else."""
        suffix = '.lp' if writer is lp_file else '.mps'
        sps.write(*inputs, tmp_path / f'one{suffix}')
        monkeypatch.setattr(writer, 'EMIT_BUDGET', budget)
        sps.write(*inputs, tmp_path / f'many{suffix}')
        assert (tmp_path / f'one{suffix}').read_bytes() == (tmp_path / f'many{suffix}').read_bytes(), (
            f'a budget of {budget} moved the bytes'
        )


# --- milp ---


class TestAUnitCommitmentOnBothLanes:
    def test_integrality_lands_on_the_whole_column_index_from_an_enum_of_every_domain(self, commitment_inputs):
        """Integrality is applied by column index, and ``cols.vtype`` is an Enum over ``program.VariableDomain``."""
        with differential(COMMITMENT_YAML, commitment_inputs) as run:
            tables = run.relational._built.tables
            with Highs(tables, None) as sink:
                loaded = sink.run(tables)
            assert loaded.status.is_ok
            assert loaded.objective == pytest.approx(run.oracle, rel=1e-9), 'a shifted integrality moves the optimum'
            u = run.relational._built.variables['u'].share(loaded.primal).to_numpy()
            assert set(np.round(u)) <= {0.0, 1.0}, 'integrality landed on the wrong columns'

            vtype = tables.cols.schema['vtype']
            assert isinstance(vtype, pl.Enum), f'vtype is {vtype}, so it stores a word per column'
            assert set(vtype.categories.to_list()) == set(get_args(program.VariableDomain)), 'a domain is missing'
            assert set(tables.cols['vtype'].unique().to_list()) == {'continuous', 'binary'}, 'both survive the stack'


# --- reduced cost ---


def native(solver_name: str, handle: Any) -> list[float]:
    """The loaded solver's own reduced costs, in column order."""
    if solver_name == 'highs':
        return list(handle.getSolution().col_dual)
    if solver_name == 'gurobi':
        return handle.getAttr('RC', handle.getVars())
    return list(handle.getRedCosts())


class TestWhatAReducedCostIs:
    @pytest.mark.parametrize(
        ('sense', 'balance', 'objective'),
        [
            *(pytest.param(*case.values, 'sum(price * p, over=g)', id=case.id) for case in REDUCED_COST_CASES),
            pytest.param('minimize', 'sum(p, over=g) == total', 'sum(price * p * p, over=g)', id='quadratic-min'),
            pytest.param('maximize', 'sum(p, over=g) == total', 'sum(-price * p * p, over=g)', id='quadratic-max'),
        ],
    )
    def test_the_reduced_cost_agrees_with_the_solvers_own(self, solver_name, sense, balance, objective) -> None:
        """Every sink's native reduced costs carry the convention, a square contributing its gradient at the primal."""
        if '* p * p' in objective and 'quadratic_objective' not in SOLVERS[solver_name].capabilities.supports:
            pytest.skip(f'{solver_name} takes no quadratic objective')
        with (
            sps.build(reduced_cost_spec(sense, balance, objective), REDUCED_COST_SOURCES) as model,
            model.solve(solver_name, outputs=REDUCED_COST_ONLY) as answer,
        ):
            computed = answer.reduced_cost('p')['value'].to_list()
            own = native(solver_name, model._solver.handle)
        assert computed == pytest.approx(own, abs=REDUCED_COST_RTOL), f"{solver_name}'s own reduced costs agree"
        assert computed[2] != pytest.approx(0.0, abs=REDUCED_COST_RTOL), 'c sits at its floor, so its bound has a price'


# --- sink capabilities ---

HIGHS_SHAPED = Capabilities(
    supports=frozenset({'integrality', 'quadratic_objective'}),
    excludes=(frozenset({'quadratic_objective', 'integrality'}),),
)
PAIR = frozenset({'quadratic_objective', 'integrality'})


class TestWhatADescriptorAnswers:
    @pytest.mark.parametrize(
        ('capabilities', 'asked', 'required', 'answer'),
        [
            pytest.param(HIGHS_SHAPED, 'missing', ['sos', 'quadratic_objective'], ['sos'], id='missing-what-is-absent'),
            pytest.param(HIGHS_SHAPED, 'missing', ['quadratic_constraint'], ['quadratic_constraint'], id='left-out'),
            pytest.param(
                Capabilities(supports=frozenset()),
                'missing',
                ['quadratic_constraint', 'nonconvex_quadratic_objective'],
                ['nonconvex_quadratic_objective', 'quadratic_constraint'],
                id='missing-in-vocabulary-order-not-the-callers',
            ),
            pytest.param(HIGHS_SHAPED, 'excluded', ['quadratic_objective'], None, id='half-a-pair'),
            pytest.param(HIGHS_SHAPED, 'excluded', ['integrality'], None, id='the-other-half'),
            pytest.param(HIGHS_SHAPED, 'excluded', ['quadratic_objective', 'integrality'], PAIR, id='the-whole-pair'),
            pytest.param(
                HIGHS_SHAPED, 'excluded', ['quadratic_objective', 'integrality', 'sos'], PAIR, id='inside-a-larger-one'
            ),
            pytest.param(HIGHS_SHAPED, 'excluded', [], None, id='nothing-required'),
            pytest.param(
                Capabilities(supports=frozenset({'integrality'})),
                'excluded',
                list(ALL_CAPABILITIES),
                None,
                id='no-exclusion-declared',
            ),
        ],
    )
    def test_what_a_descriptor_answers(self, capabilities, asked, required, answer):
        """A descriptor lists only what a sink can do, and an exclusion fires only on the whole combination."""
        assert getattr(capabilities, asked)(required) == answer


# --- sink refusal ---

WITH_A_QUADRATIC_ROW = override(SINK_REFUSAL_PLAIN, **{'constraints.ball': {'dims': ['g'], 'expression': 'p * p <= 9'}})
FREE = SINK_REFUSAL_SOURCES | {'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 0.0]})}


class TestWhichSinkRefusesTheBuiltModel:
    @pytest.mark.parametrize(
        ('spec', 'refusing'),
        [
            pytest.param(SINK_REFUSAL_PLAIN, set(), id='a-plain-lp'),
            pytest.param(SINK_REFUSAL_WITH_A_SET, {'highs'}, id='a-set'),
            pytest.param(
                override(SINK_REFUSAL_PLAIN, **{'objective.expression': 'sum(p * p, over=g)'}),
                {'xpress', '.mps'},
                id='a-quadratic-objective',
            ),
            pytest.param(WITH_A_QUADRATIC_ROW, {'highs', 'xpress', '.mps'}, id='a-quadratic-row'),
        ],
    )
    def test_each_shipped_sink_is_named_for_what_it_lacks(self, spec, refusing):
        """Nothing rewrites for HiGHS's missing sets; xpress is handed no Hessian, and MPS has no section for one."""
        taken_nowhere = {name for name in (*SOLVERS, *WRITERS) if sink_refusal_of(spec, name) is not None}
        assert taken_nowhere == refusing, f'exactly {sorted(refusing)} turn the built model away'

    @pytest.mark.parametrize(
        ('spec', 'sources'),
        [
            pytest.param(
                override(
                    SINK_REFUSAL_INTEGRAL,
                    **{'objective.expression': 'sum(p * cost, over=g) + sum(p * p * cost, over=g)'},
                ),
                FREE,
                id='a-square-the-data-prices-at-zero-beside-integrality',
            ),
            pytest.param(
                override(
                    SINK_REFUSAL_PLAIN, **{'constraints.ball': {'dims': ['g'], 'expression': 'p * p * cost <= 9'}}
                ),
                FREE,
                id='a-quadratic-row-whose-squares-are-all-zero',
            ),
            pytest.param(
                override(
                    SINK_REFUSAL_INTEGRAL,
                    **{
                        'variables.p.domain': 'continuous',
                        'variables.n': {
                            'dims': ['g'],
                            'domain': 'integer',
                            'where': 'cost > 100',
                            'bounds': {'lower': 0},
                        },
                        'objective.expression': 'sum(p * cost, over=g) + sum(p * p, over=g)',
                    },
                ),
                SINK_REFUSAL_SOURCES,
                id='an-integer-variable-no-column-is-built-for-beside-a-square',
            ),
            pytest.param(
                override(
                    SINK_REFUSAL_PLAIN,
                    **{
                        'variables.s': {'dims': ['g'], 'where': 'cost > 100', 'bounds': {'lower': 0, 'upper': 1}},
                        'sos': {'pick': {'variable': 's', 'along': 'g', 'type': 1}},
                    },
                ),
                SINK_REFUSAL_SOURCES,
                id='a-set-on-a-variable-no-column-is-built-for',
            ),
        ],
    )
    def test_what_the_file_declares_and_the_data_never_builds_asks_highs_for_nothing(self, spec, sources):
        """Each case declares a construct HiGHS refuses over data that builds none of it, and HiGHS solves the LP."""
        assert sink_refusal_of(spec, 'highs', sources) is None, 'the built model asks for nothing highs lacks'
        with sps.solve(spec, dict(sources)) as result:
            assert result.is_ok

    @pytest.mark.parametrize(
        ('spec', 'sink', 'verb'),
        [
            pytest.param(SINK_REFUSAL_WITH_A_SET, 'highs', 'solve', id='solve'),
            pytest.param(WITH_A_QUADRATIC_ROW, '.mps', 'write', id='write'),
        ],
    )
    def test_check_refuses_exactly_what_the_verb_refuses(self, spec, sink, verb, tmp_path):
        """One path, one message: a CI job that checks instead of solving learns the same thing."""
        with sps.build(spec, dict(SINK_REFUSAL_SOURCES)) as model:
            with pytest.raises(SpecsolveError) as checked:
                model.check_sink(sink)
            with pytest.raises(SpecsolveError) as acted:
                model.solve(sink) if verb == 'solve' else model.write(tmp_path / f'm{sink}')
        assert str(checked.value) == str(acted.value)


class TestHowARefusalNamesTheSinks:
    def test_a_sink_is_named_as_the_table_names_it(self):
        """An unknown sink is refused with every sink there is, and ``.LP`` is ``.lp`` however the path spelled it."""
        with (
            sps.build(SINK_REFUSAL_PLAIN, dict(SINK_REFUSAL_SOURCES)) as model,
            pytest.raises(SpecsolveError, match='unknown sink') as refused,
        ):
            model.check_sink('cplex')
        assert re.search(r'\.lp, \.mps, gurobi, highs, xpress', str(refused.value)), 'every sink there is is listed'
        assert sinks.sink_capabilities('.LP') is sinks.sink_capabilities('.lp')

    @pytest.mark.parametrize(
        ('capabilities', 'spec', 'said', 'unsaid'),
        [
            pytest.param(
                Capabilities(supports=frozenset()),
                SINK_REFUSAL_WITH_A_SET,
                ["'stub'", 'special-ordered sets', 'gurobi', '.lp'],
                'highs',
                id='a-sink-that-takes-nothing-names-the-ones-that-do',
            ),
            pytest.param(
                Capabilities(supports=frozenset({'integrality', 'sos'}), excludes=(frozenset({'sos', 'integrality'}),)),
                SINK_REFUSAL_INTEGRAL | {'sos': SINK_REFUSAL_WITH_A_SET['sos']},
                ['separately and refuses them together', 'binary or integer variables', 'special-ordered sets'],
                None,
                id='a-sink-excluding-a-pair-says-so-rather-than-denying-the-half',
            ),
        ],
    )
    def test_a_refusal_names_the_sink_the_construct_and_the_sinks_that_take_it(
        self, capabilities, spec, said, unsaid, monkeypatch
    ):
        """The refusal path itself, which no shipped sink reaches, through a stub."""

        class Stub:
            pass

        Stub.capabilities = capabilities
        monkeypatch.setitem(SOLVERS, 'stub', Stub)
        with sps.build(spec, dict(SINK_REFUSAL_SOURCES)) as model:
            message = sinks.refusal(model._built.tables, 'stub')
        assert message is not None
        assert all(word in message for word in said), f'the refusal says each of {said}: {message}'
        assert unsaid is None or unsaid not in message, f'{unsaid} takes no set, so it is not offered'

    @pytest.mark.parametrize('name', sorted(SOLVERS))
    def test_a_solver_whose_package_is_missing_says_what_to_install(self, name: str, monkeypatch) -> None:
        """The table answers without the package, and a solve is told what to do before a model is handed over."""
        monkeypatch.setattr(SOLVERS[name], 'requires', ('a_package_nothing_installs',))
        assert not SOLVERS[name].is_available(), 'a package that is not installed makes the solver unavailable'
        assert (sink_refusal_of(SINK_REFUSAL_WITH_A_SET, name) is None) is (name != 'highs'), 'the table still answers'
        what_to_do = {
            'highs': 'highspy ships with specsolve, so a build without it is broken',
            'gurobi': 'pip install "specsolve[gurobi]"',
            'xpress': 'pip install "specsolve[xpress]"',
        }[name]
        with pytest.raises(ModuleNotFoundError, match=re.escape(what_to_do)):
            sps.solve(*LP.inputs, solver_name=name)


# --- solver release ---


class TestWhatEverySolverPromisesAboutRelease:
    def test_close_and_a_dropped_holder_each_release_the_model(self, solver_name: str) -> None:
        """``close()`` is the release, leaving a ``with``, and it is idempotent; a holder dropped without it releases too."""
        with sps.build(*LP.inputs) as model:
            tables = model._built.tables
        with SOLVERS[solver_name](tables) as solver:
            assert solver.handle is not None, 'a loaded solver exposes the native object it holds'
        assert solver.handle is None, 'after close the handle is gone from the holder'
        solver.close()

        dropped = SOLVERS[solver_name](tables)
        reference = weakref.ref(dropped.handle)
        del dropped
        gc.collect()
        assert reference() is None, f'{solver_name}: the native model outlived the holder that was dropped'
