"""The sinks, from the inside, a topic to a class: what a sink holds, writes, declares and refuses."""

from __future__ import annotations

import gc
import re
import weakref
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
import pytest
from mathspec import override, program

import specsolve as sps
from specsolve import _sinks as sinks
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS, WRITERS, writers
from specsolve._sinks.capabilities import CAPABILITIES, Capabilities, Capability, Refusal
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import TimedLibrary
from specsolve._sinks.tables import ranges
from specsolve._sinks.writers import NUMBERED, _term, number
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.differential import differential
from tests.helpers import named_spec
from tests.models import (
    COMMITMENT_YAML,
    DISPATCH_YAML,
    INFEASIBLE_SUBSYSTEM_SHORT,
    INFEASIBLE_SUBSYSTEM_SOURCES,
    LP,
    MPS_TEXT_COMMITMENT,
    MPS_TEXT_COMMITMENT_DATA,
    ONE_COEFFICIENT_ROW,
    ONE_COEFFICIENT_SQUARE,
    REDUCED_COST_CASES,
    REDUCED_COST_ONLY,
    REDUCED_COST_RTOL,
    REDUCED_COST_SOURCES,
    SINK_REFUSAL_SOURCES,
    SINK_REFUSAL_WITH_A_SET,
    commitment_inputs,
    dispatch_table_inputs,
    lp_text_bits,
    reduced_cost_spec,
    scaled_dispatch,
)

if TYPE_CHECKING:
    from pathlib import Path


SINK_REFUSAL_PLAIN = named_spec('sink_refusal_plain')

#: The same model with an integer decision.
SINK_REFUSAL_INTEGRAL = named_spec('sink_refusal_plain', {'variables': {'p': {'domain': 'integer'}}})


def sink_refusal_of(spec, sink: str, sources=SINK_REFUSAL_SOURCES) -> str | None:
    """What `Model.check_sink` says of *sink*, or ``None`` where it takes the build."""
    with sps.build(spec, dict(sources)) as model:
        try:
            model.check_sink(sink)
        except SpecsolveError as refused:
            return str(refused)
    return None


# --- highs sink ---


# --- infeasible subsystem ---


def _solved_then_updated(model: Any) -> None:
    model.solve()
    model.update({'demand': INFEASIBLE_SUBSYSTEM_SOURCES['demand']})


def _solved_then_closed(model: Any) -> None:
    model.solve()
    model.close()


def _solved_then_broken(model: Any) -> None:
    """A second solve from nothing whose run raises: the solver no longer holds what the first solved."""

    def broken(self: Highs, tables: object) -> None:
        raise RuntimeError('the run broke')

    model.solve()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Highs, '_solve', broken)
        with pytest.raises(RuntimeError, match='the run broke'):
            model.solve(start=None)


#: What every refusal for want of a solve to explain says.
UNSOLVED = 'not been solved since it was built, updated or closed'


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
    model.solve(solver_name='gurobi')
    model._solver.handle = _StoppedShort(model._solver.handle, minimal)


# --- lp and mps text ---


#: Doubles that break naive formatters: repeating binary fractions, the
#: extremes of the exponent range, a denormal, and the signed zeros.
AWKWARD = [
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
]


# --- milp ---


@pytest.fixture
def commitment_run():
    """The commitment model solved through both lanes, engine still open."""
    data = commitment_inputs()
    with differential(COMMITMENT_YAML, data) as run:
        yield run


# --- reduced cost ---


def _native_reduced_costs(solver_name: str, handle: Any) -> list[float]:
    """The loaded solver's own reduced costs, in column order."""
    if solver_name == 'highs':
        return list(handle.getSolution().col_dual)
    if solver_name == 'gurobi':
        return handle.getAttr('RC', handle.getVars())
    return list(handle.getRedCosts())


# --- a solver this environment cannot run ---


# --- sink capabilities and refusal ---

WITH_A_QUADRATIC_ROW = override(
    SINK_REFUSAL_PLAIN, [{'constraints': {'ball': {'dims': ['g'], 'expression': 'p * p <= 9'}}}]
)
SQUARED_BESIDE_INTEGRALITY = override(SINK_REFUSAL_INTEGRAL, [{'objective': {'expression': 'sum(p * p, over=g)'}}])


EMPTY = Capabilities(supports=frozenset({}))

HIGHS_SHAPED = Capabilities(
    supports=frozenset({'integrality', 'quadratic_objective'}),
    excludes=(frozenset({'quadratic_objective', 'integrality'}),),
)


def _refused_by(capabilities, needed, monkeypatch):
    """What a sink declaring *capabilities* refuses of *needed*, through a stub registered as one."""

    class Stub:
        pass

    Stub.capabilities = capabilities
    monkeypatch.setitem(SOLVERS, 'stub', Stub)
    return sinks._refused('stub', frozenset(needed))


def _sink_refusal_tables(spec, sources=SINK_REFUSAL_SOURCES):
    """The built model a capability question is asked of, as a stub sink is asked it."""
    with sps.build(spec, dict(sources)) as model:
        return model._built.tables


# --- solver release and status ---


class TestContract:
    class TestWhereThereIsNoSubsystemToRead:
        @pytest.mark.parametrize(
            ('since', 'refusal'),
            [
                pytest.param(lambda model: None, UNSOLVED, id='never-solved'),
                pytest.param(_solved_then_updated, UNSOLVED, id='updated'),
                pytest.param(_solved_then_closed, UNSOLVED, id='closed'),
                pytest.param(_solved_then_broken, UNSOLVED, id='a-solve-that-raised'),
                pytest.param(_solved_feasible, "terminated 'optimal'", id='feasible'),
                pytest.param(partial(_gurobi_stopped_short, 0), 'found no subsystem', id='gurobi-not-minimal'),
                pytest.param(partial(_gurobi_stopped_short, None), 'found no subsystem', id='gurobi-nothing-readable'),
            ],
        )
        def test_a_model_with_nothing_to_explain_is_refused(self, since: Any, refusal: str) -> None:
            with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
                since(model)
                with pytest.raises(SpecsolveError, match=refusal):
                    model.infeasible_subsystem()

    class TestWhichSinkRefusesTheBuiltModel:
        @pytest.mark.parametrize(
            ('spec', 'refusing'),
            [
                pytest.param(SINK_REFUSAL_PLAIN, set(), id='a-plain-lp'),
                pytest.param(SINK_REFUSAL_WITH_A_SET, {'highs'}, id='a-set'),
                pytest.param(
                    override(SINK_REFUSAL_PLAIN, [{'objective': {'expression': 'sum(p * p, over=g)'}}]),
                    {'xpress', '.mps'},
                    id='a-quadratic-objective',
                ),
                pytest.param(SQUARED_BESIDE_INTEGRALITY, {'highs', 'xpress', '.mps'}, id='a-square-beside-integrality'),
                pytest.param(WITH_A_QUADRATIC_ROW, {'highs', 'xpress', '.mps'}, id='a-quadratic-row'),
            ],
        )
        def test_each_shipped_sink_is_named_for_what_it_lacks(self, spec, refusing):
            """What `test_sink_capability_probes.py` measured: HiGHS takes a set nowhere, and a square only without integrality."""
            taken_nowhere = {name for name in (*SOLVERS, *WRITERS) if sink_refusal_of(spec, name) is not None}
            assert taken_nowhere == refusing, f'exactly {sorted(refusing)} turn the built model away'

        @pytest.mark.parametrize(
            ('spec', 'cost'),
            [
                pytest.param(
                    override(
                        SINK_REFUSAL_INTEGRAL, [{'objective': {'expression': 'sum(p * cost + p * p * cost, over=g)'}}]
                    ),
                    [0.0, 0.0],
                    id='a-square-the-data-prices-at-zero-beside-integrality',
                ),
                pytest.param(
                    override(
                        SINK_REFUSAL_PLAIN,
                        [{'constraints': {'ball': {'dims': ['g'], 'expression': 'p * p * cost <= 9'}}}],
                    ),
                    [0.0, 0.0],
                    id='a-quadratic-row-whose-squares-are-all-zero',
                ),
                pytest.param(
                    override(
                        SINK_REFUSAL_PLAIN,
                        [
                            {
                                'variables': {
                                    'n': {
                                        'dims': ['g'],
                                        'domain': 'integer',
                                        'where': 'cost > 100',
                                        'bounds': {'lower': 0},
                                    }
                                },
                                'objective': {'expression': 'sum(p * cost, over=g) + sum(p * p, over=g)'},
                            }
                        ],
                    ),
                    [1.0, 3.0],
                    id='an-integer-variable-no-column-is-built-for-beside-a-square',
                ),
                pytest.param(
                    override(
                        SINK_REFUSAL_PLAIN,
                        [
                            {
                                'variables': {
                                    's': {'dims': ['g'], 'where': 'cost > 100', 'bounds': {'lower': 0, 'upper': 1}}
                                },
                                'sos': {'pick': {'variable': 's', 'along': 'g', 'type': 1}},
                            }
                        ],
                    ),
                    [1.0, 3.0],
                    id='a-set-on-a-variable-no-column-is-built-for',
                ),
            ],
        )
        def test_what_the_file_declares_and_the_data_never_builds_asks_highs_for_nothing(self, spec, cost):
            sources = SINK_REFUSAL_SOURCES | {'cost': pl.DataFrame({'g': ['a', 'b'], 'value': cost})}
            assert sink_refusal_of(spec, 'highs', sources) is None, 'the built model asks for nothing highs lacks'
            with sps.solve(spec, sources) as result:
                assert result.is_ok

        @pytest.mark.parametrize(
            ('spec', 'said'),
            [
                pytest.param(SINK_REFUSAL_WITH_A_SET, ["'highs'", 'special-ordered sets', 'gurobi', '.lp'], id='a-set'),
                pytest.param(SQUARED_BESIDE_INTEGRALITY, ['separately and refuses them together'], id='a-pair'),
            ],
        )
        def test_check_refuses_in_the_words_the_solve_refuses_in(self, spec, said):
            """One path, one message, naming the sink, the construct and the sinks that take it."""
            with sps.build(spec, dict(SINK_REFUSAL_SOURCES)) as model:
                with pytest.raises(SpecsolveError) as checked:
                    model.check_sink('highs')
                with pytest.raises(SpecsolveError) as acted:
                    model.solve(solver_name='highs')
            assert str(checked.value) == str(acted.value)
            assert all(word in str(checked.value) for word in said), f'the refusal says each of {said}: {checked.value}'

        @pytest.mark.parametrize(
            ('spec', 'sink', 'verb'),
            [
                pytest.param(
                    SINK_REFUSAL_WITH_A_SET, 'highs', lambda model, tmp: model.solve(solver_name='highs'), id='solve'
                ),
                pytest.param(WITH_A_QUADRATIC_ROW, '.mps', lambda model, tmp: model.write(tmp / 'm.mps'), id='write'),
            ],
        )
        def test_check_refuses_exactly_what_the_verb_refuses(self, spec, sink, verb, tmp_path):
            """One path, one message: a CI job that checks instead of solving learns the same thing."""
            with sps.build(spec, dict(SINK_REFUSAL_SOURCES)) as model:
                with pytest.raises(SpecsolveError) as checked:
                    model.check_sink(sink)
                with pytest.raises(SpecsolveError) as acted:
                    verb(model, tmp_path)
            assert str(checked.value) == str(acted.value)

    class TestWhatEachSinkDeclares:
        @pytest.mark.parametrize(
            ('sink', 'capability', 'takes'),
            [
                pytest.param('highs', 'sos', False, id='highs-has-no-set-concept'),
                pytest.param('highs', 'quadratic_objective', True, id='highs-takes-a-convex-hessian'),
                pytest.param('highs', 'nonconvex_quadratic_objective', False, id='highs-refuses-a-nonconvex-one'),
                pytest.param('highs', 'quadratic_constraint', False, id='highs-has-no-quadratic-row-at-all'),
                pytest.param('gurobi', 'sos', True, id='gurobi-branches-on-a-set'),
                pytest.param('gurobi', 'quadratic_objective', True, id='gurobi-passes-a-hessian'),
                pytest.param('gurobi', 'nonconvex_quadratic_objective', True, id='gurobi-goes-spatial'),
                pytest.param('gurobi', 'quadratic_constraint', True, id='gurobi-takes-a-quadratic-row'),
            ],
        )
        def test_the_shipped_solver_table(self, sink, capability, takes):
            """What each sink can ingest **as shipped**, not what its library can."""
            assert (capability in SOLVERS[sink].capabilities.supports) is takes

        def test_only_highs_excludes_a_combination(self):
            """Gurobi's column has no exclusion, which is what makes it the sink a refusal can name."""
            assert SOLVERS['highs'].capabilities.excludes == (frozenset({'quadratic_objective', 'integrality'}),), (
                'HiGHS excludes a Hessian beside integrality, and nothing else'
            )
            assert SOLVERS['gurobi'].capabilities.excludes == ()

        def test_the_lp_writer_carries_what_it_writes(self):
            """What the format declares is the writer's, not the reader's: HiGHS parses neither set nor quadratic row."""
            capabilities = WRITERS['.lp'].capabilities
            assert capabilities.supports == set(CAPABILITIES), 'every section the language can reach is emitted now'
            assert 'quadratic_constraint' in capabilities.supports, 'the section this branch taught it to write'
            assert capabilities.excludes == (), 'the writer refuses no combination'

        def test_the_highs_descriptor_says_what_these_probes_measured(self):
            capabilities = SOLVERS['highs'].capabilities
            assert 'quadratic_objective' in capabilities.supports, 'a convex Hessian solved, above'
            assert 'nonconvex_quadratic_objective' not in capabilities.supports, 'a non-PSD Hessian was refused, above'
            assert 'quadratic_constraint' not in capabilities.supports, 'there is no method to call, above'
            assert 'sos' not in capabilities.supports, (
                'HiGHS has no set concept — its own LP reader refusing the section is that same fact from the other side'
            )
            assert frozenset({'quadratic_objective', 'integrality'}) in capabilities.excludes, (
                'the pair returned kError above, and a flat set of features cannot say so'
            )

        def test_the_gurobi_descriptor_says_what_this_sink_does_with_what_it_measured(self):
            """The claim beside its evidence: this sink hands gurobipy every model above, the quadratic row included."""
            capabilities = SOLVERS['gurobi'].capabilities
            for capability in CAPABILITIES:
                assert capability in capabilities.supports, f'{capability} solved natively above'
            assert capabilities.excludes == (), 'every combination probed above solved; nothing here is excluded'

    class TestHowARefusalNamesTheSinks:
        def test_a_sink_is_named_as_the_table_names_it(self):
            """An unknown sink is refused with every sink there is, and ``.LP`` is ``.lp`` however the path spelled it."""
            with (
                sps.build(SINK_REFUSAL_PLAIN, dict(SINK_REFUSAL_SOURCES)) as model,
                pytest.raises(SpecsolveError, match='unknown sink') as refused,
            ):
                model.check_sink('cplex')
            assert re.search(r'\.lp, \.mps, gurobi, highs, xpress', str(refused.value)), 'every sink there is is listed'
            assert sinks._refused('.MPS', frozenset({'quadratic_objective'})) == sinks._refused(
                '.mps', frozenset({'quadratic_objective'})
            )


class TestRefusals:
    class TestASolverThisEnvironmentCannotRun:
        def test_a_solver_this_environment_cannot_run_is_refused_before_the_build(self, monkeypatch):
            """A name in the closed set is not a promise the package is installed, faked by naming a package nothing has."""
            from specsolve import _api as api

            monkeypatch.setattr(SOLVERS['gurobi'], 'requires', ('a_package_no_environment_has',))
            monkeypatch.setattr(api, 'build', lambda *_a, **_k: pytest.fail('the model was built before the refusal'))
            with pytest.raises(ModuleNotFoundError, match=r'not installed here.*\[gurobi\] extra'):
                sps.solve(DISPATCH_YAML, dispatch_table_inputs(), solver_name='gurobi')

    class TestHowARefusalNamesTheSinks:
        def test_a_sink_that_takes_nothing_is_refused_by_name_and_offered_the_others(self, monkeypatch):
            """The refusal path itself, which no shipped sink reaches, through a stub."""

            class Stub:
                capabilities = Capabilities(supports=frozenset({}))

            monkeypatch.setitem(SOLVERS, 'stub', Stub)
            message = sinks.refusal(_sink_refusal_tables(SINK_REFUSAL_WITH_A_SET), 'stub')
            assert message is not None
            assert "'stub'" in message, 'the refusal names the sink'
            assert 'special-ordered sets' in message, "the refusal names the construct, in the modeller's own words"
            assert 'gurobi' in message and '.lp' in message and 'highs' not in message, 'and the sinks that do take it'

        def test_a_sink_excluding_a_pair_says_so_rather_than_denying_the_half(self, monkeypatch):
            """A sink that takes two constructs apart and refuses them together says so."""

            class Stub:
                capabilities = Capabilities(
                    supports=frozenset({'integrality', 'sos'}),
                    excludes=(frozenset({'sos', 'integrality'}),),
                )

            monkeypatch.setitem(SOLVERS, 'stub', Stub)
            message = sinks.refusal(
                _sink_refusal_tables(
                    override(SINK_REFUSAL_INTEGRAL, [{'sos': {'pick': {'variable': 'p', 'along': 'g', 'type': 1}}}])
                ),
                'stub',
            )
            assert message is not None
            assert 'separately and refuses them together' in message
            assert 'binary or integer variables' in message and 'special-ordered sets' in message

        @pytest.mark.parametrize(
            ('name', 'what_to_do'),
            [
                pytest.param('highs', 'highspy ships with specsolve, so a build without it is broken', id='highs'),
                pytest.param('gurobi', 'pip install "specsolve[gurobi]"', id='gurobi'),
                pytest.param('xpress', 'pip install "specsolve[xpress]"', id='xpress'),
            ],
        )
        def test_a_solver_whose_package_is_missing_says_what_to_install(self, name, what_to_do, monkeypatch) -> None:
            """The table answers without the package, and a solve is told what to do before a model is handed over."""
            monkeypatch.setattr(SOLVERS[name], 'requires', ('a_package_nothing_installs',))
            assert not SOLVERS[name].is_available(), 'a missing package makes the solver unavailable'
            assert (sink_refusal_of(SINK_REFUSAL_WITH_A_SET, name) is None) is (name != 'highs'), (
                'the table still answers'
            )
            with pytest.raises(ModuleNotFoundError, match=re.escape(what_to_do)):
                sps.solve(*LP.inputs, solver_name=name)


class TestEdgeCases:
    class TestTheCoefficientsHighsKeeps:
        @pytest.mark.parametrize(
            ('spec', 'held'),
            [
                pytest.param(ONE_COEFFICIENT_ROW, lambda model: model.lp_.a_matrix_.value_, id='constraint'),
                pytest.param(ONE_COEFFICIENT_SQUARE, lambda model: model.hessian_.value_, id='quadratic-objective'),
            ],
        )
        def test_highs_holds_a_coefficient_below_its_default(self, spec, held):
            """A square term is loaded as ``2a``, 1e-9, which the default cut drops too."""
            sources = {'a': pl.DataFrame({'value': [5e-10]})}
            with sps.build(spec, sources) as model, Highs(model._built.tables) as solver:
                assert len(held(solver.handle.getModel())) == 1, 'the 5e-10 coefficient is in the loaded model'

    class TestTheCoefficientsHighsDrops:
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

    class TestWhatTheTextWritersWrite:
        @pytest.mark.parametrize('value', AWKWARD, ids=repr)
        def test_every_number_round_trips(self, value: float) -> None:
            """``number`` writes bounds and constants bit for bit; ``_term`` writes a coefficient with exactly one sign."""
            table = pl.DataFrame({'v': [value]}, schema={'v': pl.Float64})
            plain = table.select(number(pl.col('v'))).item()
            signed = table.select(_term(pl.col('v'), pl.lit(0), NUMBERED).str.strip_suffix(' x0')).item()
            assert lp_text_bits(float(plain)) == lp_text_bits(value), 'an extreme that became inf or 0 differs in bits'
            assert signed[0] in '+-', f'coefficient {signed!r} carries no explicit sign'
            assert signed[:2] != '+-', f'coefficient {signed!r} carries two signs'
            assert float(signed) == value
            if value == 0.0:
                assert signed == '+0.0', '-0.0 satisfies >= 0, so it is written once, as +0.0'

        @pytest.mark.parametrize(
            ('suffix', 'budget', 'inputs'),
            [
                pytest.param('.lp', 3, scaled_dispatch(n_generators=5, n_snapshots=40), id='lp-budget-3'),
                pytest.param('.mps', 1, (MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA), id='mps-budget-1'),
            ],
        )
        def test_chunking_a_section_leaves_the_bytes_alone(self, suffix, budget, inputs, tmp_path, monkeypatch) -> None:
            """The chunk width bounds the writer's peak, and is a memory knob and nothing else."""
            sps.write(*inputs, path=tmp_path / f'one{suffix}')
            monkeypatch.setattr(writers, 'ranges', lambda total, _, width: ranges(total, budget, width))
            sps.write(*inputs, path=tmp_path / f'many{suffix}')
            assert (tmp_path / f'one{suffix}').read_bytes() == (tmp_path / f'many{suffix}').read_bytes()

        @pytest.mark.parametrize('budget', [1, 3, 10, 2_000_000], ids=lambda n: f'budget-{n}')
        def test_chunking_the_columns_section_leaves_the_bytes_alone(
            self, budget: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
            """The chunk width is a memory knob and nothing else."""
            reference = tmp_path / 'reference.mps'
            sps.write(MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA, reference)

            monkeypatch.setattr(writers, 'ranges', lambda total, _, width: ranges(total, budget, width))
            chunked = tmp_path / 'chunked.mps'
            sps.write(MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA, chunked)

            assert chunked.read_bytes() == reference.read_bytes(), f'a budget of {budget} moved the bytes'

    class TestAUnitCommitmentOnBothLanes:
        def test_the_highs_solver_takes_integrality_over_the_whole_column_index(self, commitment_run):
            """Integrality is applied by column index, so a short, shifted or reordered vector moves the objective."""
            tables = commitment_run.relational._built.tables
            with Highs(tables, None) as sink:
                loaded = sink.run(tables)
            assert loaded.status.is_ok
            assert loaded.objective == pytest.approx(commitment_run.oracle, rel=1e-9), (
                'the linopy lane reaches the same optimum'
            )

            held = commitment_run.relational._built.variables['u']
            u = loaded.primal.slice(held.start, held.height).to_numpy()
            assert set(np.round(u)) <= {0.0, 1.0}, 'integrality landed on the wrong columns'

        def test_cols_vtype_is_an_enum_over_every_declared_domain(self, commitment_run):
            """``cols.vtype`` is an Enum over ``program.VariableDomain``, so a fourth domain fails at the build."""
            vtype = commitment_run.relational._built.tables.cols.schema[InternalColumn.DOMAIN]
            held = set(commitment_run.relational._built.tables.cols[InternalColumn.DOMAIN].unique().to_list())

            assert isinstance(vtype, pl.Enum), f'vtype is {vtype}, so it stores a word per column'
            assert set(vtype.categories.to_list()) == set(get_args(program.VariableDomain))
            assert held == {'continuous', 'binary'}, 'this model declares both, so both must survive the stack'

    class TestWhatAReducedCostIs:
        @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
        def test_the_reduced_cost_agrees_with_the_solvers_own(self, solver_name: str, sense: str, balance: str) -> None:
            """Every sink's native reduced costs carry the same convention, so a sink whose duals drifted shows here."""
            with (
                sps.build(reduced_cost_spec(sense, balance), REDUCED_COST_SOURCES) as model,
                model.solve(solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer,
            ):
                computed = answer.reduced_cost('p')['value'].to_list()
                own = _native_reduced_costs(solver_name, model._solver.handle)
            assert computed == pytest.approx(own, abs=REDUCED_COST_RTOL), (
                f"{solver_name}'s own reduced costs agree with the computed ones"
            )

        @pytest.mark.parametrize(
            ('sense', 'objective'),
            [
                pytest.param('minimize', 'sum(price * p * p, over=g)', id='quadratic-min'),
                pytest.param('maximize', 'sum(-price * p * p, over=g)', id='quadratic-max'),
            ],
        )
        def test_a_square_contributes_its_gradient_as_the_solvers_own_does(self, solver_name, sense, objective) -> None:
            """The linear cases are in `test_readers.py`; a square adds its gradient at the primal."""
            if 'quadratic_objective' not in SOLVERS[solver_name].capabilities.supports:
                pytest.skip(f'{solver_name} takes no quadratic objective')
            spec = reduced_cost_spec(sense, 'sum(p, over=g) == total', objective)
            with (
                sps.build(spec, REDUCED_COST_SOURCES) as model,
                model.solve(solver_name=solver_name, outputs=REDUCED_COST_ONLY) as got,
            ):
                computed = got.reduced_cost('p')['value'].to_list()
                own = _native_reduced_costs(solver_name, model._solver.handle)
            assert computed == pytest.approx(own, abs=REDUCED_COST_RTOL), f"{solver_name}'s own reduced costs agree"
            assert computed[2] != pytest.approx(0.0, abs=REDUCED_COST_RTOL), (
                'c sits at its floor, so its bound has a price'
            )

    class TestWhatADescriptorAnswers:
        def test_every_capability_reads_in_a_sentence(self):
            """The vocabulary and how a refusal spells it are one table, so a capability added without its words fails here."""
            assert tuple(CAPABILITIES) == get_args(Capability), 'CAPABILITIES lists every Capability, in its order'

        def test_a_capability_left_out_is_absent(self):
            """A descriptor lists only what a sink *can* do."""
            assert 'sos' not in EMPTY.supports, 'a descriptor declaring nothing takes no set'
            assert 'quadratic_constraint' not in HIGHS_SHAPED.supports, 'a capability left out is not supported'

        def test_missing_names_only_what_is_required_and_absent(self, monkeypatch):
            assert _refused_by(HIGHS_SHAPED, {'sos', 'quadratic_objective'}, monkeypatch) == Refusal(
                ['sos'], together=False
            ), 'the supported half of the requirement is not named'
            assert _refused_by(HIGHS_SHAPED, {'quadratic_constraint'}, monkeypatch) == Refusal(
                ['quadratic_constraint'], together=False
            ), 'an absent capability is named on its own'

        def test_missing_reads_in_vocabulary_order_not_the_callers(self, monkeypatch):
            """A refusal naming two capabilities reads the same whichever order the requirements were collected in."""
            ordered = ['nonconvex_quadratic_objective', 'quadratic_constraint']
            assert _refused_by(EMPTY, ordered, monkeypatch) == Refusal(ordered, together=False), (
                'both are named, in vocabulary order'
            )
            assert _refused_by(EMPTY, ordered[::-1], monkeypatch) == Refusal(ordered, together=False), (
                'the caller collected them the other way round'
            )

        def test_an_exclusion_fires_only_on_the_whole_combination(self, monkeypatch):
            """The case a flat feature set cannot express: both halves supported, the pair refused."""
            assert _refused_by(HIGHS_SHAPED, {'quadratic_objective'}, monkeypatch) is None
            assert _refused_by(HIGHS_SHAPED, {'integrality'}, monkeypatch) is None
            assert _refused_by(HIGHS_SHAPED, {'quadratic_objective', 'integrality'}, monkeypatch) == Refusal(
                ['integrality', 'quadratic_objective'], together=True
            ), 'the pair is refused together, not either half'

        def test_nothing_is_excluded_where_no_exclusion_is_declared(self, monkeypatch):
            assert _refused_by(HIGHS_SHAPED, set(), monkeypatch) is None
            assert _refused_by(Capabilities(supports=frozenset(CAPABILITIES)), set(CAPABILITIES), monkeypatch) is None

    class TestWhichSinkRefusesTheBuiltModel:
        def test_an_exclusion_fires_on_the_whole_pair_however_much_else_is_asked(self):
            pair = SOLVERS['highs'].capabilities.excludes[0]
            everything = Capabilities(supports=frozenset(CAPABILITIES), excludes=(pair,))
            assert everything.refused(pair | {'sos'}) == Refusal(sorted(pair), together=True)
            assert everything.refused(frozenset({'quadratic_objective'})) is None, 'half a pair is no exclusion'

    class TestHowARefusalNamesTheSinks:
        def test_the_question_needs_no_solver_installed(self, monkeypatch):
            """The table answers for a solver that is not installed; `solver()` refuses it."""
            monkeypatch.setattr(SOLVERS['gurobi'], 'is_available', classmethod(lambda cls: False))
            assert sink_refusal_of(SINK_REFUSAL_WITH_A_SET, 'gurobi') is None
            with pytest.raises(ModuleNotFoundError):
                sinks.solver('gurobi')

        def test_a_suffix_is_a_sink_however_the_path_spelled_it(self):
            """``write`` takes ``.MPS`` as ``.mps``, and so does the refusal."""
            tables = _sink_refusal_tables(SINK_REFUSAL_WITH_A_SET)
            assert sinks.refusal(tables, '.MPS') is None, 'the MPS writer takes a set, however the suffix is spelled'

    class TestWhatEverySolverPromises:
        def test_close_and_a_dropped_holder_each_release_the_model(self, solver_name: str) -> None:
            """``close()`` is the release, leaving a ``with``, and it is idempotent; a holder dropped without it releases too."""
            with sps.build(*LP.inputs) as model:
                tables = model._built.tables
            with SOLVERS[solver_name](tables) as solver:
                assert solver.handle is not None, 'a loaded solver exposes the native object it holds'
            assert solver.handle is None, 'after close the handle is gone from the holder'
            solver.close()

            dropped = SOLVERS[solver_name](tables)
            assert isinstance(dropped.handle, TimedLibrary), (
                f'{solver_name} reaches its model only through the timed proxy'
            )
            reference = weakref.ref(dropped.handle._native)
            del dropped
            gc.collect()
            assert reference() is None, f'{solver_name}: the native model outlived the holder that was dropped'

        def test_an_xpress_solve_that_errored_is_not_reported_as_unknown(self) -> None:
            """A failure and a model nobody solved differ on Xpress's second status axis; no solve fails reliably."""
            pytest.importorskip('xpress', reason='the xpress sink needs the [xpress] extra')
            from specsolve._sinks.xpress import Xpress

            def _status_of(handle: SimpleNamespace) -> Any:
                stub = object.__new__(Xpress)
                stub.handle = SimpleNamespace(optimize=lambda: None, **vars(handle))
                return stub._solve(None)

            failed = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=2, solstatus=0)))
            assert failed.termination_condition == 'internal_solver_error'
            assert (failed.status, failed.has_primal) == ('error', False), 'a failed solve leaves no values'
            unsolved = _status_of(SimpleNamespace(attributes=SimpleNamespace(solvestatus=0, solstatus=0)))
            assert unsolved.termination_condition == 'unknown', 'nothing solved yet is not a solver failure'
