"""The sinks, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import gc
import math
import re
import weakref
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import polars as pl
import pytest
from mathspec import program

import specsolve as sps
from specsolve import _sinks as sinks
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS, writers
from specsolve._sinks.capabilities import CAPABILITIES, Capabilities, Capability, Refusal
from specsolve._sinks.highs import Highs
from specsolve._sinks.tables import ranges
from specsolve._sinks.writers import NUMBERED, _term, number
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.conftest import (
    scaled_dispatch,
)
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
    SINK_REFUSAL_SOURCES,
    SINK_REFUSAL_WITH_A_SET,
    lp_text_bits,
    reduced_cost_spec,
    sink_refusal_of,
)

if TYPE_CHECKING:
    from pathlib import Path


# --- highs sink ---

ROW = {
    'parameters': {'a': {'dims': []}},
    'variables': {'x': {'dims': [], 'bounds': {'lower': 0}}},
    'constraints': {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
    'objective': {'sense': 'minimize', 'expression': 'x'},
}

SQUARE = {
    'parameters': {'a': {'dims': []}},
    'variables': {'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}}},
    'objective': {'sense': 'minimize', 'expression': 'a * x * x - x'},
}


class TestTheCoefficientsHighsKeeps:
    @pytest.mark.parametrize(
        ('spec', 'held'),
        [
            pytest.param(ROW, lambda model: model.lp_.a_matrix_.value_, id='constraint'),
            pytest.param(SQUARE, lambda model: model.hessian_.value_, id='quadratic-objective'),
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


# --- infeasible subsystem ---

FEASIBLE = {**INFEASIBLE_SUBSYSTEM_SOURCES, 'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [60.0, 120.0]})}


def _unsolved(model: Any) -> None:
    pass


def _solved_then_updated(model: Any) -> None:
    model.solve()
    model.update({'demand': INFEASIBLE_SUBSYSTEM_SOURCES['demand']})


def _solved_then_closed(model: Any) -> None:
    model.solve()
    model.close()


def _solved_then_broken(model: Any) -> None:
    """A second solve from nothing whose run raises: the solver no longer holds what the first solved."""
    from specsolve._sinks.highs import Highs

    def broken(self: Highs, tables: object, lazy: object) -> None:
        raise RuntimeError('the run broke')

    model.solve()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Highs, '_solve', broken)
        with pytest.raises(RuntimeError, match='the run broke'):
            model.solve(start=None)


def _solved_feasible(model: Any) -> None:
    model.update({'demand': FEASIBLE['demand']})
    assert model.solve().termination_condition == 'optimal'


#: What every refusal for want of a solve to explain says.
UNSOLVED = 'not been solved since it was built, updated or closed'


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


class TestWhereThereIsNoneToRead:
    @pytest.mark.parametrize(
        ('since', 'refusal'),
        [
            pytest.param(_unsolved, UNSOLVED, id='never-solved'),
            pytest.param(_solved_then_updated, UNSOLVED, id='updated'),
            pytest.param(_solved_then_closed, UNSOLVED, id='closed'),
            pytest.param(_solved_then_broken, UNSOLVED, id='a-solve-that-raised'),
            pytest.param(_solved_feasible, "terminated 'optimal'", id='feasible'),
        ],
    )
    def test_a_model_with_nothing_to_explain_is_refused(self, since: Any, refusal: str) -> None:
        model = sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES)
        since(model)
        with pytest.raises(SpecsolveError, match=refusal):
            model.infeasible_subsystem()
        model.close()

    @pytest.mark.parametrize('minimal', [pytest.param(0, id='not-minimal'), pytest.param(None, id='nothing-readable')])
    def test_a_gurobi_search_stopped_short_is_refused(self, minimal: int | None) -> None:
        """A time limit can stop ``computeIIS`` early, which no small model does reliably, so one is stood in for."""
        if not SOLVERS['gurobi'].is_available():
            pytest.skip('gurobi is not installed here')
        with sps.build(INFEASIBLE_SUBSYSTEM_SHORT, INFEASIBLE_SUBSYSTEM_SOURCES) as model:
            model.solve(solver_name='gurobi')
            held = model._solver
            held.handle = _StoppedShort(held.handle, minimal)
            with pytest.raises(SpecsolveError, match='found no subsystem'):
                model.infeasible_subsystem()


# --- lp text ---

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


def _rendered(render, values: list[float]) -> list[str]:
    """*render* applied to ``values`` as the sink applies it, in order."""
    table = pl.DataFrame({'v': values}, schema={'v': pl.Float64})
    return table.select(render(pl.col('v'))).to_series().to_list()


def _signed_text(value: pl.Expr) -> pl.Expr:
    """The sign and magnitude ``_term`` writes before a column's name, as one string."""
    return _term(value, pl.lit(0), NUMBERED).str.strip_suffix(' x0')


class TestEveryNumberIsWrittenExactly:
    @pytest.mark.parametrize('value', AWKWARD, ids=repr)
    def test_plain_cast_round_trips(self, value: float) -> None:
        """``number`` — how bounds and constants are written."""
        (text,) = _rendered(number, [value])
        assert lp_text_bits(float(text)) == lp_text_bits(value)

    @pytest.mark.parametrize('value', AWKWARD, ids=repr)
    def test_signed_coefficient_round_trips(self, value: float) -> None:
        """``_term``, how objective and matrix coefficients are written; ``-0.0`` round-trips on magnitude alone."""
        (text,) = _rendered(_signed_text, [value])
        assert text[0] in '+-', f'coefficient {text!r} carries no explicit sign'
        assert text[:2] != '+-', f'coefficient {text!r} carries two signs'
        assert float(text) == value, '-0.0 == 0.0, which is the whole point'

    def test_negative_zero_coefficient_is_written_once(self) -> None:
        """``-0.0`` satisfies ``>= 0``, so a naive sign arm writes ``+`` before a cast that still reads ``-0.0``."""
        (text,) = _rendered(_signed_text, [-0.0])
        assert text == '+0.0'

    def test_extremes_do_not_become_infinite(self) -> None:
        """A formatter that drops exponent digits turns ``1e308`` into ``inf``."""
        for text in _rendered(number, [1.7976931348623157e308, 5e-324]):
            assert math.isfinite(float(text))
            assert float(text) != 0.0


class TestTheSectionsAndTheBytes:
    def test_chunking_the_constraint_section_leaves_the_bytes_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chunking bounds the writer's peak, not its output: a budget of three nonzeros cuts every few rows."""
        schema, data = scaled_dispatch(n_generators=5, n_snapshots=40)

        with sps.build(schema, data) as model:
            model.write(tmp_path / 'one.lp')
            monkeypatch.setattr(writers, 'ranges', lambda total, budget, width: ranges(total, 3, width))
            model.write(tmp_path / 'many.lp')

        assert (tmp_path / 'one.lp').read_bytes() == (tmp_path / 'many.lp').read_bytes()


# --- milp ---


@pytest.fixture
def commitment_run(commitment_inputs):
    """The commitment model solved through both lanes, engine still open."""
    data = commitment_inputs
    with differential(COMMITMENT_YAML, data) as run:
        yield run


class TestAUnitCommitmentOnBothLanes:
    def test_the_highs_solver_takes_integrality_over_the_whole_column_index(self, commitment_run):
        """Integrality is applied by column index, so a short, shifted or reordered vector moves the objective."""
        tables = commitment_run.relational._built.tables
        with Highs(tables, None) as sink:
            loaded = sink.run(tables)
        assert loaded.status.is_ok
        assert loaded.objective == pytest.approx(commitment_run.oracle, rel=1e-9)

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


# --- mps text ---


class TestTheFormatsOwnSpelling:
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


# --- reduced cost ---


def native(solver_name: str, handle: Any) -> list[float]:
    """The loaded solver's own reduced costs, in column order."""
    if solver_name == 'highs':
        return list(handle.getSolution().col_dual)
    if solver_name == 'gurobi':
        return handle.getAttr('RC', handle.getVars())
    return list(handle.getRedCosts())


class TestWhatAReducedCostIs:
    @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
    def test_the_reduced_cost_agrees_with_the_solvers_own(self, solver_name: str, sense: str, balance: str) -> None:
        """Every sink's native reduced costs carry the same convention, so a sink whose duals drifted shows here."""
        with (
            sps.build(reduced_cost_spec(sense, balance), REDUCED_COST_SOURCES) as model,
            model.solve(solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer,
        ):
            computed = answer.reduced_cost('p')['value'].to_list()
            own = native(solver_name, model._solver.handle)
        assert computed == pytest.approx(own, abs=REDUCED_COST_RTOL), (
            f"{solver_name}'s own reduced costs agree with the computed ones"
        )

    @pytest.mark.parametrize(
        ('sense', 'objective_written'),
        [
            pytest.param('minimize', 'sum(price * p * p, over=g)', id='min'),
            pytest.param('maximize', 'sum(-price * p * p, over=g)', id='max'),
        ],
    )
    def test_a_quadratic_objective_contributes_its_gradient_at_the_solution(
        self, solver_name: str, sense: str, objective_written: str
    ) -> None:
        """The cost is the objective's gradient at the primal, which a squared term makes depend on it."""
        if 'quadratic_objective' not in SOLVERS[solver_name].capabilities.supports:
            pytest.skip(f'{solver_name} takes no quadratic objective')
        model_spec = reduced_cost_spec(sense, 'sum(p, over=g) == total', objective_written)
        with (
            sps.build(model_spec, REDUCED_COST_SOURCES) as model,
            model.solve(solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer,
        ):
            computed = answer.reduced_cost('p')['value'].to_list()
            own = native(solver_name, model._solver.handle)
        assert computed == pytest.approx(own, abs=REDUCED_COST_RTOL), (
            f"{solver_name}'s own reduced costs agree with the computed ones"
        )
        assert computed[2] != pytest.approx(0.0, abs=REDUCED_COST_RTOL), 'c sits at its floor, so its bound has a price'


# --- sink capabilities ---

EMPTY = Capabilities(supports=frozenset({}))

HIGHS_SHAPED = Capabilities(
    supports=frozenset({'integrality', 'quadratic_objective'}),
    excludes=(frozenset({'quadratic_objective', 'integrality'}),),
)


class TestWhatADescriptorAnswers:
    def test_every_capability_reads_in_a_sentence(self):
        """The vocabulary and how a refusal spells it are one table, so a capability added without its words fails here."""
        assert tuple(CAPABILITIES) == get_args(Capability), 'CAPABILITIES lists every Capability, in its order'

    def test_a_capability_left_out_is_absent(self):
        """A descriptor lists only what a sink *can* do."""
        assert 'sos' not in EMPTY.supports
        assert 'quadratic_constraint' not in HIGHS_SHAPED.supports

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

    def test_an_exclusion_fires_inside_a_larger_requirement(self, monkeypatch):
        """A model needing a third thing as well is still the refused pair, once the third is taken."""
        everything = Capabilities(supports=frozenset(CAPABILITIES), excludes=HIGHS_SHAPED.excludes)
        assert _refused_by(everything, {'quadratic_objective', 'integrality', 'sos'}, monkeypatch) == Refusal(
            ['integrality', 'quadratic_objective'], together=True
        ), 'the third requirement does not hide the refused pair'

    def test_nothing_is_excluded_where_no_exclusion_is_declared(self, monkeypatch):
        assert _refused_by(HIGHS_SHAPED, set(), monkeypatch) is None
        assert _refused_by(Capabilities(supports=frozenset(CAPABILITIES)), set(CAPABILITIES), monkeypatch) is None


def _refused_by(capabilities, needed, monkeypatch):
    """What a sink declaring *capabilities* refuses of *needed*, through a stub registered as one."""

    class Stub:
        pass

    Stub.capabilities = capabilities
    monkeypatch.setitem(SOLVERS, 'stub', Stub)
    return sinks._refused('stub', frozenset(needed))


# --- sink refusal ---

#: What a caller is told to do where a solver's package is not installed, written out here so that the
#: test does not read the sentence off the solver it is checking.
WHAT_TO_DO_WITHOUT = {
    'highs': 'highspy ships with specsolve, so a build without it is broken',
    'gurobi': 'pip install "specsolve[gurobi]"',
    'xpress': 'pip install "specsolve[xpress]"',
}


def _sink_refusal_tables(spec, sources=SINK_REFUSAL_SOURCES):
    """The built model a capability question is asked of, as a stub sink is asked it."""
    with sps.build(spec, dict(sources)) as model:
        return model._built.tables


class TestHowARefusalNamesTheSinks:
    def test_the_question_needs_no_solver_installed(self, monkeypatch):
        """The table answers for a solver that is not installed; `solver()` refuses it."""
        monkeypatch.setattr(SOLVERS['gurobi'], 'is_available', classmethod(lambda cls: False))
        assert sink_refusal_of(SINK_REFUSAL_WITH_A_SET, 'gurobi') is None
        with pytest.raises(ModuleNotFoundError):
            sinks.solver('gurobi')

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
            _sink_refusal_tables(SINK_REFUSAL_INTEGRAL | {'sos': SINK_REFUSAL_WITH_A_SET['sos']}), 'stub'
        )
        assert message is not None
        assert 'separately and refuses them together' in message
        assert 'binary or integer variables' in message and 'special-ordered sets' in message

    @pytest.mark.parametrize('name', sorted(SOLVERS))
    def test_a_solver_whose_package_is_missing_says_what_to_install(self, name: str, monkeypatch) -> None:
        """A caller without the package is told what to do about it, before a model is handed over."""
        monkeypatch.setattr(SOLVERS[name], 'requires', ('a_package_nothing_installs',))
        assert not SOLVERS[name].is_available()
        with pytest.raises(ModuleNotFoundError, match=re.escape(WHAT_TO_DO_WITHOUT[name])):
            sps.solve(*LP.inputs, solver_name=name)

    def test_a_suffix_is_a_sink_however_the_path_spelled_it(self):
        """``write`` takes ``.MPS`` as ``.mps``, and so does the refusal."""
        tables = _sink_refusal_tables(SINK_REFUSAL_WITH_A_SET)
        assert sinks.refusal(tables, '.MPS') is None, 'the MPS writer takes a set, however the suffix is spelled'


# --- solver release ---


def _solver_release_tables(solver_name: str):
    del solver_name
    with sps.build(*LP.inputs) as model:
        return model._built.tables


class TestWhatEverySolverPromisesAboutRelease:
    def test_close_leaves_no_model(self, solver_name: str) -> None:
        """``close()`` is the release, leaving a ``with``, and it is idempotent."""
        with SOLVERS[solver_name](_solver_release_tables(solver_name)) as solver:
            assert solver.handle is not None, 'a loaded solver exposes the native object it holds'
        assert solver.handle is None, 'after close the handle is gone from the holder'
        solver.close()

    def test_a_dropped_holder_releases_its_model(self, solver_name: str) -> None:
        """A holder dropped without ``close()`` still releases what it holds."""
        solver = SOLVERS[solver_name](_solver_release_tables(solver_name))
        reference = weakref.ref(solver.handle)
        del solver
        gc.collect()
        assert reference() is None, f'{solver_name}: the native model outlived the holder that was dropped'
