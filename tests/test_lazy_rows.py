"""A ``lazy=`` hook adds rows of a declared constraint during one search, and is refused wherever it could not (#2409).

The model is purpose-built: a cut family over ``cut``, and one name beside it
for each way returned rows could reach past it.
"""

from __future__ import annotations

import time

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import DataError, SpecsolveError

SPEC = {
    'dimensions': {
        'i': {'dtype': 'int'},
        'cut': {'dtype': 'int'},
        'extra': {'dtype': 'int'},
        'unit': {'dtype': 'int'},
        'ring': {'dtype': 'int'},
    },
    'parameters': {
        'gain': {'dims': ['i']},
        'w': {'dims': ['cut', 'i']},
        'rhs': {'dims': ['cut']},
        'cap': {'dims': ['extra']},
        'bonus': {'dims': ['extra']},
        'qcap': {'dims': ['ring']},
    },
    'variables': {
        'x': {'dims': ['i'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}},
        'y': {'dims': ['unit'], 'bounds': {'lower': 0, 'upper': 1}},
    },
    'constraints': {
        'cuts': {'dims': ['cut'], 'expression': 'sum(w * x, over=i) <= rhs'},
        'total': {'dims': [], 'expression': 'sum(x, over=i) + sum(y, over=unit) <= 20 + sum(cap, over=extra)'},
        'round': {'dims': ['ring'], 'expression': 'sum(x * x, over=i) <= qcap'},
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(gain * x, over=i) + sum(bonus, over=extra)'},
}


def _sources() -> dict[str, object]:
    return {
        'i': [0, 1],
        'cut': [],
        'extra': [0],
        'unit': [0],
        'ring': [],
        'gain': pl.DataFrame({'i': [0, 1], 'value': [1.0, 2.0]}),
        'w': pl.DataFrame(schema={'cut': pl.Int64, 'i': pl.Int64, 'value': pl.Float64}),
        'rhs': pl.DataFrame(schema={'cut': pl.Int64, 'value': pl.Float64}),
        'cap': pl.DataFrame({'extra': [0], 'value': [0.0]}),
        'bonus': pl.DataFrame({'extra': [0], 'value': [0.0]}),
        'qcap': pl.DataFrame(schema={'ring': pl.Int64, 'value': pl.Float64}),
    }


#: Each cut as ``(w per i, rhs)``: ``x1 <= 2``, then ``x0 + x1 <= 3``, so the optimum is ``x = (1, 2)``, 5.
CUTS = [((0.0, 1.0), 2.0), ((1.0, 1.0), 3.0)]


class FirstViolatedCut:
    """Returns the first cut of ``CUTS`` the incumbent breaks, labelled in the order returned."""

    def __init__(self) -> None:
        self.returned = 0
        self.incumbents: list[tuple[float, ...]] = []

    def __call__(self, incumbent: sps.types.Result) -> dict[str, object]:
        x = tuple(incumbent.primal('x').sort('i')['value'])
        self.incumbents.append(x)
        for w, rhs in CUTS:
            if sum(a * b for a, b in zip(w, x, strict=True)) > rhs + 1e-6:
                label = self.returned
                self.returned += 1
                return {
                    'cut': [label],
                    'w': pl.DataFrame({'cut': [label, label], 'i': [0, 1], 'value': list(w)}),
                    'rhs': pl.DataFrame({'cut': [label], 'value': [rhs]}),
                }
        return {}


class TestLazyRows:
    @pytest.fixture(autouse=True)
    def _gurobi(self) -> None:
        pytest.importorskip('gurobipy', reason='lazy= runs on the gurobi sink, which needs the [gurobi] extra')

    def test_rows_returned_at_incumbents_hold_at_the_optimum(self) -> None:
        """Each incumbent the hook cuts off is gone from the answer, which is the optimum with every cut as data."""
        hook = FirstViolatedCut()
        with sps.solve(SPEC, _sources(), solver_name='gurobi', lazy=hook) as answer:
            assert answer.objective == pytest.approx(5.0), 'x1 <= 2 and x0 + x1 <= 3 leave x = (1, 2)'
            added = answer.lazy_rows['cuts']['cut'].to_list()
        assert added == list(range(hook.returned)), 'each row returned is added once, in the order returned'
        assert hook.returned >= 1, 'the first incumbent breaks a cut, or the test exercises nothing'

        everything = _sources() | {
            'cut': [0, 1],
            'w': pl.DataFrame({'cut': [0, 0, 1, 1], 'i': [0, 1, 0, 1], 'value': [0.0, 1.0, 1.0, 1.0]}),
            'rhs': pl.DataFrame({'cut': [0, 1], 'value': [2.0, 3.0]}),
        }
        with sps.solve(SPEC, everything, solver_name='gurobi') as whole:
            assert answer.objective == pytest.approx(whole.objective), 'the cuts appended as data give the same optimum'

    def test_the_build_keeps_none_of_the_rows(self) -> None:
        """The rows live in the search: the next solve of the model, with no hook, is the model as built."""
        with sps.build(SPEC, _sources()) as model:
            model.solve(solver_name='gurobi', lazy=FirstViolatedCut())
            assert model.solve(solver_name='gurobi').objective == pytest.approx(30.0), 'x = (10, 10), uncut'

    def test_the_build_at_each_incumbent_is_timed_as_a_build_and_the_hook_on_no_clock(self) -> None:
        """Each build with returned rows laps as ``build``; a hook that sleeps adds nothing to the solve's clocks."""
        hook = FirstViolatedCut()

        def slow(incumbent: sps.types.Result) -> dict[str, object]:
            time.sleep(0.3)
            return hook(incumbent)

        with sps.build(SPEC, _sources()) as model:
            built = model.timings().filter(pl.col('phase') == 'build', pl.col('step').is_null()).height
            model.solve(solver_name='gurobi', lazy=slow)
            laps = model.timings().filter(run=0)
            run = model.metrics()
        clocked = sum(getattr(run, f'{phase}_seconds') for phase in ('solve', 'readback', 'tidy', 'attach', 'build'))
        seen, cut = len(hook.incumbents), hook.returned
        steps = {
            phase: laps.filter(pl.col('phase') == phase, pl.col('step').is_null()).height
            for phase in ('solve', 'readback', 'build')
        }
        assert steps == {'solve': seen + 1, 'readback': seen + 1, 'build': built + cut}, (
            'each incumbent laps the search before it as solve and its reading as readback, '
            'and each set of rows returned laps its comparison as build'
        )
        assert clocked < 0.3 * len(hook.incumbents) - 0.15, (
            f'{0.3 * len(hook.incumbents):.1f} seconds slept in the hook are on no clock of the model: {clocked:.2f} s clocked'
        )

    def test_a_raising_hook_stops_the_solve_and_raises(self) -> None:
        """gurobipy prints what a callback raises and carries on, so the sink raises it after the search."""

        def hook(incumbent: sps.types.Result) -> dict[str, object]:
            raise ZeroDivisionError('from the hook')

        with pytest.raises(ZeroDivisionError, match='from the hook'):
            sps.solve(SPEC, _sources(), solver_name='gurobi', lazy=hook)

    @pytest.mark.parametrize(
        ('returned', 'error', 'says'),
        [
            pytest.param(
                {'unit': [1]},
                SpecsolveError,
                'change the columns',
                id='a-label-of-a-dimension-a-variable-is-over',
            ),
            pytest.param(
                {
                    'extra': [1],
                    'cap': pl.DataFrame({'extra': [1], 'value': [0.0]}),
                    'bonus': pl.DataFrame({'extra': [1], 'value': [1.0]}),
                },
                SpecsolveError,
                'change the bounds or the objective',
                id='a-row-the-objective-reads',
            ),
            pytest.param(
                {
                    'extra': [1],
                    'cap': pl.DataFrame({'extra': [1], 'value': [1.0]}),
                    'bonus': pl.DataFrame({'extra': [1], 'value': [0.0]}),
                },
                SpecsolveError,
                "change constraint 'total''s rows already in the model",
                id='a-row-a-built-row-reads',
            ),
            pytest.param(
                {'ring': [0], 'qcap': pl.DataFrame({'ring': [0], 'value': [50.0]})},
                SpecsolveError,
                "add rows to quadratic constraint 'round'",
                id='a-quadratic-row',
            ),
            pytest.param(
                {'cuts': pl.DataFrame({'cut': [0], 'value': [1.0]})},
                DataError,
                'neither a parameter, a dimension nor a relation',
                id='a-name-the-spec-does-not-declare',
            ),
            pytest.param(
                {'cut': [0, 0]},
                DataError,
                'more than once',
                id='a-label-twice',
            ),
        ],
    )
    def test_rows_that_reach_past_new_rows_are_refused(
        self, returned: dict[str, object], error: type[Exception], says: str
    ) -> None:
        with pytest.raises(error, match=says):
            sps.solve(SPEC, _sources(), solver_name='gurobi', lazy=lambda incumbent: returned)


class TestALazySolveThatCannotRun:
    @pytest.mark.parametrize(
        ('spec', 'solver_name', 'options', 'says'),
        [
            pytest.param(
                SPEC,
                'highs',
                {},
                r"the 'highs' sink cannot take rows added during the search \(`lazy=`\).*Sinks that do take it: gurobi\.",
                id='a-sink-with-no-search-that-takes-rows',
            ),
            pytest.param(
                SPEC | {'variables': {**SPEC['variables'], 'x': {**SPEC['variables']['x'], 'domain': 'continuous'}}},
                'gurobi',
                {},
                'this model has no integer variable, so no search runs',
                id='a-model-with-no-search',
            ),
            pytest.param(
                SPEC,
                'gurobi',
                {'archive': 'archived'},
                'the rows lazy= adds are not in them',
                id='an-archive',
            ),
        ],
    )
    def test_a_lazy_solve_that_cannot_run_is_refused_before_it_starts(
        self, spec: dict[str, object], solver_name: str, options: dict[str, str], says: str, tmp_path
    ) -> None:
        if solver_name == 'gurobi':
            pytest.importorskip('gurobipy', reason='the gurobi sink needs the [gurobi] extra')
        archive = {'archive': tmp_path / options['archive']} if options else {}

        def hook(incumbent: sps.types.Result) -> dict[str, object]:
            raise AssertionError('a refused solve calls no hook')

        with pytest.raises(SpecsolveError, match=says):
            sps.solve(spec, _sources(), solver_name=solver_name, lazy=hook, **archive)
