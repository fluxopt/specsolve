"""``start=``: an LP starts from an earlier answer's basis and a mixed-integer model from values, by coordinate.

Warmth is read off each solver's simplex iteration counter, which is deterministic, and the answer is the oracle.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.models import (
    BUSY_DISPATCH,
    ITEMS,
    KNAPSACK,
    ROOT_ONLY,
    START_BASIS_ONLY,
    START_BY_DRAW,
    START_DRAWS,
    START_TWO_ITEMS,
    WINDOW,
    WINDOW_AXIS,
    span_sources,
    start_knapsack_draws,
    start_snapshots,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Result


class TestAnLpStartsFromABasis:
    def test_an_entry_whose_dims_changed_starts_as_new(self) -> None:
        """Its coordinates are not the earlier ones, so none of its statuses carry, and the rest still do."""
        scalar = {
            'variables': {'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 5}}},
            'constraints': {'cap': {'dims': [], 'expression': 'x <= 3'}},
            'objective': {'sense': 'maximize', 'expression': 'x'},
        }
        indexed = {
            'dimensions': {'i': {}},
            'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 5}}},
            'constraints': {'cap': {'dims': [], 'expression': 'sum(x, over=i) <= 3'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x, over=i)'},
        }
        before = sps.solve(scalar, {}, outputs=START_BASIS_ONLY)
        with sps.solve(indexed, {'i': ['a', 'b']}, start=before) as after:
            assert after.objective == pytest.approx(3.0), 'the cap binds however the sum is split'


def _through_model_solve(start: dict[str, Any]) -> None:
    with sps.build(BUSY_DISPATCH.spec, start_snapshots(40)) as model:
        model.solve(start=start)


def _through_solve(start: dict[str, Any]) -> None:
    sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), start=start)


def _through_solve_over(start: dict[str, Any]) -> None:
    sps.solve_over(
        BUSY_DISPATCH.spec, start_snapshots(40), sps.EachWindow('snapshot', horizon=40, lookahead=0), start=start
    )


class TestAStartThatIsWarnedOfOrRefused:
    @pytest.mark.parametrize(
        'call',
        [
            pytest.param(_through_model_solve, id='model-solve'),
            pytest.param(_through_solve, id='solve'),
            pytest.param(_through_solve_over, id='solve-over'),
        ],
    )
    def test_the_warning_of_a_start_with_no_gain_names_the_callers_line(self, call: Any) -> None:
        primal = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40)).primal('p')
        start = {'primal': {'p': primal.head(primal.height // 2)}}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            call(start)
        warned = [w for w in caught if issubclass(w.category, SpecsolveWarning) and 'no gain' in str(w.message)]
        assert [w.filename for w in warned] == [__file__], (
            'one warning, attributed to this file rather than to specsolve'
        )

    def test_a_start_from_another_model_lands_nowhere_and_is_refused(self) -> None:
        before = sps.solve(*KNAPSACK.inputs, outputs=START_BASIS_ONLY)
        with pytest.raises(SpecsolveError, match='no value at any coordinate'):
            sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), start=before)

    def test_a_closed_answer_is_refused(self) -> None:
        before = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), outputs=START_BASIS_ONLY)
        before.close()
        with pytest.raises(SpecsolveError, match='closed'):
            sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), start=before)

    def test_a_closed_model_is_refused_before_the_names_of_its_start(self) -> None:
        """A closed model refuses a start of tables before it reads the names the start gives (#2369)."""
        model = sps.build(BUSY_DISPATCH.spec, start_snapshots(40))
        model.close()
        with pytest.raises(SpecsolveError) as refused:
            model.solve(start={'bogus': {}})
        assert 'no built model to start' in str(refused.value), 'the closed model is named, not the reader bogus'


#: The knapsack's one row, not binding.
FITS = pl.DataFrame({'value': ['basic']})


def _at_the_root(solver_name: str, **solve: Any) -> Result:
    return sps.solve(*KNAPSACK.inputs, solver_name=solver_name, solver_options=ROOT_ONLY[solver_name], **solve)


#: The two items worth 8 + 2 in, every other out: the knapsack's start as each
#: shape a parameter's source takes.
TWO_IN = {item: 1.0 if item in ('item1', 'item2') else 0.0 for item in ITEMS}


def _shaped(shape: str, tmp_path: Path) -> object:
    table = pl.DataFrame({'item': list(TWO_IN), 'value': list(TWO_IN.values())})
    if shape == 'parquet':
        table.write_parquet(tmp_path / 'take.parquet')
        return str(tmp_path / 'take.parquet')
    if shape == 'pandas':
        pytest.importorskip('pandas')
        pytest.importorskip('pyarrow')
        return table.to_pandas()
    return {'polars': table, 'mapping': TWO_IN, 'sequence': list(TWO_IN.values())}[shape]


class TestAMixedIntegerModelStartsFromValues:
    def test_a_mixed_integer_solve_holds_no_incumbent_of_its_own_at_the_root(self, solver_name: str) -> None:
        """The control for the three below: without a start, the root leaves nothing."""
        assert not _at_the_root(solver_name).has_primal, 'with heuristics off, no incumbent is found at the root'

    @pytest.mark.parametrize('shape', ['polars', 'pandas', 'parquet', 'mapping', 'sequence'])
    def test_a_mixed_integer_solve_returns_the_values_it_starts_from(
        self, solver_name: str, shape: str, tmp_path: Path
    ) -> None:
        """A start takes every shape a parameter's source takes, read by the same reader."""
        assert _at_the_root(
            solver_name, start={'primal': {'take': _shaped(shape, tmp_path)}}
        ).objective == pytest.approx(10.0), 'the start, worth 8 + 2, is the incumbent'

    def test_one_number_starts_every_coordinate(self, solver_name: str) -> None:
        assert _at_the_root(solver_name, start={'primal': {'take': 0.0}}).objective == pytest.approx(0.0), (
            'every item out is the incumbent'
        )

    def test_a_partial_start_is_completed_by_the_solver(self, solver_name: str) -> None:
        answer = _at_the_root(solver_name, start={'primal': {'take': START_TWO_ITEMS}})
        taken = answer.primal('take').filter(pl.col('item').is_in(['item1', 'item2']))['value']
        assert taken.to_list() == pytest.approx([1.0, 1.0]), 'the items the start names stay in'
        assert answer.objective >= 10.0, 'the solver fills in the items the start leaves out'

    def test_an_earlier_answer_starts_a_mixed_integer_solve_at_its_optimum(self, solver_name: str) -> None:
        before = sps.solve(*KNAPSACK.inputs, solver_name=solver_name)
        assert _at_the_root(solver_name, start=before).objective == pytest.approx(before.objective), (
            'its primal is the incumbent'
        )

    @pytest.mark.parametrize(
        ('start', 'match'),
        [
            pytest.param(
                {'take': START_TWO_ITEMS},
                r"'primal', 'variable_basis', 'constraint_basis', and not 'take'",
                id='a-key-that-is-no-reader',
            ),
            pytest.param(
                {'primal': {'tkae': START_TWO_ITEMS}}, "unknown variable 'tkae'.*take", id='a-misspelled-variable'
            ),
            pytest.param(
                {'constraint_basis': {'fist': FITS}},
                "under 'constraint_basis' an unknown constraint 'fist'",
                id='a-misspelled-constraint',
            ),
            pytest.param(
                {'primal': {'take': START_TWO_ITEMS.rename({'item': 'items'})}},
                r"missing columns \['item'\]",
                id='a-column-not-its-dimensions',
            ),
            pytest.param(
                {
                    'primal': {'take': START_TWO_ITEMS},
                    'constraint_basis': {'fits': FITS.with_columns(value=pl.lit('loose'))},
                },
                "the basis status 'loose'",
                id='a-status-that-is-no-word',
            ),
            pytest.param(
                {'constraint_basis': {'fits': FITS}}, 'a basis alone', id='a-basis-alone-for-a-mixed-integer-model'
            ),
            pytest.param(
                {'primal': {'take': START_TWO_ITEMS.with_columns(item=pl.lit('itme1'))}},
                "'itme1'",
                id='a-label-the-dimension-lacks',
            ),
            pytest.param(
                {'primal': {'take': pl.concat([START_TWO_ITEMS, START_TWO_ITEMS])}},
                'more than one row',
                id='a-coordinate-twice',
            ),
            pytest.param({'primal': {'take': [1.0, 0.0]}}, '2 values against 12', id='a-sequence-of-the-wrong-length'),
        ],
    )
    def test_a_start_that_cannot_start_the_model_is_refused(self, start: dict, match: str) -> None:
        with pytest.raises(SpecsolveError, match=match):
            sps.solve(*KNAPSACK.inputs, start=start)

    def test_an_answer_of_another_model_places_nothing_and_is_refused(self) -> None:
        """Its names match no variable here, so it would start nothing; that is a mistake, not a hint."""
        before = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40))
        with pytest.raises(SpecsolveError, match='no value at any coordinate'):
            sps.solve(*KNAPSACK.inputs, start=before)


def _swept_at_the_root(solver_name: str, start: Any, executor: Any = None) -> sps.types.Sweep:
    return sps.solve_over(
        KNAPSACK.spec,
        START_DRAWS,
        START_BY_DRAW,
        solver_name=solver_name,
        solver_options=ROOT_ONLY[solver_name],
        start=start,
        executor=executor,
    )


EXECUTORS = [
    pytest.param(None, id='serial'),
    pytest.param('threads', id='threads'),
    pytest.param('processes', id='processes'),
]


#: The capacity of a draw that cannot be packed at all.
EMPTY_HANDED = -1.0


class TestTheStartOfASweep:
    @pytest.mark.parametrize('how', EXECUTORS)
    def test_each_slice_starts_from_its_slice_of_an_earlier_sweep(self, how: str | None) -> None:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        earlier = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW)
        if how is None:
            sweep = _swept_at_the_root('highs', earlier)
        else:
            pool = (
                ThreadPoolExecutor(2)
                if how == 'threads'
                else ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn'))
            )
            with pool:
                sweep = _swept_at_the_root('highs', earlier, pool)
        assert sweep.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
            'each slice, stopped at its root, returns its slice of the earlier sweep as its incumbent'
        )

    def test_one_answer_starts_every_slice(self) -> None:
        before = sps.solve(*KNAPSACK.inputs)
        sweep = _swept_at_the_root('highs', before)
        assert sweep.records['objective'].to_list() == pytest.approx([before.objective] * 2), (
            'every slice, stopped at its root, returns the one answer as its incumbent'
        )

    def test_a_table_covering_one_window_starts_that_window_and_says_which_start_from_nothing(self) -> None:
        """A window's own table is over the dimension's labels, so it is cut like any other."""
        earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
        first = earlier.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 0).drop('snapshot_start')
        with (
            pytest.warns(sps.errors.SpecsolveWarning, match='a partial start of values for an LP'),
            pytest.warns(sps.errors.SpecsolveWarning, match=r'start= gives the slices \[4, 8\] no row'),
        ):
            again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start={'primal': {'soc': first}})
        assert again.records['has_primal'].all(), 'a start changes how a slice gets to its optimum, never whether'

    def test_an_archived_window_sweep_starts_a_sweep_from_its_answer(self, tmp_path: Path) -> None:
        earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, archive=tmp_path / 'run.zip')
        archived = sps.read_archive(tmp_path / 'run.zip')
        assert isinstance(archived, sps.types.Sweep)
        again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start=archived)
        assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
            'the answer over the hours is all a window needs, kept windows or not'
        )

    @pytest.mark.parametrize(
        'start',
        [
            pytest.param(
                lambda: sps.solve_over(KNAPSACK.spec, start_knapsack_draws(a=20.0), START_BY_DRAW),
                id='a-sweep-short-of-a-key',
            ),
            pytest.param(
                lambda: sps.solve_over(KNAPSACK.spec, start_knapsack_draws(a=20.0, b=EMPTY_HANDED), START_BY_DRAW),
                id='a-sweep-with-a-slice-that-left-no-values',
            ),
            pytest.param(
                lambda: {'primal': {'take': START_TWO_ITEMS.with_columns(draw=pl.lit('a'))}},
                id='a-table-short-of-a-key',
            ),
        ],
    )
    def test_a_slice_its_start_leaves_no_row_starts_from_nothing_with_a_warning(self, start: Any) -> None:
        """A missing start costs the slice its head start, not the sweep its answer."""
        given = start()
        with pytest.warns(SpecsolveWarning, match=r"start= gives the slices \['b'\] no row"):
            sweep = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start=given)
        assert sweep.records['has_primal'].to_list() == [True, True], 'both draws solve, the second from nothing'


class TestStartPrevious:
    """`start='previous'`: each slice carries on from the one before it."""

    def test_a_slice_after_one_that_left_no_values_carries_on_and_solves(self) -> None:
        sweep = sps.solve_over(KNAPSACK.spec, start_knapsack_draws(a=20.0, b=EMPTY_HANDED, c=20.0), START_BY_DRAW)
        assert sweep.records['has_primal'].to_list() == [True, False, True], (
            "the middle draw cannot be packed, and 'c' solves on the solver it left"
        )

    @pytest.mark.parametrize(
        'call',
        [
            pytest.param(
                lambda: sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start='prev'), id='another-word'
            ),
            pytest.param(lambda: sps.solve(*KNAPSACK.inputs, start='prev'), id='another-word-on-one-solve'),
        ],
    )
    def test_a_start_word_that_cannot_hold_is_refused(self, call: Any) -> None:
        with pytest.raises(SpecsolveError, match="takes 'previous' as a word, and not 'prev'"):
            call()
