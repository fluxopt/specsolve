"""``model.update(x)`` answers what ``build(spec, sources | x)`` answers, whatever changed, and does only the work *x* asks for.

The first claim is every model of `BASES`, and every port, against changes of its data, with a fresh build of the same
data to say what is right. A formula an update has to read right is a ``Model`` in ``tests/models.py``, and new data is a
line of `NEW_NUMBERS`, `NEW_ROWS`, `NEW_LABELS` or `ODD_TABLES`: neither takes a test of its own. The second claim is the table
``docs/howto/faster.md`` prints.
"""

from __future__ import annotations

import datetime as dt
import itertools
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from mathspec import to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from tests.helpers import named_spec, port_sources
from tests.models import (
    BENDERS_MASTER,
    DISPATCH_YAML,
    GENERATORS_AT_BUSES,
    HEDGED,
    KINDS_OF_UPDATE,
    LABELS_COMPARED,
    MODELS,
    SCALED_SQUARE,
    STORAGE,
    UPDATE_FORMULAS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mathspec import Spec
    from mathspec.program import Program

type Tables = dict[str, pl.DataFrame]

#: The models an update changes: every model tests share, once.
BASES = [model for model in MODELS if not model.options]

#: The ones `ODD_TABLES` is laid on: labels of each type, a mapping, values by position and by label, and a product.
READ_ONE_BY_ONE = [KINDS_OF_UPDATE, GENERATORS_AT_BUSES, HEDGED, LABELS_COMPARED, UPDATE_FORMULAS]

ROW = pl.int_range(pl.len())
_WHOLE_LABELS = cs.integer() - cs.by_name('value', require_all=False)


def _values(new: pl.Expr) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """A change of a parameter's values, in the type they have; a table of labels or of words stays as it is."""

    def change(table: pl.DataFrame) -> pl.DataFrame:
        dtype = table.schema.get('value', pl.String)
        return table if dtype == pl.String else table.with_columns(new.cast(dtype, strict=False).alias('value'))

    return change


def _next(label: Any) -> Any:
    """A label like *label* that comes after it."""
    return label + {str: 'x', int: 1}.get(type(label), dt.timedelta(days=1))


def _with_a_row_more(table: pl.DataFrame) -> pl.DataFrame:
    """*table* and its last row once more, at a label that follows."""
    last = table.tail(1)
    labels = pl.Series(table.columns[0], [_next(label) for label in last.to_series()], last.dtypes[0])
    return pl.concat([table, last.with_columns(labels)])


#: The numbers an update may bring for a parameter, or for all of them at once.
NEW_NUMBERS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    'other-numbers': _values(pl.col('value').cast(pl.Float64) * (2 + ROW % 7)),
    'half-of-them-zero': _values(pl.when(ROW % 2 == 0).then(0).otherwise('value')),
    'all-of-them-zero': _values(pl.lit(0)),
}

#: The rows an update may bring for a source, or for all of them at once: a dimension's labels, a mapping or a parameter.
NEW_ROWS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    'values-that-swap-places': lambda t: t.with_columns(pl.last().reverse()) if t.width > 1 else t,
    'values-of-the-next-row': lambda t: (
        t.with_columns(pl.last().shift(-1).fill_null(pl.last().last())) if t.width > 1 else t
    ),
    'rows-in-another-order': lambda t: t.reverse(),
    'a-third-of-the-rows-gone': lambda t: t.filter(ROW % 3 != 1),
    'a-row-more': lambda t: _with_a_row_more(t) if t.width > 1 or 'value' not in t.columns else t,
}

#: The tables a build reads one by one and may refuse, whatever the model.
ODD_TABLES: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    'a-row-twice': lambda t: pl.concat([t, t.tail(1)]),
    'a-value-missing': _values(pl.when(ROW > 0).then('value')),
    'numbers-whose-product-overflows': _values(pl.lit(1e308)),
    'labels-of-another-type': lambda t: t.cast({_WHOLE_LABELS: pl.Int32}, strict=False),
    'a-mapping-beside-its-rows': lambda t: t.with_columns(b=pl.lit('n')),
    'a-column-of-another-name': lambda t: t.rename({t.columns[-1]: 'other'}),
}

#: The labels an update may bring for a dimension, as the new label of each old one. Every table over the dimension
#: follows, and holds its rows once for each of the mappings listed, one after the other.
NEW_LABELS: dict[str, Callable[[list[Any]], list[dict[Any, Any]]]] = {
    'the-last-label-gone': lambda labels: [{label: label for label in labels[:-1]}],
    'the-first-label-gone': lambda labels: [{label: label for label in labels[1:]}],
    'a-label-more': lambda labels: [{label: label for label in labels}, {labels[-1]: _next(labels[-1])}],
    'other-labels': lambda labels: [{label: _next(label) for label in labels}],
}

#: Every change a model takes, by name.
CHANGES = [*NEW_NUMBERS, *NEW_ROWS, *NEW_LABELS]

#: The changes made to a table, whatever dimension it is over.
OF_A_TABLE = NEW_NUMBERS | NEW_ROWS | ODD_TABLES


def _tidy(spec: Spec, sources: Mapping[str, Any]) -> Tables:
    """*sources* as one table each, a label of a dimension with members as one column per member."""
    return {name: table.unnest(cs.struct()) for name, table in sps.tidy(spec, dict(sources)).items()}


def _targets(program: Program, tables: Tables, change: str) -> list[tuple[str, ...]]:
    """What *change* may be made to: a dimension; or a source, and all of them at once."""
    if change in NEW_LABELS:
        own = [name for name, declared in program.dimensions.items() if declared.alias is None and not declared.over]
        return [(name,) for name in own if tables[name].height]
    of = OF_A_TABLE[change]
    names = [name for name, table in tables.items() if of(table).schema != table.schema or not of(table).equals(table)]
    return [(name,) for name in names] + [tuple(names)] * (len(names) > 1)


def _changed(program: Program, tables: Tables, change: str, target: tuple[str, ...]) -> Tables:
    """The sources of *tables* that *change*, made to *target*, gives anew."""
    if change not in NEW_LABELS:
        return {name: OF_A_TABLE[change](tables[name]) for name in target}
    [dimension] = target
    moves, changed = NEW_LABELS[change](tables[dimension][dimension].to_list()), {}
    for source, table in tables.items():
        at = [c for c in table.columns if c != 'value' and _dimension_of(program, source, c) == dimension]
        if at:
            maps_to_it = '.' in source and table.columns[-1] in at
            changed[source] = pl.concat(
                table.with_columns(
                    pl.col(at).replace_strict(move, default=None, return_dtype=table.schema[at[0]])
                ).drop_nulls(at)
                for move in (moves[:1] if maps_to_it else moves)
            )
    return changed


def _dimension_of(program: Program, source: str, column: str) -> str:
    """The dimension whose labels *column* of *source* holds, an alias's being the one it aliases."""
    listed = program.dimension_tables.get(source.partition('.')[0])
    dimension = dict(listed.columns).get(column, column) if listed else column
    return program.dimensions[dimension].alias or dimension


def _longer(program: Program, tables: Tables) -> list[Tables]:
    """Updates of *tables*, one on top of the other, each of which gives another dimension a label more."""
    updates: list[Tables] = []
    for target in _targets(program, tables, 'a-label-more'):
        updates.append(_changed(program, tables, 'a-label-more', target))
        tables = tables | updates[-1]
    return updates


def _drawn(program: Program, now: Tables, change: str, rng: np.random.Generator) -> Tables:
    """An update that makes *change*, and in half of the draws another one with it, to what is drawn at random of *now*."""
    new: Tables = {}
    for name in (change, *rng.choice(CHANGES, size=rng.integers(2))):
        if targets := _targets(program, now | new, name):
            new |= _changed(program, now | new, name, targets[rng.integers(len(targets))])
    return new


type Seen = str | tuple[list[str], tuple[int, int, int], sps.types.Diagnostics]


def _seen(call: Callable[[], sps.types.Model], path: Path) -> Seen:
    """What there is to see of the model *call* gives: the file it writes, each column and row by its name, its size and its diagnostics; or the words *call* is refused in."""
    try:
        model = call()
    except sps.errors.SpecsolveError as refusal:
        return str(refusal)
    size = model.metrics()
    file = model.write(path / 'model.lp', names=size.columns > 0)  # rows with no column cannot be written with names
    return file.read_text().splitlines(), (size.columns, size.rows, size.nonzeros), model.diagnostics()


def _fresh(spec: Spec, sources: Mapping[str, Any], path: Path) -> Seen:
    """What there is to see of a build of *sources*."""
    return _seen(lambda: sps.build(spec, dict(sources)), path)


def _same(got: Seen, want: Seen) -> None:
    """An updated model and a fresh build are refused in the same words, or write the same file and report the same."""
    if isinstance(got, str) or isinstance(want, str):
        assert got == want, 'one of an update and a fresh build is refused, or they are in other words'
        return
    differs = next((pair for pair in itertools.zip_longest(got[0], want[0]) if not _alike(*pair)), None)
    assert differs is None, f'the updated model has {differs[0]!r} where a fresh build has {differs[1]!r}'
    assert got[1] == want[1], 'the update counts other columns, rows or coefficients'
    for name in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
        assert_frame_equal(getattr(got[2], name), getattr(want[2], name), rel_tol=1e-12, abs_tol=0)
    costs, wanted = (seen[2].objective_range or () for seen in (got, want))
    assert costs == pytest.approx(wanted, rel=1e-12), 'the update reports other costs'


def _alike(line: str | None, other: str | None) -> bool:
    """Whether two lines have the same words, a number up to its last bits, as a sum in another order differs in those."""
    if line == other or line is None or other is None:
        return line == other
    words, others = line.split(), other.split()
    return len(words) == len(others) and all(
        a == b or (a[-1].isdigit() and b[-1].isdigit() and float(a) == pytest.approx(float(b), rel=1e-12, abs=0))
        for a, b in zip(words, others, strict=True)
    )


def _solved(spec: Spec, sources: Mapping[str, Any], solver_name: str) -> sps.Result | None:
    """The answer of a solver that loads *sources* anew, or ``None`` where the build or the solver refuses them."""
    try:
        return sps.solve(spec, dict(sources), solver_name=solver_name)
    except sps.errors.SpecsolveError:
        return None


def _answers_as(want: sps.Result, model: sps.types.Model, spec: Spec, solver_name: str) -> None:
    """Solve *model* of *spec*, on the solver it has loaded if it can stay, and find the answer *want*."""
    got = model.solve(solver_name=solver_name)
    assert got.has_primal == want.has_primal, f'{got.termination_condition}, not {want.termination_condition}'
    if want.has_primal:
        objective = pytest.approx(want.objective, rel=1e-6, abs=1e-6)
        assert got.objective == objective, 'the kept solver finds another optimum'
        read = got.evaluate(spec.objective.expression)['value'].to_list()
        assert read == [objective], 'the kept solver has its values at other coordinates'


def _arrays(table: pl.DataFrame) -> dict[str, np.ndarray]:
    """The numbers of *table* as arrays of a caller's: its values, and its labels where it has one column of them, so that no two rows trade places in half."""
    numbers = table.select(cs.numeric() if table.width < 3 else cs.by_name('value', require_all=False))
    return {column.name: column.to_numpy(writable=True) for column in numbers}


def _work(laps: list[tuple[str, str | None]]) -> dict[str, list[str]]:
    """The entries the *laps* of a build name by step, but for those it kept and the steps of no entry."""
    done = {step: [entry or '' for s, entry in laps if s == step] for step, _ in laps}
    return {step: done[step] for step in done if step not in ('kept', 'matrix', 'sink_tables')}


def _reader(table: pl.DataFrame) -> Any:
    """*table* as record batches that can be read once."""
    arrow = pytest.importorskip('pyarrow')
    held = table.to_arrow()
    return arrow.RecordBatchReader.from_batches(held.schema, held.to_batches())


class TestContract:
    class TestAnUpdateAnswersWhatAFreshBuildAnswers:
        @pytest.mark.parametrize(
            ('base', 'change'),
            [
                pytest.param(base, change, id=f'{base}-{change}')
                for bases, changes in ((BASES, CHANGES), (READ_ONE_BY_ONE, ODD_TABLES))
                for base in bases
                for change in changes
            ],
        )
        def test_a_change_made_and_undone(self, base, change, tmp_path) -> None:
            """Every source and every dimension of every model in turn, each with every change."""
            program, tables = to_spec(base.spec).program, _tidy(*base.inputs)
            with sps.build(base.spec, dict(base.sources)) as model:
                before = _seen(lambda: model, tmp_path)
                for target in _targets(program, tables, change):
                    new = _changed(program, tables, change, target)
                    after = _fresh(base.spec, {**base.sources, **new}, tmp_path)
                    _same(_seen(partial(model.update, new), tmp_path), after)
                    model.update({name: tables[name] for name in new})
                _same(_seen(lambda: model, tmp_path), before)

        @pytest.mark.parametrize('change', NEW_LABELS)
        @pytest.mark.parametrize('base', BASES, ids=str)
        def test_new_labels_between_two_updates_of_the_numbers(self, base, change, tmp_path) -> None:
            """The first numbers show the model where each parameter is, and the new labels move it before the second."""
            program, tables = to_spec(base.spec).program, _tidy(*base.inputs)
            [*_, everything] = _targets(program, tables, 'other-numbers') or [()]
            others = _changed(program, tables, 'half-of-them-zero', everything)
            if isinstance(_fresh(base.spec, tables | others, tmp_path), str):
                others = _changed(program, tables, 'other-numbers', everything)
            with sps.build(base.spec, tables) as model:
                for target in _targets(program, tables, change):
                    after = tables | _changed(program, tables, change, target)
                    _seen(partial(model.update, others), tmp_path)
                    _seen(partial(model.update, _changed(program, tables | others, change, target)), tmp_path)
                    numbers = {name: after[name] for name in everything}
                    _same(_seen(partial(model.update, numbers), tmp_path), _fresh(base.spec, after, tmp_path))
                    model.update(tables)

        @pytest.mark.parametrize('change', NEW_LABELS)
        @pytest.mark.parametrize('base', BASES, ids=str)
        def test_new_labels_and_a_table_that_stays_behind(self, base, change, tmp_path) -> None:
            """Each table over them in turn: a row at a label that is gone is refused, and a label without a row reads what `missing:` says."""
            program, tables = to_spec(base.spec).program, _tidy(*base.inputs)
            with sps.build(base.spec, tables) as model:
                for target in _targets(program, tables, change):
                    everything = _changed(program, tables, change, target)
                    for behind in everything.keys() - {*target}:
                        new = {name: table for name, table in everything.items() if name != behind}
                        want = _fresh(base.spec, tables | new, tmp_path)
                        _same(_seen(partial(model.update, new), tmp_path), want)
                        model.update(tables)

        @pytest.mark.parametrize('change', OF_A_TABLE)
        @pytest.mark.parametrize('base', [BENDERS_MASTER, GENERATORS_AT_BUSES], ids=str)
        def test_a_label_more_beside_another_change(self, base, change, tmp_path) -> None:
            """Only what the label added is built, unless a source brings more than its rows."""
            program, tables = to_spec(base.spec).program, _tidy(*base.inputs)
            with sps.build(base.spec, tables) as model:
                for dimension in _targets(program, tables, 'a-label-more'):
                    longer = _changed(program, tables, 'a-label-more', dimension)
                    for target in _targets(program, longer, change):
                        new = longer | _changed(program, longer, change, target)
                        want = _fresh(base.spec, tables | new, tmp_path)
                        _same(_seen(partial(model.update, new), tmp_path), want)
                        model.update(tables)

        def test_changes_of_a_port_one_on_top_of_the_other(self, port, tmp_path) -> None:
            """A model anyone would write takes every change, in an order drawn at random."""
            spec = to_spec(port['spec']).expand()
            first = now = _tidy(spec, port_sources(port['name']))
            rng = np.random.default_rng(0)
            with sps.build(spec, first) as model:
                for change in rng.permutation(CHANGES):
                    new = _drawn(spec.program, now, change, rng)
                    want = _fresh(spec, now | new, tmp_path)
                    _same(_seen(partial(model.update, new), tmp_path), want)
                    now = now | new
                    if isinstance(want, str):
                        model.update(first)
                        now = first

        @pytest.mark.parametrize('base', BASES, ids=str)
        def test_a_solver_that_stays_loaded(self, base, solver_name) -> None:
            """Labels one dimension after the other gains, first with no solve between, then with one after each and then beside new numbers for every source; then new numbers for every source at once, values at other rows of a source or new labels for a dimension, and the old ones again, a solve after each."""
            spec, now = base.spec, _tidy(*base.inputs)
            before = _solved(spec, now, solver_name)
            if before is None:
                pytest.skip(f'{solver_name} does not take {base}')
            program = to_spec(spec).program
            with sps.build(spec, now) as model:
                _answers_as(before, model, spec, solver_name)
                for solves_each in (False, True):
                    for more in _longer(program, now):
                        if longer := _solved(spec, now | more, solver_name):
                            model.update(more)
                            now, before = now | more, longer
                            if solves_each:
                                _answers_as(before, model, spec, solver_name)
                    _answers_as(before, model, spec, solver_name)
                for more in _longer(program, now):
                    [*_, everything] = _targets(program, now | more, 'other-numbers') or [()]
                    new = more | _changed(program, now | more, 'other-numbers', everything)
                    if longer := _solved(spec, now | new, solver_name):
                        model.update(new)
                        now, before = now | new, longer
                        _answers_as(before, model, spec, solver_name)
                for change in [*NEW_NUMBERS, 'values-that-swap-places', 'values-of-the-next-row', *NEW_LABELS]:
                    targets = _targets(program, now, change)
                    for target in targets[-1:] if change in NEW_NUMBERS else targets:
                        new = _changed(program, now, change, target)
                        if after := _solved(spec, now | new, solver_name):
                            model.update(new)
                            _answers_as(after, model, spec, solver_name)
                            model.update({name: now[name] for name in new})
                            _answers_as(before, model, spec, solver_name)

        @pytest.mark.parametrize('base', BASES, ids=str)
        def test_parameters_that_take_turns(self, base, solver_name, tmp_path) -> None:
            """New numbers for one after the other and then the next, read by a solver and by a file only once each has had its turn."""
            spec, now = base.spec, _tidy(*base.inputs)
            if (answer := _solved(spec, now, solver_name)) is None:
                pytest.skip(f'{solver_name} does not take {base}')
            program = to_spec(spec).program
            with sps.build(spec, now) as model:
                _answers_as(answer, model, spec, solver_name)
                for change in ('other-numbers', 'values-that-swap-places', 'half-of-them-zero', 'other-numbers'):
                    for target in reversed(_targets(program, now, change)):
                        new = _changed(program, now, change, target) if target[0] in program.parameters else {}
                        if new and (after := _solved(spec, now | new, solver_name)):
                            model.update(new)
                            now, answer = now | new, after
                    _answers_as(answer, model, spec, solver_name)
                    _same(_seen(lambda: model, tmp_path), _fresh(spec, now, tmp_path))

        @pytest.mark.parametrize('base', BASES, ids=str)
        def test_arrays_filled_again_after_they_were_passed(self, base, tmp_path) -> None:
            """A caller may write into every array it passed: the model has the numbers of those it is passed again, and no others."""
            now = _tidy(*base.inputs)
            arrays = {name: _arrays(table) for name, table in now.items()}
            passed = {name: table.with_columns(**arrays[name]) for name, table in now.items()}
            with sps.build(base.spec, now) as model:
                model.update(passed)
                for array in [array for of in arrays.values() for array in of.values()]:
                    array[:] = array[::-1].copy()
                filled = {name: table.with_columns(cs.by_name(*arrays[name]).reverse()) for name, table in now.items()}
                for again in [*([name] for name in to_spec(base.spec).program.parameters), [*now]]:
                    now = now | {name: filled[name] for name in again}
                    want = _fresh(base.spec, now, tmp_path)
                    _same(_seen(partial(model.update, {name: passed[name] for name in again}), tmp_path), want)

    class TestWhichUpdatesAreFast:
        """`docs/howto/faster.md` says what each kind of update builds, and which loads the solver again."""

        @pytest.mark.parametrize(
            ('base', 'target', 'change', 'does', 'loads'),
            [
                pytest.param(KINDS_OF_UPDATE, ['cap'], 'other-numbers', {'revalued': ['product']}, 1, id='a factor'),
                pytest.param(
                    KINDS_OF_UPDATE, ['cap', 'avail'], 'other-numbers', {'revalued': ['product']}, 1, id='two factors'
                ),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['xbar'],
                    'other-numbers',
                    {'revalued': ['objective']},
                    1,
                    id='a parameter times itself',
                ),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['per_eff'],
                    'other-numbers',
                    {'revalued': ['inverse']},
                    1,
                    id='the inverse of a divisor',
                ),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['per_eff'],
                    'half-of-them-zero',
                    {'revalued': ['inverse']},
                    2,
                    id='a coefficient at zero',
                ),
                pytest.param(KINDS_OF_UPDATE, ['eff'], 'other-numbers', {'revalued': ['divided']}, 1, id='a divisor'),
                pytest.param(KINDS_OF_UPDATE, ['dev'], 'other-numbers', {'revalued': ['objective']}, 1, id='a power'),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['cap'],
                    'rows-in-another-order',
                    {'constraints': ['product']},
                    1,
                    id='rows in another order',
                ),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['on'],
                    'other-numbers',
                    {},
                    1,
                    id='a parameter a where reads, which holds as before',
                ),
                pytest.param(
                    KINDS_OF_UPDATE,
                    ['on'],
                    'half-of-them-zero',
                    {'variables': ['q'], 'objective': ['']},
                    2,
                    id='a parameter a where reads',
                ),
                pytest.param(
                    BENDERS_MASTER, ['fcut'], 'a-label-more', {'constraints': ['feasibility_cut']}, 2, id='rows more'
                ),
                pytest.param(
                    BENDERS_MASTER,
                    ['generator'],
                    'a-label-more',
                    {'variables': ['cap'], 'constraints': ['feasibility_cut', 'optimality_cut'], 'objective': ['']},
                    2,
                    id='columns more',
                ),
                pytest.param(
                    BENDERS_MASTER,
                    ['cut'],
                    'the-last-label-gone',
                    {'constraints': ['optimality_cut']},
                    2,
                    id='a label less',
                ),
                pytest.param(
                    STORAGE, ['snapshot'], 'other-labels', {}, 1, id='a window that moves to the numbers it had'
                ),
                pytest.param(
                    SCALED_SQUARE,
                    ['eff'],
                    'other-numbers',
                    {'revalued': ['curved']},
                    2,
                    id='a coefficient of a quadratic constraint',
                ),
                pytest.param(
                    SCALED_SQUARE,
                    ['eff'],
                    'half-of-them-zero',
                    {'revalued': ['curved']},
                    2,
                    id='a coefficient of a quadratic constraint at zero',
                ),
            ],
        )
        def test_each_kind_of_update_does_the_work_the_page_says(self, base, target, change, does, loads) -> None:
            """After the first new numbers of every parameter, new numbers are written into the entries that have them, and only what may have others of its rows, columns or terms is built."""
            solver_name = 'gurobi' if base is SCALED_SQUARE else 'highs'
            program, tables = to_spec(base.spec).program, _tidy(*base.inputs)
            with sps.build(*base.inputs) as model:
                if solver_name == 'gurobi':
                    pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
                [*_, everything] = _targets(program, tables, 'other-numbers')
                others = _changed(program, tables, 'other-numbers', everything)
                model.update(others).update({name: tables[name] for name in others})
                model.solve(solver_name=solver_name)
                since = model.timings().height
                model.update(_changed(program, tables, change, tuple(target)))
                rows = model.timings().slice(since).filter(phase='build').select('step', 'entry').rows()
                model.solve(solver_name=solver_name)
                assert model.metrics().solver_instances == loads, 'the page says which updates load the solver again'
            assert _work(rows) == does

        def test_the_first_new_numbers_of_a_parameter_build_what_reads_it_and_the_next_are_written_in(self) -> None:
            """A build reads no value by row, so the first new numbers build the entry by row, once, and the solver takes them as numbers (#2552)."""
            program, tables = to_spec(KINDS_OF_UPDATE.spec).program, _tidy(*KINDS_OF_UPDATE.inputs)
            first = _changed(program, tables, 'other-numbers', ('cap',))
            with sps.build(*KINDS_OF_UPDATE.inputs) as model:
                model.solve()
                done = []
                for numbers in (first, {'cap': tables['cap']}, first):
                    since = model.timings().height
                    model.update(numbers).solve()
                    done.append(
                        _work(model.timings().slice(since).filter(phase='build').select('step', 'entry').rows())
                    )
                assert model.metrics().solver_instances == 1, (
                    'an entry built with the rows and columns it had loads nothing'
                )
            assert done == [{'constraints': ['product']}, {'revalued': ['product']}, {'revalued': ['product']}], (
                'built by row once, then its numbers are read'
            )

    class TestAnUpdateRefusesWhatAFreshBuildRefuses:
        @pytest.mark.parametrize('updates', [1, 2], ids=['the first update of the row', 'a later one'])
        @pytest.mark.parametrize(
            ('row', 'b'),
            [
                pytest.param('x >= b / a', (2.0, 0.5, 8.0), id='a constant divided by a value that is now zero'),
                pytest.param('x >= 0 * b / a', (2.0, 0.5, 8.0), id='a zero the model wrote, divided so'),
                pytest.param('(b / a) * x >= 1', (0.0, 0.5, 8.0), id='a coefficient left out as zero, divided so'),
                pytest.param('(b * x) / a >= 1', (0.0, 0.5, 8.0), id='a term left out as zero, divided so'),
                pytest.param('0 * x / a >= 1', (2.0, 0.5, 8.0), id='a term the model wrote a zero before, divided so'),
                pytest.param(
                    'x / (b / a) >= 1', (2.0, 0.5, 8.0), id='a variable over a quotient whose divisor is now zero'
                ),
                pytest.param(
                    'x >= shift(b, along=t, offset=1, edge=0) / a',
                    (2.0, 0.5, 8.0),
                    id='the zero a shift writes at its edge, divided so',
                ),
            ],
        )
        def test_a_number_a_zero_divisor_leaves_undefined(self, row, b, updates) -> None:
            """A zero divisor leaves a number that is not finite, in a build's words, also where the row was left out as a zero, and whether the update builds the row or reads its numbers (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'a': {'dims': ['t']}, 'b': {'dims': ['t']}},
                    'constraints': {'row': {'dims': ['t'], 'expression': row}},
                },
            )
            t = pl.DataFrame({'t': [0, 1, 2]})
            given = {'t': t, 'b': t.with_columns(value=pl.Series(b))}
            steps = [(1.0, 2.0, 4.0), (3.0, 2.0, 4.0), (0.0, 2.0, 4.0)][-1 - updates :]
            first, *others = ({'a': t.with_columns(value=pl.Series(a))} for a in steps)
            with pytest.raises(sps.errors.DataError, match='not finite where the model divides by') as built:
                sps.build(spec, given | others[-1])
            with sps.build(spec, given | first) as model, pytest.raises(sps.errors.DataError) as updated:
                for numbers in others:
                    model.update(numbers)
            assert str(updated.value) == str(built.value)

    class TestTheShapeIsReadOffTheBuiltModel:
        def test_a_condition_that_removes_a_column_removes_it_from_the_shape(self) -> None:
            """The shape is read off the built model, so a condition that admits other coordinates changes the counts with it."""
            sources = {
                'snapshot': [0, 1, 2, 3],
                'generator': ['wind', 'solar', 'gas'],
                'p_max': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [100.0, 60.0, 0.0]}),
                'cost': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [1.0, 2.0, 50.0]}),
                'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [40.0, 80.0, 55.0, 95.0]}),
            }
            with sps.build(DISPATCH_YAML, sources) as model:
                assert model.metrics().columns == 8, 'gas has no capacity, so p is wind and solar over four snapshots'

    class TestAnAnswerIsItsOwn:
        def test_an_answer_from_before_an_update_keeps_reading(self) -> None:
            """A result owns its read-back, so neither an update nor another result's `close` expires it."""
            with sps.build(*KINDS_OF_UPDATE.inputs) as model:
                before = model.solve()
                kept, prices = before.primal('p'), before.dual('divided')
                after = model.update({'per_eff': 9.0, 'xbar': 4.0}).solve()
                assert after.objective != before.objective, 'the update moves the optimum, so the two answers differ'
                assert before.primal('p').equals(kept)
                assert before.dual('divided').equals(prices)
                before.close()
                assert after.primal('p').height == kept.height, 'the later answer still reads'


class TestRefusals:
    class TestAnUpdateNamesWhatItChanges:
        def test_a_name_the_model_does_not_declare_is_refused_before_anything_changes(self) -> None:
            """A name nothing reads is the one failure a driver cannot see."""
            with sps.build(*KINDS_OF_UPDATE.inputs) as model:
                was = model.solve().objective
                with pytest.raises(sps.errors.DataError, match='capp'):
                    model.update({'capp': 1.0, 'cap': 0.0})
                assert model.solve().objective == was, 'the `cap` beside it was not taken either'

        @pytest.mark.parametrize(
            ('labels', 'values', 'refused'),
            [
                pytest.param(['a', 'b'], [1.5, 2.5], "'most' is declared 'int'", id='values-of-another-type'),
                pytest.param(['a', 'b', 'c'], [2, 4], 'no row at g=c', id='short-of-a-new-label'),
                pytest.param(['a'], [2, 4], "not 'g' labels: 'b'", id='a-label-that-is-gone'),
            ],
        )
        def test_a_table_at_the_coordinates_it_had_is_refused_as_a_build_refuses_it(
            self, labels, values, refused
        ) -> None:
            """The table before passed at those coordinates, which says nothing about its values or the dimension beside it."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'most': {'dims': ['g'], 'dtype': 'int'}},
                    'variables': {'x': {'bounds': {'upper': 'most'}}},
                },
            )
            g = ['a', 'b']
            with sps.build(spec, {'g': g, 'most': pl.DataFrame({'g': g, 'value': [1, 2]})}) as model:
                change = {'g': labels, 'most': pl.DataFrame({'g': g, 'value': values})}
                with pytest.raises(sps.errors.DataError, match=refused):
                    model.update(change)

        @pytest.mark.parametrize(
            'cap',
            [
                pytest.param([1.0], id='a-value-short'),
                pytest.param([1.0, None], id='a-value-missing'),
                pytest.param([1.0, float('nan')], id='not-a-number'),
                pytest.param([1.0, float('inf')], id='infinite'),
                pytest.param([True, False], id='booleans'),
                pytest.param(['1', '2'], id='words'),
                pytest.param([1, 2], id='whole-numbers'),
                pytest.param({'a': 1.0}, id='a-label-short'),
                pytest.param({'a': 1.0, 'z': 2.0}, id='a-label-the-dimension-lacks'),
                pytest.param({'b': 2.0, 'a': 1.0}, id='labels-in-another-order'),
                pytest.param(3.0, id='one-number'),
            ],
        )
        def test_values_without_a_table_are_read_as_a_build_reads_them(self, cap, tmp_path) -> None:
            """A list, a mapping or a number in the place of the table before is refused, or taken, as a build does."""
            spec, sources = KINDS_OF_UPDATE.inputs
            with sps.build(spec, sources) as model:
                want = _fresh(spec, {**sources, 'cap': cap}, tmp_path)
                _same(_seen(partial(model.update, {'cap': cap}), tmp_path), want)

        def test_a_refused_update_leaves_nothing_to_solve(self) -> None:
            """Half an update is no model, so the next call says that there is none."""
            with sps.build(*KINDS_OF_UPDATE.inputs) as model:
                model.solve()
                with pytest.raises(sps.errors.DataError, match='eff'):
                    model.update({'eff': 0.0})
                with pytest.raises(sps.errors.SpecsolveError, match='no built model to hand over'):
                    model.solve()


class TestEdgeCases:
    class TestAZeroThatMovesToAnotherRow:
        def test_the_coefficient_follows_it(self, solver_name, tmp_path) -> None:
            """The rows have one column and as many coefficients as before, so only the rows they are in tell the two apart."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'a': {'dims': ['t']}, 'need': {'dims': ['t']}},
                    'variables': {'x': {'dims': []}},
                    'constraints': {'enough': {'dims': ['t'], 'expression': 'a * x >= need'}},
                    'objective': {'expression': 'x'},
                },
            )

            def given(**values: list[float]) -> Tables:
                return {name: pl.DataFrame({'t': [0, 1, 2], 'value': of}) for name, of in values.items()}

            sources = {'t': [0, 1, 2]} | given(a=[1.0, 1.0, 0.0], need=[1.0, -5.0, -5.0])
            with sps.build(spec, sources) as model:
                model.solve(solver_name=solver_name)
                steps = (([2.0, 1.0, 0.0], 1), ([1.0, 0.0, 3.0], 2), ([4.0, 0.0, 5.0], 2), ([1.0, 2.0, 0.0], 3))
                for a, loads in steps:
                    want = _fresh(spec, sources | given(a=a), tmp_path)
                    _same(_seen(partial(model.update, given(a=a)), tmp_path), want)
                    solved = model.solve(solver_name=solver_name)
                    assert solved.objective == pytest.approx(1 / a[0]), 'the first row alone holds x up'
                    assert model.metrics().solver_instances == loads, (
                        'the solver is loaded again only where the zero moved'
                    )

    class TestASourceIsReadWhenItIsPassed:
        @pytest.mark.parametrize('name', ['cut', 'most'], ids=['labels', 'a-table'])
        def test_an_update_keeps_a_source_that_can_be_read_once(self, name) -> None:
            """The build spent the iterator of labels or the reader of record batches it was given."""
            spec, sources = KINDS_OF_UPDATE.inputs
            once = {'cut': lambda: iter([1, 2]), 'most': lambda: _reader(sources['most'])}[name]
            with sps.build(spec, {**sources, name: once()}) as model, sps.build(spec, sources) as same:
                change = {'eff': sources['eff'].with_columns(value=pl.col('value') * 2)}
                assert model.update(change).solve().objective == same.update(change).solve().objective

        @pytest.mark.parametrize('order', [['a', 'b'], ['b', 'a']], ids=['the-rows-it-had', 'in-another-order'])
        def test_a_lazy_table_is_collected_once(self, order, tmp_path) -> None:
            """An update may find its rows in another order, and has no second reading of a source that can be read once (#2532)."""
            spec, sources = KINDS_OF_UPDATE.inputs
            cap = pl.DataFrame({'unit': order, 'value': [1.0, 2.0]})
            reads: list[pl.DataFrame] = []
            lazy = pl.defer(lambda: reads.append(cap) or cap, schema=cap.schema)
            with sps.build(spec, sources) as model:
                want = _fresh(spec, {**sources, 'cap': cap}, tmp_path)
                _same(_seen(partial(model.update, {'cap': lazy}), tmp_path), want)
            assert len(reads) == 1, 'the update collects the table it is passed once'

        @pytest.mark.parametrize('labels', [[2, 1], [1]], ids=['reordered', 'short-of-a-label'])
        def test_a_file_written_again_is_read_once_its_name_is_passed(self, labels, tmp_path) -> None:
            """The path is the one the model was built from, and `most` over its labels was not passed."""
            spec, sources = KINDS_OF_UPDATE.inputs
            path = tmp_path / 'cut.parquet'
            pl.DataFrame({'cut': [1, 2]}).write_parquet(path)
            with sps.build(spec, {**sources, 'cut': path}) as model:
                pl.DataFrame({'cut': labels}).write_parquet(path)
                eff = {'eff': sources['eff'].with_columns(value=pl.col('value') * 2)}
                before = _fresh(spec, {**sources, **eff}, tmp_path)
                _same(_seen(partial(model.update, eff), tmp_path), before)
                after = _fresh(spec, {**sources, **eff, 'cut': labels}, tmp_path)
                _same(_seen(partial(model.update, {'cut': path}), tmp_path), after)

    class TestAModelWithNoCoefficient:
        @pytest.mark.filterwarnings('ignore:HiGHS drops')
        @pytest.mark.parametrize('eff', [0.0, 1e-13], ids=['all-zero', 'all-too-small-to-keep'])
        def test_it_ends_on_a_basis_and_the_next_load_starts_from_it(self, eff, solver_name) -> None:
            """Asked which variables are basic in such a model, HiGHS crashed the process (#2507)."""

            def sources(*price: float) -> Tables:
                t = pl.DataFrame({'t': range(len(price))})
                numbers = {'eff': pl.lit(eff), 'need': pl.lit(-1.0), 'price': pl.Series(price)}
                return {'t': t} | {name: t.with_columns(value=of_each) for name, of_each in numbers.items()}

            spec = named_spec(
                'over_t',
                {
                    'parameters': {name: {'dims': ['t']} for name in ('eff', 'need', 'price')},
                    'constraints': {'served': {'dims': ['t'], 'expression': 'eff * x >= need'}},
                    'objective': {'expression': 'sum(price * x)'},
                },
            )
            with sps.build(spec, sources(1.0, -1.0)) as model:
                before = model.solve(solver_name=solver_name, outputs={'basis'})
                statuses = [
                    t['value'].to_list() for t in (before.variable_basis('x'), before.constraint_basis('served'))
                ]
                assert statuses == [['at_lower', 'at_upper'], ['basic', 'basic']], 'each column at its cheaper bound'
                after = model.update(sources(1.0, -1.0, -1.0)).solve(solver_name=solver_name)
                assert after.objective == -20.0
                assert model.metrics().solver_instances == 2, 'a row more loads the solver again, from that basis'

    class TestABasisCrossoverLeft:
        def test_the_next_load_starts_from_it(self) -> None:
            """Interior point ends on it where presolve is off, and HiGHS crashed the process when asked which variables are basic (#2507)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'share': {'dims': ['t']}},
                    'constraints': {'capped': {'dims': ['t'], 'expression': 'share * x <= 4'}},
                    'objective': {'sense': 'maximize'},
                },
            )
            options = {'solver': 'ipm', 'presolve': 'off'}
            with sps.build(spec, {'t': [0, 1], 'share': [1.0, 0.0]}) as model:
                model.solve(solver_options=options)
                got = model.update({'share': [1.0, 1.0]}).solve(solver_options=options).objective
                assert model.metrics().solver_instances == 2, 'a zero that goes loads the solver again'
            assert got == pytest.approx(8.0), 'both steps are capped at 4'
