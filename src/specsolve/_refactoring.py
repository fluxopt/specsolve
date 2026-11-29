"""Checks that a refactored spec still means what the spec it replaces meant, at three strengths.

Every check renames the old spec first, with `mathspec.rename`, so that the
two specs, their data and every failure speak the new names. A build is
compared by entry and coordinate, never by solver index, because a
refactor may build the same model in another order.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from mathspec import rename

from specsolve._api import build, tidy
from specsolve._collect import collected
from specsolve._inputs import as_program, as_spec
from specsolve._messages import coordinate_expr
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sampling import Plan, applied, describe, plans
from specsolve.errors import DataError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from mathspec.program import Program
    from mathspec.spec import Spec

    from specsolve._answer.result import Result
    from specsolve._api import Model
    from specsolve._engine.assembly import BuiltModel
    from specsolve._engine.indices import Indexed
    from specsolve._inputs import Source, SpecLike

    type Observable = str | tuple[str, str]
    type ColumnMap = Callable[[str, pl.DataFrame], tuple[str, pl.DataFrame]]
    type AfterSources = Mapping[str, Source] | Callable[[dict[str, Source]], Mapping[str, Source]]

#: How many differences a failure spells out before it counts the rest.
_SHOWN = 20

#: How many rows that differ a failure reads to spell out its lines; it counts the rest.
_READ = 200

#: The sections whose entries a build turns into columns or rows.
_BUILT = ('variables', 'constraints')


def assert_spec_equal(before: SpecLike, after: SpecLike, *, names: Mapping[str, str] | None = None) -> None:
    """Assert that *after* is *before* under new names, and otherwise states the same thing.

    No data is needed. The two specs are compared in the canonical form, so
    the order of entries, keys and the factors of a product do not count,
    and neither do comments. A merge or a removal always changes the spec, so
    check one with [`assert_build_equal`][specsolve.testing.assert_build_equal].

    Args:
        before: The spec before the refactor.
        after: The spec after it.
        names: Each old name the refactor changed, mapped to its new name, as
            `mathspec.rename` takes it.

    Raises:
        AssertionError: The two specs differ. The message is the diff of their
            canonical forms, in the new names.
        LanguageError: A spec does not load, or *names* is a map
            `mathspec.rename` refuses.
    """
    renamed = rename(as_spec(before), names or {}).to_yaml(canonical=True)
    written = as_spec(after).to_yaml(canonical=True)
    if renamed != written:
        diff = difflib.unified_diff(
            renamed.splitlines(keepends=True), written.splitlines(keepends=True), 'before, renamed', 'after'
        )
        raise AssertionError('the two specs differ, in the new names:\n' + ''.join(diff))


def assert_build_equal(
    before: SpecLike,
    after: SpecLike,
    sources: Mapping[str, Source],
    *,
    names: Mapping[str, str] | None = None,
    columns: ColumnMap | None = None,
    removed: Collection[str] = (),
    after_sources: AfterSources | None = None,
    samples: int = 20,
    seed: int = 0,
    rtol: float = 1e-9,
) -> None:
    """Assert that the two specs build the same model on *sources*, and on samples of it.

    A column is matched by its variable and coordinate, and compared by its
    bounds, its domain and its objective coefficient. A row is matched by
    what it holds: its sense and the columns of its terms. Two matched rows
    are compared by their right-hand side and coefficients. So the names of
    the constraints do not count: a constraint renamed, split by ``where:``
    or merged into one with ``cases:`` builds the same rows. Solver order
    does not count either. A row is read with all its terms on the left and
    a ``>=`` row as a negated ``<=``, and an equality with its first term
    positive, so a comparison written the other way round builds the same
    row. No solver runs.

    The specs are compared on *sources*, then on *samples* copies of it. A
    copy the old spec refuses is skipped.

    Hypothesis draws each copy from *sources*: a dimension keeps a subset
    of its labels, or an ordered one a window of them; a float parameter is
    scaled as a whole or row by row, from half to double, with some rows set
    to 0; a parameter or relation whose ``missing:`` allows it loses rows.
    Integer and boolean values stay as given. A failing copy is shrunk to
    the fewest and smallest changes that still fail, and the failure prints
    them with the tables they changed. Samples need the ``testing`` extra.

    Args:
        before: The spec before the refactor.
        after: The spec after it.
        sources: The data both specs are built on, by old names. A key that
            *names* renames is renamed with it.
        names: Each old name the refactor changed, mapped to its new name, as
            `mathspec.rename` takes it.
        columns: Where each column of the old spec stands in the new one,
            where the refactor changed more than names: a function called
            once per variable of the old spec, after *names*, with the
            variable's name and its coordinates as a table, one row per
            column. It returns the name of the variable in the new spec and
            the new coordinates, one row per row it was given.
        removed: Entries the refactor deletes, by their names after *names*.
            A removed constraint's rows and a removed variable's columns are
            not compared, and a removed parameter's source is not handed to
            *after*. A coefficient of a removed variable in a row both specs
            build still counts.
        after_sources: The data *after* is built on, where the refactor
            changed its shape: a function from the renamed *sources* to it,
            which each sample is passed through too, or a mapping when
            *samples* is 0. Without one, *after* gets the renamed *sources*
            less the removed entries.
        samples: How many copies of *sources* to compare on as well; 0
            compares on *sources* alone and needs no extra.
        seed: Which copies: the same seed draws the same ones.
        rtol: How far two numbers may differ, relative to the larger one.

    Raises:
        AssertionError: The builds differ on *sources* or on a sample, each
            difference listed in the new names, with the sample that shows
            it. Also when an entry both specs declare, and the refactor
            changed, builds no column or no row on *sources*, when the new
            spec refuses a sample the old one builds, and when more copies
            are skipped than compared.
        ValueError: A name in *removed* that the specs do not declare where
            it says, a mapping as *after_sources* with *samples* above 0, or
            a *columns* that maps two columns to one or returns another
            number of coordinates than it was given.
        ImportError: *samples* is above 0 and Hypothesis, the ``testing``
            extra, is not installed.
    """
    pair = _paired(before, after, names, removed, after_sources, samples)

    def compare(old_model: Model, new_model: Model) -> list[str]:
        old = _Named.of(old_model._standing('to compare'), columns).without(pair.removed)
        return old.differences(_Named.of(new_model._standing('to compare')), rtol)

    _checked(pair, sources, samples, seed, 'the two specs build different models', compare, _hint(pair))


def assert_answer_equal(
    before: SpecLike,
    after: SpecLike,
    sources: Mapping[str, Source],
    *,
    names: Mapping[str, str] | None = None,
    removed: Collection[str] = (),
    after_sources: AfterSources | None = None,
    observe: Iterable[Observable] = (),
    samples: int = 20,
    seed: int = 0,
    rtol: float = 1e-9,
    solver_name: str = 'highs',
    solver_options: Mapping[str, object] | None = None,
) -> None:
    """Assert that the two specs solve to the same answer on *sources*, and on samples of it.

    Both specs are built and solved, and on *sources* both must reach an
    optimum. The objectives must agree, and so must each quantity in
    *observe* at every coordinate. Primal values are compared only where
    *observe* names them, because an optimum need not be unique.

    The specs are then solved on *samples* copies of *sources*. On a copy
    the two must end the same way, and agree where both reach an optimum. A
    copy the old spec refuses, or on which neither spec reaches an optimum,
    is skipped.

    Hypothesis draws each copy from *sources*: a dimension keeps a subset
    of its labels, or an ordered one a window of them; a float parameter is
    scaled as a whole or row by row, from half to double, with some rows set
    to 0; a parameter or relation whose ``missing:`` allows it loses rows.
    Integer and boolean values stay as given. A failing copy is shrunk to
    the fewest and smallest changes that still fail, and the failure prints
    them with the tables they changed. Samples need the ``testing`` extra.

    Args:
        before: The spec before the refactor.
        after: The spec after it.
        sources: The data both specs are solved on, by old names. A key that
            *names* renames is renamed with it.
        names: Each old name the refactor changed, mapped to its new name, as
            `mathspec.rename` takes it.
        removed: Entries the refactor deletes, by their names after *names*.
            A removed parameter's source is not handed to *after*.
        after_sources: The data *after* is solved on, where the refactor
            changed its shape: a function from the renamed *sources* to it,
            which each sample is passed through too, or a mapping when
            *samples* is 0. Without one, *after* gets the renamed *sources*
            less the removed entries.
        observe: What else must agree: a name or an expression in the new
            names, which [`evaluate`][specsolve.types.Result.evaluate] reads
            from both answers, or a pair of expressions, the first read from
            the old answer and the second from the new one.
        samples: How many copies of *sources* to solve on as well; 0 solves
            on *sources* alone and needs no extra.
        seed: Which copies: the same seed draws the same ones.
        rtol: How far two numbers may differ, relative to the larger one. A
            mixed-integer model wants at least the solver's relative gap.
        solver_name: The solver both specs are solved with.
        solver_options: Options for that solver, passed to both solves.

    Raises:
        AssertionError: The answers differ on *sources* or on a sample, each
            difference listed in the new names, with the sample that shows
            it. Also when both solves on *sources* end without an optimum,
            when an entry the refactor changed builds no column or no row on
            *sources*, when the new spec refuses a sample the old one
            builds, and when more copies are skipped than compared.
        ValueError: A name in *removed* that the old spec does not declare,
            or that the new spec still declares, or a mapping as
            *after_sources* with *samples* above 0.
        ImportError: *samples* is above 0 and Hypothesis, the ``testing``
            extra, is not installed.
    """
    pair = _paired(before, after, names, removed, after_sources, samples)

    def compare(old_model: Model, new_model: Model) -> list[str] | str:
        with (
            old_model.solve(solver_name, solver_options=solver_options) as old,
            new_model.solve(solver_name, solver_options=solver_options) as new,
        ):
            return _answer_differences(old, new, observe, rtol)

    _checked(pair, sources, samples, seed, 'the two specs solve to different answers', compare, '')


def _checked(
    pair: _Pair,
    sources: Mapping[str, Source],
    samples: int,
    seed: int,
    head: str,
    compare: Callable[[Model, Model], list[str] | str],
    hint: str,
) -> None:
    """Compare the two builds on *sources*, then on each sample, and fail at the first difference.

    *compare* returns the differences, or the reason a pair says nothing,
    such as two solves with no optimum. That reason fails on *sources* and
    skips a sample. Samples are drawn from the old spec as the caller
    wrote it, so a failure shows a sample under the caller's own names.
    """
    old_sources, new_sources = pair.sources_for(sources)
    with build(pair.before, old_sources) as old_model, build(pair.after, new_sources) as new_model:
        _refuse_vacuous(pair, old_model, new_model)
        found = compare(old_model, new_model)
    if isinstance(found, str):
        raise AssertionError(
            f'{found}, so there is no optimum to compare and the check proves nothing. '
            'Pass data on which both specs solve to optimality.'
        )
    if found:
        raise AssertionError(_failure(head, found, hint))
    if samples:
        _over_samples(pair, sources, samples, seed, head, compare, hint)


def _over_samples(
    pair: _Pair,
    sources: Mapping[str, Source],
    samples: int,
    seed: int,
    head: str,
    compare: Callable[[Model, Model], list[str] | str],
    hint: str,
) -> None:
    """Compare the two builds on *samples* copies of *sources* that Hypothesis draws, and shrink the first failure.

    A copy the old spec refuses, or that *compare* says nothing about, is
    counted as skipped and passes, rather than rejected: Hypothesis draws a
    replacement for each rejection, so a run would take as long as the data
    makes it, and "too many skipped" could never be said. Hypothesis keeps
    no database, so the same seed draws the same copies on every run. Every
    health check is off, because a build is slow by Hypothesis's measure.
    """
    try:
        import hypothesis
    except ImportError:
        raise ImportError(
            'samples= needs the [testing] extra (hypothesis): pip install "specsolve[testing]", or pass samples=0.'
        ) from None
    from hypothesis import HealthCheck, Phase

    program = as_program(pair.original)
    tables = tidy(pair.original, sources)
    compared = skipped = 0

    @hypothesis.seed(seed)
    @hypothesis.settings(
        max_examples=samples,
        database=None,
        deadline=None,
        phases=(Phase.generate, Phase.shrink),
        suppress_health_check=list(HealthCheck),
        print_blob=False,
    )
    @hypothesis.given(plans(program, tables))
    def check(plan: Plan) -> None:
        nonlocal compared, skipped
        drawn, said = applied(plan, program, tables)
        where = describe(said, drawn)
        old_sources, new_sources = pair.sources_for(drawn)
        try:
            old_model = build(pair.before, old_sources)
        except DataError:
            skipped += 1
            return
        with old_model:
            try:
                new_model = build(pair.after, new_sources)
            except DataError as refused:
                raise AssertionError(f'the new spec refuses a sample the old spec builds:\n{refused}{where}') from None
            with new_model:
                found = compare(old_model, new_model)
        if isinstance(found, str):
            skipped += 1
            return
        if found:
            raise AssertionError(_failure(f'{head} on a sample of the data', found, hint + where))
        compared += 1

    check()
    if skipped > compared:
        raise AssertionError(
            f'{skipped} of {compared + skipped} samples were skipped, because the old spec refused them or neither '
            'spec reached an optimum on them, so the samples show little. Pass sources whose values stay meaningful '
            'from half to double, or samples=0.'
        )


@dataclass(frozen=True)
class _Pair:
    """The two specs in the new names, and how the old data becomes the data of each."""

    original: Spec
    """The old spec as the caller wrote it, which samples are drawn from."""

    before: Spec
    after: Spec
    names: Mapping[str, str]
    removed: frozenset[str]
    after_sources: AfterSources | None

    def sources_for(self, sources: Mapping[str, Source]) -> tuple[dict[str, Source], Mapping[str, Source]]:
        """*sources* under the new names for the old spec, and the data the new spec takes in their place."""
        renamed = {self.names.get(key) or key: value for key, value in sources.items()}
        if self.after_sources is None:
            return renamed, {key: value for key, value in renamed.items() if key not in self.removed}
        if callable(self.after_sources):
            return renamed, self.after_sources(dict(renamed))
        return renamed, self.after_sources


def _paired(
    before: SpecLike,
    after: SpecLike,
    names: Mapping[str, str] | None,
    removed: Collection[str],
    after_sources: AfterSources | None,
    samples: int,
) -> _Pair:
    """Rename the old spec, and refuse a removal the two specs do not show or data a sample cannot follow."""
    names = names or {}
    original = as_spec(before)
    old = rename(original, names)
    new = as_spec(after)
    old_names, new_names = _declared(old), _declared(new)
    for name in removed:
        if name not in old_names:
            raise ValueError(f"removed names '{name}', which the old spec does not declare, after names=.")
        if name in new_names:
            raise ValueError(f"removed names '{name}', which the new spec still declares.")
    if samples and after_sources is not None and not callable(after_sources):
        raise ValueError(
            'after_sources= is a mapping, so a sample of the old data has no counterpart for the new spec. '
            'Pass a function from the renamed old data to the new, or samples=0.'
        )
    return _Pair(original, old, new, names, frozenset(removed), after_sources)


def _declared(spec: Spec) -> set[str]:
    """Every name *spec* declares in a section of named entries."""
    return {
        name
        for section in spec.to_dict().values()
        if isinstance(section, Mapping)
        for name, entry in section.items()
        if isinstance(entry, Mapping)
    }


def _entries(spec: Spec, section: str) -> dict[str, object]:
    """The entries of one section, as the spec writes them."""
    held = spec.to_dict().get(section)
    return dict(held) if isinstance(held, Mapping) else {}


def _refuse_vacuous(pair: _Pair, old_model: Model, new_model: Model) -> None:
    """Fail where an entry the refactor changed builds nothing, so that this data cannot tell the two apart.

    Only an entry both specs declare under one name is asked. Under a
    restructure every entry is new, and no one set of data builds them all,
    so there the rows that each data builds are all the check compares.
    """
    old, new = old_model._program, new_model._program
    empty = [
        f'{section[:-1]} {name!r}, {side} the refactor'
        for section in _BUILT
        for name in _changed(old, new, section)
        if name in getattr(old, section) and name in getattr(new, section)
        for side, model in (('before', old_model), ('after', new_model))
        if _built_count(model, section, name) == 0
    ]
    if empty:
        raise AssertionError(
            f'this data builds nothing of {", ".join(empty)}, so the check cannot see what the refactor '
            'changed there. Pass data that builds every entry the refactor changes.'
        )


def _changed(old: Program, new: Program, section: str) -> list[str]:
    """The entries of *section* whose meaning the refactor changed, in name order.

    The program is compared rather than the YAML, because an entry holds the
    body of each named expression and condition it reads, so an edit there
    changes the entry. A parameter or a dimension is held by its name only, so
    an entry that reads a changed one has changed too. A description is not
    meaning.
    """
    read = _differing(old.parameters, new.parameters) | _differing(old.dimensions, new.dimensions)
    olds, news = getattr(old, section), getattr(new, section)
    return [
        name
        for name in sorted(olds.keys() | news.keys())
        if _meaning(olds.get(name)) != _meaning(news.get(name))
        or any(read & _names_in(entry) for entry in (olds.get(name), news.get(name)) if entry is not None)
    ]


def _differing(old: Mapping[str, object], new: Mapping[str, object]) -> set[str]:
    """The names whose entry differs in meaning between *old* and *new*, or that only one of them declares."""
    return {name for name in old.keys() | new.keys() if _meaning(old.get(name)) != _meaning(new.get(name))}


def _meaning(entry: object) -> object:
    """*entry* without its description."""
    if is_dataclass(entry) and not isinstance(entry, type) and any(f.name == 'description' for f in fields(entry)):
        return replace(entry, description=None)
    return entry


def _names_in(node: object) -> set[str]:
    """Every string anywhere inside a program node: the names it reads, and its labels.

    A label that spells a changed name over-reports, which only makes the
    caller ask one more entry to build something.
    """
    found: set[str] = set()
    stack = [node]
    while stack:
        held = stack.pop()
        if isinstance(held, str):
            found.add(held)
        elif is_dataclass(held) and not isinstance(held, type):
            stack.extend(getattr(held, f.name) for f in fields(held))
        elif isinstance(held, Mapping):
            stack.extend((*held.keys(), *held.values()))
        elif isinstance(held, (tuple, list, set, frozenset)):
            stack.extend(held)
    return found


def _built_count(model: Model, section: str, name: str) -> int:
    """How many columns or rows one entry built."""
    built = model._standing('to compare')
    held = built.variables if section == 'variables' else built.constraints
    return held[name].height if name in held else 0


def _hint(pair: _Pair) -> str:
    """What to pass where the old spec has a built entry the new one has lost, and nothing says why."""
    lost = sorted(
        name
        for name in _entries(pair.before, 'variables').keys() - _entries(pair.after, 'variables').keys()
        if name not in pair.removed
    )
    if not lost:
        return ''
    return (
        f'\nThe new spec has no variable {", ".join(map(repr, lost))}. Pass one the refactor deletes in removed=, '
        'or say where its columns went with columns=.'
    )


def _failure(head: str, differences: Sequence[str], tail: str) -> str:
    """The message of a failed check: the first differences, a count of the rest, and a hint."""
    shown = [f'  {line}' for line in differences[:_SHOWN]]
    if len(differences) > _SHOWN:
        shown.append(f'  … and {len(differences) - _SHOWN} more')
    return f'{head}, in the new names:\n' + '\n'.join(shown) + tail


@dataclass(frozen=True)
class _Named:
    """One build, its columns keyed by variable and coordinate and its rows by what they hold."""

    columns: pl.DataFrame
    """``(variable, coordinate, lower, upper, domain)``."""

    objective: pl.DataFrame
    """``(term, coefficient)``: a term is a column or a product of two."""

    rows: pl.DataFrame
    """``(constraint, coordinate, sense, rhs, terms, coefficients)``, oriented by [`_oriented`][], terms sorted."""

    sos: pl.DataFrame
    """``(set, count)``: each set written out as one string, with how many sets read so."""

    sense: str | None
    constant: float

    @classmethod
    def of(cls, built: BuiltModel, mapped: ColumnMap | None = None) -> _Named:
        """Name every column of *built*, through *mapped* where given, and every row by its terms."""
        tables = built.tables
        cols = _owners(
            built.variables, {n: v.dims for n, v in built.program.variables.items()}, COL, 'variable', mapped
        )
        owners = _owners(
            built.constraints, {n: c.dims for n, c in built.program.constraints.items()}, ROW, 'constraint'
        )
        term = pl.col('variable') + pl.when(pl.col('at') == '').then(pl.lit('')).otherwise('[' + pl.col('at') + ']')
        named = cols.select(COL, term.alias('term'))
        _refuse_shared_columns(named)
        columns = (
            tables.cols.with_row_index(COL)
            .with_columns(pl.col(COL).cast(pl.Int64))
            .join(cols, on=COL)
            .select(
                'variable',
                pl.col('at').alias('coordinate'),
                lower='lb',
                upper='ub',
                domain=pl.col('vtype').cast(pl.String),
            )
        )
        counts = np.diff(tables.row_starts)
        linear = pl.DataFrame({ROW: np.repeat(np.arange(len(counts), dtype=np.int64), counts)}).with_columns(
            tables.matrix.select(pl.col(COL).cast(pl.Int64), COEFF)
        )
        in_rows = (
            pl.concat(
                [
                    linear.join(named, on=COL).select(ROW, 'term', COEFF),
                    _pairs(tables.qmatrix.with_columns(pl.col(ROW).cast(pl.Int64)), named).select(ROW, 'term', COEFF),
                ]
            )
            .group_by(ROW, 'term')
            .agg(pl.col(COEFF).sum())
        )
        rows = tables.rows.with_columns(pl.col(ROW).cast(pl.Int64)).join(owners, on=ROW)
        objective = (
            pl.concat(
                [
                    tables.obj.select(pl.col(COL).cast(pl.Int64), COEFF).join(named, on=COL).select('term', COEFF),
                    _pairs(tables.quad, named).select('term', COEFF),
                ]
            )
            .group_by('term')
            .agg(pl.col(COEFF).sum().alias('coefficient'))
        )
        return cls(
            columns=columns,
            objective=objective,
            rows=_oriented(rows, in_rows),
            sos=_sets(tables.sos, named),
            sense=tables.objective_sense,
            constant=tables.objective_constant,
        )

    def without(self, removed: frozenset[str]) -> _Named:
        """The same build less the columns and rows of the entries in *removed*."""
        if not removed:
            return self
        return _Named(
            self.columns.filter(~pl.col('variable').is_in(list(removed))),
            self.objective,
            self.rows.filter(~pl.col('constraint').is_in(list(removed))),
            self.sos,
            self.sense,
            self.constant,
        )

    def differences(self, other: _Named, rtol: float) -> list[str]:
        """Every way *other* differs from this build, one line each, in a fixed order."""
        found = []
        if self.sense != other.sense:
            found.append(f'objective sense: {self.sense} before, {other.sense} after')
        if not _close(self.constant, other.constant, rtol):
            found.append(f'objective constant: {self.constant:g} before, {other.constant:g} after')
        found += _compared(
            self.columns,
            other.columns,
            ('variable', 'coordinate'),
            ('lower', 'upper'),
            ('domain',),
            rtol,
            _column_label,
        )
        found += _compared(self.objective, other.objective, ('term',), ('coefficient',), (), rtol, _objective_label)
        found += _rows_compared(self.rows, other.rows, rtol)
        found += _compared(self.sos, other.sos, ('set',), (), ('count',), rtol, _sos_label)
        return found


def _owners(
    held: Mapping[str, Indexed],
    dims: Mapping[str, Sequence[str]],
    index: str,
    kind: str,
    mapped: ColumnMap | None = None,
) -> pl.DataFrame:
    """``(index, kind, at)``: the entry that owns each solver index, and its coordinate, through *mapped* where given.

    A coordinate is written with its dimensions sorted, so an entry whose
    ``dims:`` the refactor reordered, or a map that returns its columns in
    another order, names its coordinates the same way.
    """
    parts = []
    for name, indexed in held.items():
        table = indexed.table.select(pl.col(index).cast(pl.Int64), *dims[name]).pipe(collected)
        entry, coordinates = name, table.select(dims[name])
        if mapped is not None:
            entry, coordinates = mapped(name, coordinates)
            if coordinates.height != table.height:
                raise ValueError(
                    f"columns= maps the {table.height} columns of '{name}' to {coordinates.height} coordinates; "
                    'return one coordinate per column, in the order given.'
                )
        schema = coordinates.schema
        parts.append(
            pl.DataFrame({index: table[index]}).with_columns(
                pl.lit(entry).alias(kind),
                coordinates.select(coordinate_expr({d: schema[d] for d in sorted(schema)}).alias('at')).to_series(),
            )
        )
    if not parts:
        return pl.DataFrame(schema={index: pl.Int64, kind: pl.String, 'at': pl.String})
    return pl.concat(parts)


def _refuse_shared_columns(named: pl.DataFrame) -> None:
    """Refuse two columns of one build under one name, which a column map that is not one to one makes."""
    shared = named.group_by('term').len().filter(pl.col('len') > 1).sort('term')
    if shared.height:
        raise ValueError(
            f'columns= maps more than one column to {", ".join(shared["term"].head(5))}; '
            'map each column of the old spec to a coordinate of its own.'
        )


def _pairs(quadratic: pl.DataFrame, named: pl.DataFrame) -> pl.DataFrame:
    """Each quadratic coefficient beside its two columns as one term, the two names in sorted order."""
    left = named.rename({COL: COL_L, 'term': 'left'})
    right = named.rename({COL: COL_R, 'term': 'right'})
    joined = (
        quadratic.with_columns(pl.col(COL_L).cast(pl.Int64), pl.col(COL_R).cast(pl.Int64))
        .join(left, on=COL_L)
        .join(right, on=COL_R)
    )
    first, second = pl.min_horizontal('left', 'right'), pl.max_horizontal('left', 'right')
    return joined.with_columns((first + ' * ' + second).alias('term'))


def _oriented(rows: pl.DataFrame, terms: pl.DataFrame) -> pl.DataFrame:
    """Each row in one orientation, with its terms in name order and their coefficients beside them.

    A ``>=`` row is negated into a ``<=`` row. An equality is negated where
    its first term in name order is negative, so that ``a == b`` and
    ``b == a`` build one row. A row with no term keeps its sign.
    """
    held = (
        terms.sort(ROW, 'term')
        .group_by(ROW, maintain_order=True)
        .agg(pl.col('term').alias('terms'), pl.col(COEFF).alias('coefficients'))
    )
    sense = pl.col('sense').cast(pl.String)
    leading = pl.col('coefficients').list.first()
    sign = pl.when(sense == '>=').then(-1.0).when((sense == '==') & (leading < 0)).then(-1.0).otherwise(1.0)
    return (
        rows.join(held, on=ROW, how='left')
        .with_columns(
            pl.col('terms').fill_null(pl.lit([], pl.List(pl.String))),
            pl.col('coefficients').fill_null(pl.lit([], pl.List(pl.Float64))),
        )
        .with_columns(sign.alias('sign'))
        .select(
            'constraint',
            pl.col('at').alias('coordinate'),
            pl.when(sense == '>=').then(pl.lit('<=')).otherwise(sense).alias('sense'),
            (pl.col('rhs') * pl.col('sign')).alias('rhs'),
            'terms',
            (pl.col('coefficients').list.eval(pl.element() * 1.0) * pl.col('sign')).alias('coefficients'),
        )
    )


def _rows_compared(old: pl.DataFrame, new: pl.DataFrame, rtol: float) -> list[str]:
    """One line per way the rows differ: matched by what they hold, then by constraint and coordinate.

    Rows with one sense and one set of terms are paired in order of their
    right-hand side and coefficients, which pairs every row of one key where
    the two builds agree. A row left without a partner is then paired with
    the row of its constraint and coordinate, so that a changed sense or a
    dropped term still reads as one row that changed. At most ``_READ`` rows
    are spelled out; the rest are counted.
    """
    o, n = _keyed(old), _keyed(new)
    joined = o.join(n, on=['key', 'rank'], how='full', coalesce=True, suffix=' after')
    paired = joined.filter(
        pl.col('sense').is_not_null() & pl.col('sense after').is_not_null() & (pl.col('terms') == pl.col('terms after'))
    )
    agreeing = _agreeing(paired, rtol)
    numbers = paired.join(agreeing, on=['key', 'rank'], how='anti')
    matched_old = agreeing.vstack(numbers.select('key', 'rank'))
    loose_old = o.join(matched_old, on=['key', 'rank'], how='anti').drop('key', 'rank')
    loose_new = n.join(matched_old, on=['key', 'rank'], how='anti').drop('key', 'rank')
    by_name = loose_old.join(loose_new, on=['constraint', 'coordinate'], how='inner', suffix=' after')
    only_old = loose_old.join(loose_new, on=['constraint', 'coordinate'], how='anti')
    only_new = loose_new.join(loose_old, on=['constraint', 'coordinate'], how='anti')
    total = numbers.height + by_name.height + only_old.height + only_new.height
    found: list[str] = []
    for frame in (numbers, by_name):
        for row in frame.sort('constraint', 'coordinate').head(_READ).iter_rows(named=True):
            found += _row_lines(row, rtol)
    for frame, side in ((only_old, 'before'), (only_new, 'after')):
        found += [
            f'{_row_label(row)}: only {side}, {_content(row)}'
            for row in frame.sort('constraint', 'coordinate').head(_READ).iter_rows(named=True)
        ]
    spelled = (
        min(numbers.height, _READ)
        + min(by_name.height, _READ)
        + min(only_old.height, _READ)
        + min(only_new.height, _READ)
    )
    if total > spelled:
        found.append(f'… and {total - spelled} more rows that differ')
    return found


def _keyed(rows: pl.DataFrame) -> pl.DataFrame:
    """*rows* with a key for what they hold, and their rank among the rows of one key."""
    return (
        rows.with_columns(key=pl.struct('sense', 'terms').hash())
        .sort('key', 'rhs', 'coefficients')
        .with_columns(rank=pl.int_range(pl.len()).over('key'))
    )


def _agreeing(paired: pl.DataFrame, rtol: float) -> pl.DataFrame:
    """``(key, rank)`` of each pair whose right-hand sides and coefficients agree within *rtol*."""
    numbers = paired.select(
        'key',
        'rank',
        pl.concat_list(pl.col('rhs'), 'coefficients').alias('a'),
        pl.concat_list(pl.col('rhs after'), 'coefficients after').alias('b'),
    )
    exploded = numbers.explode(['a', 'b'])
    a, b = pl.col('a'), pl.col('b')
    within = (a == b) | (a.is_finite() & b.is_finite() & ((a - b).abs() <= rtol * pl.max_horizontal(a.abs(), b.abs())))
    return (
        exploded.group_by('key', 'rank')
        .agg(within.fill_null(value=False).all().alias('agree'))
        .filter('agree')
        .select('key', 'rank')
    )


def _row_lines(row: Mapping[str, object], rtol: float) -> list[str]:
    """The lines of one pair of rows that differ: sense, right-hand side and each term."""
    where = _row_label(row)
    other = _labelled(str(row['constraint after']), str(row['coordinate after'])) if 'constraint after' in row else None
    if other is not None and other != _labelled(str(row['constraint']), str(row['coordinate'])):
        where += f' (row {other} after)'
    lines = []
    if row['sense'] != row['sense after']:
        lines.append(f'{where}: sense {row["sense"]} before, {row["sense after"]} after')
    if not _close(cast('float', row['rhs']), cast('float', row['rhs after']), rtol):
        lines.append(f'{where}: rhs {_shown(row["rhs"])} before, {_shown(row["rhs after"])} after')
    was = _held(row, '')
    now = _held(row, ' after')
    for term in sorted(was.keys() | now.keys()):
        if term not in now:
            lines.append(f'{where} term {term}: only before, coefficient {_shown(was[term])}')
        elif term not in was:
            lines.append(f'{where} term {term}: only after, coefficient {_shown(now[term])}')
        elif not _close(was[term], now[term], rtol):
            lines.append(f'{where} term {term}: coefficient {_shown(was[term])} before, {_shown(now[term])} after')
    return lines


def _held(row: Mapping[str, object], suffix: str) -> dict[str, float]:
    """One side's terms of a joined row, each beside its coefficient."""
    terms = cast('list[str]', row[f'terms{suffix}'])
    coefficients = cast('list[float]', row[f'coefficients{suffix}'])
    return dict(zip(terms, coefficients, strict=True))


def _content(row: Mapping[str, object]) -> str:
    """``sense <=, rhs 5, terms p[t=1] 1, p[t=2] -1``, at most four terms spelled out."""
    terms = [f'{t} {_shown(c)}' for t, c in _held(row, '').items()]
    shown = ', '.join(terms[:4]) + (f' and {len(terms) - 4} more' if len(terms) > 4 else '')
    return f'sense {row["sense"]}, rhs {_shown(row["rhs"])}, terms {shown or "none"}'


def _sets(sos: pl.DataFrame, named: pl.DataFrame) -> pl.DataFrame:
    """``(set, count)``: each SOS set as ``type 2: x[i=1]@1, x[i=2]@2``, with how many sets read so."""
    if not sos.height:
        return pl.DataFrame(schema={'set': pl.String, 'count': pl.UInt32})
    members = sos.with_columns(pl.col(COL).cast(pl.Int64)).join(named, on=COL)
    written = (
        members.sort('set', 'weight')
        .group_by('set', maintain_order=True)
        .agg(
            pl.col('type').first(),
            (pl.col('term') + '@' + pl.col('weight').cast(pl.String)).str.join(', ').alias('members'),
        )
        .select(('type ' + pl.col('type').cast(pl.String) + ': ' + pl.col('members')).alias('set'))
    )
    return written.group_by('set').len('count')


def _compared(
    old: pl.DataFrame,
    new: pl.DataFrame,
    keys: Sequence[str],
    numbers: Sequence[str],
    words: Sequence[str],
    rtol: float,
    label: Callable[[Mapping[str, object]], str],
) -> list[str]:
    """One line per key only one side has, and per field that differs where both have it."""
    present = '#present'
    joined = (
        old.with_columns(pl.lit(value=True).alias(present))
        .join(
            new.with_columns(pl.lit(value=True).alias(present)),
            on=list(keys),
            how='full',
            coalesce=True,
            suffix=' after',
            nulls_equal=True,
        )
        .filter(_differs(present, numbers, words, rtol))
        .sort(list(keys), nulls_last=False)
    )
    found: list[str] = []
    for row in joined.iter_rows(named=True):
        where = label(row)
        if row[f'{present} after'] is None:
            found.append(f'{where}: only before{_values(row, (*numbers, *words), "")}')
        elif row[present] is None:
            found.append(f'{where}: only after{_values(row, (*numbers, *words), " after")}')
        else:
            found += [
                f'{where}: {field} {_shown(row[field])} before, {_shown(row[f"{field} after"])} after'
                for field in numbers
                if not _close(row[field], row[f'{field} after'], rtol)
            ]
            found += [
                f'{where}: {field} {row[field]} before, {row[f"{field} after"]} after'
                for field in words
                if row[field] != row[f'{field} after']
            ]
    return found


def _differs(present: str, numbers: Sequence[str], words: Sequence[str], rtol: float) -> pl.Expr:
    """True on a joined row only one side has, or where a field differs: the rows [`_compared`][] spells out.

    It must never be false where [`_close`][] or ``!=`` would report the row,
    because the rows it drops are never looked at again. A difference of two
    infinities is NaN, so an infinite value agrees only where it is equal.
    """
    differs = pl.col(present).is_null() | pl.col(f'{present} after').is_null()
    for field in numbers:
        old, new = pl.col(field), pl.col(f'{field} after')
        within = (
            old.is_finite() & new.is_finite() & ((old - new).abs() <= rtol * pl.max_horizontal(old.abs(), new.abs()))
        )
        differs |= ~((old == new) | within).fill_null(value=False)
    for field in words:
        differs |= pl.col(field).ne_missing(pl.col(f'{field} after'))
    return differs


def _close(old: float, new: float, rtol: float) -> bool:
    """Whether two numbers agree within *rtol* of the larger; infinities agree only with themselves."""
    return old == new or math.isclose(old, new, rel_tol=rtol, abs_tol=0.0)


def _shown(value: object) -> str:
    """A number as a failure prints it."""
    return f'{value:g}' if isinstance(value, float) else str(value)


def _values(row: Mapping[str, object], fields: Sequence[str], suffix: str) -> str:
    """``, rhs 5, sense <=`` for a key only one side has."""
    return ''.join(f', {field} {_shown(row[field + suffix])}' for field in fields)


def _labelled(name: str, coordinate: str) -> str:
    """``cap[t=1]``, or ``cap`` for an entry over no dimensions."""
    return f'{name}[{coordinate}]' if coordinate else name


def _column_label(row: Mapping[str, object]) -> str:
    return f'column {_labelled(str(row["variable"]), str(row["coordinate"]))}'


def _row_label(row: Mapping[str, object]) -> str:
    return f'row {_labelled(str(row["constraint"]), str(row["coordinate"]))}'


def _objective_label(row: Mapping[str, object]) -> str:
    return f'objective term {row["term"]}'


def _sos_label(row: Mapping[str, object]) -> str:
    return f'SOS set {row["set"]}'


def _answer_differences(old: Result, new: Result, observe: Iterable[Observable], rtol: float) -> list[str] | str:
    """Every way the new answer differs from the old one, or why two answers with no optimum say nothing."""
    if old.termination_condition != new.termination_condition:
        return [f'termination: {old.termination_condition} before, {new.termination_condition} after']
    if old.termination_condition != 'optimal':
        return f'both specs end {old.termination_condition}'
    found = []
    if not _close(old.objective, new.objective, rtol):
        found.append(f'objective: {old.objective:g} before, {new.objective:g} after')
    for observed in observe:
        was, now = observed if isinstance(observed, tuple) else (observed, observed)
        found += _observed(now, old.evaluate(was), new.evaluate(now), rtol)
    return found


def _observed(name: str, old: pl.DataFrame, new: pl.DataFrame, rtol: float) -> list[str]:
    """One line per coordinate where an observed quantity differs, or where only one answer has it."""
    dims = [c for c in old.columns if c != 'value']
    if sorted(dims) != sorted(c for c in new.columns if c != 'value'):
        return [f'{name}: over {dims} before, over {[c for c in new.columns if c != "value"]} after']
    old_keyed, new_keyed = (
        frame.select(coordinate_expr({d: frame.schema[d] for d in sorted(dims)}).alias('coordinate'), 'value')
        for frame in (old, new)
    )

    def label(row: Mapping[str, object]) -> str:
        return _labelled(name, str(row['coordinate']))

    return _compared(old_keyed, new_keyed, ('coordinate',), ('value',), (), rtol, label)
