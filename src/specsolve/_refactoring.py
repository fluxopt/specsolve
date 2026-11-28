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
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from mathspec import rename

from specsolve._api import build
from specsolve._collect import collected
from specsolve._inputs import as_spec
from specsolve._messages import coordinate_expr
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW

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
    type AfterSources = Mapping[str, Source] | Callable[[dict[str, Source]], Mapping[str, Source]]

#: How many differences a failure spells out before it counts the rest.
_SHOWN = 20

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
    merged: Mapping[str, Sequence[str]] | None = None,
    removed: Collection[str] = (),
    after_sources: AfterSources | None = None,
    rtol: float = 1e-9,
) -> None:
    """Assert that the two specs build the same model on *sources*, matched by entry and coordinate.

    Each column is compared by its bounds and its domain, each row by its
    sense and right-hand side, and each coefficient by the row and the
    column it joins, in the objective and in the rows alike. Solver order
    does not count. A row is read with all its terms on the left and a
    ``>=`` row as a negated ``<=``, so a comparison written the other way
    round builds the same row. An equality is read with its first term
    positive. No solver runs.

    Args:
        before: The spec before the refactor.
        after: The spec after it.
        sources: The data both specs are built on, by old names. A key that
            *names* renames is renamed with it.
        names: Each old name the refactor changed, mapped to its new name, as
            `mathspec.rename` takes it.
        merged: Each constraint of *after* whose rows the old spec stated in
            several constraints, mapped to those constraints by their names
            after *names*.
        removed: Entries the refactor deletes, by their names after *names*.
            A removed constraint's rows and a removed variable's columns are
            not compared, and a removed parameter's source is not handed to
            *after*. A coefficient of a removed variable in a row both specs
            build still counts.
        after_sources: The data *after* is built on, where the refactor
            changed its shape: a mapping, or a function from the renamed
            *sources* to it. Without one, *after* gets the renamed *sources*
            less the removed entries.
        rtol: How far two numbers may differ, relative to the larger one.

    Raises:
        AssertionError: The builds differ, each difference listed in the new
            names. Also when an entry the refactor changed builds no column or
            no row on *sources*, since then this data cannot show the change.
        ValueError: A name in *merged* or *removed* that the specs do not
            declare where it says.
    """
    pair = _paired(before, after, sources, names, removed, after_sources)
    merged = merged or {}
    _refuse_wrong_merges(pair, merged)
    joined = {old: new for new, olds in merged.items() for old in olds}
    old_model = build(pair.before, pair.before_sources)
    new_model = build(pair.after, pair.after_sources)
    try:
        old = _Named.of(old_model._standing('to compare')).merged(joined).without(pair.removed)
        new = _Named.of(new_model._standing('to compare'))
        differences = old.differences(new, rtol)
        if differences:
            raise AssertionError(_failure('the two specs build different models', differences, _hint(pair, joined)))
        _refuse_vacuous(pair, old_model, new_model)
    finally:
        old_model.close()
        new_model.close()


def assert_answer_equal(
    before: SpecLike,
    after: SpecLike,
    sources: Mapping[str, Source],
    *,
    names: Mapping[str, str] | None = None,
    removed: Collection[str] = (),
    after_sources: AfterSources | None = None,
    observe: Iterable[Observable] = (),
    rtol: float = 1e-9,
    solver_name: str = 'highs',
    solver_options: Mapping[str, object] | None = None,
) -> None:
    """Assert that the two specs solve to the same answer on *sources*.

    Both specs are built and solved, and both must reach an optimum. The
    objectives must agree, and so must each quantity in *observe* at every
    coordinate. Primal values are compared only where
    *observe* names them, because an optimum need not be unique.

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
            changed its shape: a mapping, or a function from the renamed
            *sources* to it. Without one, *after* gets the renamed *sources*
            less the removed entries.
        observe: What else must agree: a name or an expression in the new
            names, which [`evaluate`][specsolve.types.Result.evaluate] reads
            from both answers, or a pair of expressions, the first read from
            the old answer and the second from the new one.
        rtol: How far two numbers may differ, relative to the larger one. A
            mixed-integer model wants at least the solver's relative gap.
        solver_name: The solver both specs are solved with.
        solver_options: Options for that solver, passed to both solves.

    Raises:
        AssertionError: The answers differ, each difference listed in the new
            names. Also when both solves end without an optimum, and when an
            entry the refactor changed builds no column or no row on
            *sources*, since then this data cannot show the change.
        ValueError: A name in *removed* that the old spec does not declare, or
            that the new spec still declares.
    """
    pair = _paired(before, after, sources, names, removed, after_sources)
    old_model = build(pair.before, pair.before_sources)
    new_model = build(pair.after, pair.after_sources)
    try:
        _refuse_vacuous(pair, old_model, new_model)
        with (
            old_model.solve(solver_name, solver_options=solver_options) as old,
            new_model.solve(solver_name, solver_options=solver_options) as new,
        ):
            differences = _answer_differences(old, new, observe, rtol)
    finally:
        old_model.close()
        new_model.close()
    if differences:
        raise AssertionError(_failure('the two specs solve to different answers', differences, ''))


@dataclass(frozen=True)
class _Pair:
    """The two specs and their data, all in the new names."""

    before: Spec
    after: Spec
    before_sources: dict[str, Source]
    after_sources: Mapping[str, Source]
    removed: frozenset[str]


def _paired(
    before: SpecLike,
    after: SpecLike,
    sources: Mapping[str, Source],
    names: Mapping[str, str] | None,
    removed: Collection[str],
    after_sources: AfterSources | None,
) -> _Pair:
    """Rename the old spec and its data, and refuse a removal the two specs do not show."""
    names = names or {}
    old = rename(as_spec(before), names)
    new = as_spec(after)
    old_names, new_names = _declared(old), _declared(new)
    for name in removed:
        if name not in old_names:
            raise ValueError(f"removed names '{name}', which the old spec does not declare, after names=.")
        if name in new_names:
            raise ValueError(f"removed names '{name}', which the new spec still declares.")
    renamed = {names.get(key) or key: value for key, value in sources.items()}
    if after_sources is None:
        handed: Mapping[str, Source] = {key: value for key, value in renamed.items() if key not in removed}
    elif callable(after_sources):
        handed = after_sources(dict(renamed))
    else:
        handed = after_sources
    return _Pair(old, new, renamed, handed, frozenset(removed))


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


def _refuse_wrong_merges(pair: _Pair, merged: Mapping[str, Sequence[str]]) -> None:
    """Refuse a merge whose constraints are not where it says, before anything is built."""
    old, new = _entries(pair.before, 'constraints'), _entries(pair.after, 'constraints')
    for into, olds in merged.items():
        if into not in new:
            raise ValueError(f"merged names '{into}', which is not a constraint of the new spec.")
        for name in olds:
            if name not in old:
                raise ValueError(f"merged joins '{name}' into '{into}', and the old spec has no constraint '{name}'.")


def _refuse_vacuous(pair: _Pair, old_model: Model, new_model: Model) -> None:
    """Fail where an entry the refactor changed builds nothing, so that this data cannot tell the two apart."""
    empty = [
        f'{section[:-1]} {name!r}, {side} the refactor'
        for section in _BUILT
        for name in _changed(old_model._program, new_model._program, section)
        for side, model in (('before', old_model), ('after', new_model))
        if name in getattr(model._program, section) and _built_count(model, section, name) == 0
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


def _hint(pair: _Pair, joined: Mapping[str, str]) -> str:
    """What to pass where the old spec has a built entry the new one has lost, and nothing says why."""
    lost = sorted(
        name
        for section in _BUILT
        for name in _entries(pair.before, section).keys() - _entries(pair.after, section).keys()
        if name not in joined and name not in pair.removed
    )
    if not lost:
        return ''
    return (
        f'\nThe new spec has no {", ".join(map(repr, lost))}. Pass an entry the refactor deletes in removed=, '
        'and constraints it joins into one in merged=.'
    )


def _failure(head: str, differences: Sequence[str], tail: str) -> str:
    """The message of a failed check: the first differences, a count of the rest, and a hint."""
    shown = [f'  {line}' for line in differences[:_SHOWN]]
    if len(differences) > _SHOWN:
        shown.append(f'  … and {len(differences) - _SHOWN} more')
    return f'{head}, in the new names:\n' + '\n'.join(shown) + tail


@dataclass(frozen=True)
class _Named:
    """One build, keyed by entry and coordinate rather than by solver index."""

    columns: pl.DataFrame
    """``(variable, coordinate, lower, upper, domain)``."""

    rows: pl.DataFrame
    """``(constraint, coordinate, sense, rhs)``, each row oriented by [`_oriented`][]."""

    terms: pl.DataFrame
    """``(constraint, coordinate, term, coefficient)``; ``constraint`` is null for the objective."""

    sos: pl.DataFrame
    """``(set, count)``: each set written out as one string, with how many sets read so."""

    sense: str | None
    constant: float

    @classmethod
    def of(cls, built: BuiltModel) -> _Named:
        """Name every column, row and coefficient of *built*."""
        tables = built.tables
        cols = _owners(built.variables, {n: v.dims for n, v in built.program.variables.items()}, COL, 'variable')
        owners = _owners(
            built.constraints, {n: c.dims for n, c in built.program.constraints.items()}, ROW, 'constraint'
        )
        term = pl.col('variable') + pl.when(pl.col('at') == '').then(pl.lit('')).otherwise('[' + pl.col('at') + ']')
        named = cols.select(COL, term.alias('term'))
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
        rows = tables.rows.with_columns(pl.col(ROW).cast(pl.Int64)).join(owners, on=ROW)
        counts = np.diff(tables.row_starts)
        linear = pl.DataFrame({ROW: np.repeat(np.arange(len(counts), dtype=np.int64), counts)}).with_columns(
            tables.matrix.select(pl.col(COL).cast(pl.Int64), COEFF)
        )
        in_rows = pl.concat(
            [
                linear.join(named, on=COL).select(ROW, 'term', COEFF),
                _pairs(tables.qmatrix.with_columns(pl.col(ROW).cast(pl.Int64)), named).select(ROW, 'term', COEFF),
            ]
        )
        oriented, signs = _oriented(rows, in_rows)
        in_rows = (
            in_rows.join(signs, on=ROW)
            .join(owners, on=ROW)
            .select(
                'constraint',
                pl.col('at').alias('coordinate'),
                'term',
                (pl.col(COEFF) * pl.col('sign')).alias('coefficient'),
            )
        )
        objective = pl.concat(
            [
                tables.obj.select(pl.col(COL).cast(pl.Int64), COEFF).join(named, on=COL).select('term', COEFF),
                _pairs(tables.quad, named).select('term', COEFF),
            ]
        )
        in_objective = objective.select(
            pl.lit(None, pl.String).alias('constraint'),
            pl.lit('').alias('coordinate'),
            'term',
            pl.col(COEFF).alias('coefficient'),
        )
        terms = (
            pl.concat([in_rows, in_objective])
            .group_by('constraint', 'coordinate', 'term')
            .agg(pl.col('coefficient').sum())
        )
        return cls(
            columns=columns,
            rows=oriented,
            terms=terms,
            sos=_sets(tables.sos, named),
            sense=tables.objective_sense,
            constant=tables.objective_constant,
        )

    def merged(self, joined: Mapping[str, str]) -> _Named:
        """The same build with each constraint of *joined* under its new name; two rows on one coordinate fail."""
        if not joined:
            return self
        name = pl.col('constraint').replace(dict(joined))
        rows = self.rows.with_columns(name)
        clashes = (
            rows.group_by('constraint', 'coordinate').len().filter(pl.col('len') > 1).sort('constraint', 'coordinate')
        )
        if clashes.height:
            at = ', '.join(_labelled(c, a) for c, a in clashes.select('constraint', 'coordinate').iter_rows())
            raise AssertionError(
                f'merged= joins two rows of the old spec at one coordinate of the new: {at}. A row of the new '
                'spec stands for one row of the old, so these constraints do not merge into one.'
            )
        return _Named(self.columns, rows, self.terms.with_columns(name), self.sos, self.sense, self.constant)

    def without(self, removed: frozenset[str]) -> _Named:
        """The same build less the columns and rows of the entries in *removed*."""
        if not removed:
            return self
        kept = ~pl.col('constraint').is_in(list(removed)).fill_null(value=False)
        return _Named(
            self.columns.filter(~pl.col('variable').is_in(list(removed))),
            self.rows.filter(kept),
            self.terms.filter(kept),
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
        found += _compared(self.rows, other.rows, ('constraint', 'coordinate'), ('rhs',), ('sense',), rtol, _row_label)
        found += _compared(
            self.terms, other.terms, ('constraint', 'coordinate', 'term'), ('coefficient',), (), rtol, _term_label
        )
        found += _compared(self.sos, other.sos, ('set',), (), ('count',), rtol, _sos_label)
        return found


def _owners(held: Mapping[str, Indexed], dims: Mapping[str, Sequence[str]], index: str, kind: str) -> pl.DataFrame:
    """``(index, kind, at)``: the entry that owns each solver index, and its coordinate.

    A spec holds each entry's ``dims:`` sorted, so an entry whose ``dims:``
    the refactor reordered names its coordinates the same way.
    """
    parts = []
    for name, indexed in held.items():
        table = indexed.table
        schema = table.collect_schema()
        parts.append(
            table.select(
                pl.col(index).cast(pl.Int64),
                pl.lit(name).alias(kind),
                coordinate_expr({d: schema[d] for d in dims[name]}).alias('at'),
            ).pipe(collected)
        )
    if not parts:
        return pl.DataFrame(schema={index: pl.Int64, kind: pl.String, 'at': pl.String})
    return pl.concat(parts)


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


def _oriented(rows: pl.DataFrame, terms: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The rows in one orientation, and the sign each row's coefficients take to reach it.

    A ``>=`` row is negated into a ``<=`` row. An equality is negated where
    its first term in name order is negative, so that ``a == b`` and
    ``b == a`` build one row. A row with no term keeps its sign.
    """
    first = terms.sort('term').group_by(ROW, maintain_order=True).first().select(ROW, leading=pl.col(COEFF))
    sense = pl.col('sense').cast(pl.String)
    sign = pl.when(sense == '>=').then(-1.0).when((sense == '==') & (pl.col('leading') < 0)).then(-1.0).otherwise(1.0)
    signed = rows.join(first, on=ROW, how='left').with_columns(sign.alias('sign'))
    oriented = signed.select(
        'constraint',
        pl.col('at').alias('coordinate'),
        pl.when(sense == '>=').then(pl.lit('<=')).otherwise(sense).alias('sense'),
        (pl.col('rhs') * pl.col('sign')).alias('rhs'),
    )
    return oriented, signed.select(ROW, 'sign')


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


def _term_label(row: Mapping[str, object]) -> str:
    if row['constraint'] is None:
        return f'objective term {row["term"]}'
    return f'row {_labelled(str(row["constraint"]), str(row["coordinate"]))} term {row["term"]}'


def _sos_label(row: Mapping[str, object]) -> str:
    return f'SOS set {row["set"]}'


def _answer_differences(old: Result, new: Result, observe: Iterable[Observable], rtol: float) -> list[str]:
    """Every way the new answer differs from the old one: how it ended, its objective, and each observed quantity."""
    if old.termination_condition != new.termination_condition:
        return [f'termination: {old.termination_condition} before, {new.termination_condition} after']
    if old.termination_condition != 'optimal':
        raise AssertionError(
            f'both specs end {old.termination_condition}, so there is no optimum to compare and the check proves '
            'nothing. Pass data on which both specs solve to optimality.'
        )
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
