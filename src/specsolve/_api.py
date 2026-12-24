"""The verbs that take a spec, the [`Model`][] that holds a build and its solver, and the [`Start`][] a solve begins from.

Example::

    import specsolve as sps

    result = sps.solve('spec.yaml', {'p_max': 'p_max.parquet', 'snapshot': range(8760)})
    result.primal('p')
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np
import polars as pl
from mathspec import advice
from mathspec.program import MissingBy

from specsolve import _parquet as parquet
from specsolve import _sinks as sinks
from specsolve._answer import ENTRIES, OUTPUTS
from specsolve._answer.records import METRICS_SCHEMA, NOT_RECORDED, Metrics, Provenance, installed_version
from specsolve._attached import Dimension, at_labels
from specsolve._archive_layout import carried_sources, check_the_target, write_archive
from specsolve._clock import Clock, untimed
from specsolve._encoding import encoded, read_start
from specsolve._engine import readback
from specsolve._engine.following import followed, readers
from specsolve._engine.assembly import Assembly, Measured, _magnitude_range
from specsolve._names import InternalColumn
from specsolve._engine.attaching import attach
from specsolve._engine.relabelling import relabelled_build
from specsolve._inputs import as_program, as_spec, expression_node, mapping_source
from specsolve._messages import unknown_name_message
from specsolve._sinks.writers import NUMBERED
from specsolve._sources import as_sources, labels_of, mapping_columns, mapping_sources, tidy_sources
from specsolve.errors import SpecsolveError, SpecsolveWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from mathspec.program import Parameter, Program

    from specsolve._answer import Output, SolveStatus
    from specsolve._answer.result import ConstraintRow, Diagnostics, InfeasibleSubsystem, Result
    from specsolve._attached import AttachedSources
    from specsolve._clock import Lap
    from specsolve._engine.assembly import BuiltModel
    from specsolve._inputs import Label, ReadSource, Source, SpecLike


def check(spec: SpecLike) -> Program:
    """Parse, validate and compile a spec; attach no data.

    Every other verb reads the spec through this, so what this refuses they
    refuse too. Whether a sink takes the model is a fact about the build, and
    [`Model.check_sink`][specsolve.types.Model.check_sink] answers it with no solve.

    Args:
        spec: A YAML path, a mapping, or a ``Spec`` — what ``mathspec.to_spec``
            takes. A compiled ``Program`` is not taken. A ``piecewise:`` block
            is written out first: ``to_spec(spec).expand('piecewise')`` keeps
            every ``sos:`` set for a sink that takes one, and
            ``to_spec(spec).expand()`` writes the sets out as binaries every
            sink takes.

    Returns:
        The compiled program; typeset it or read its entries through
        `mathspec`. No verb takes it back; keep the
        ``Spec`` for that.

    Raises:
        LanguageError: A construct outside the language, a
            ``piecewise:`` block still to be written out, or a fragment that
            reads a name under ``given:`` — ``mathspec.merge`` composes it.
        SpecsolveError: Two entries whose names differ only by case, or a
            name that starts with ``specsolve_`` in any letter case, which is reserved.
        ValueError: A schema or expression that does not parse.

    Warns:
        SpecsolveWarning: Advice short of an error — a declared dimension nothing
            uses as an axis, a variable the objective drives to infinity with
            nothing to stop it. Issued here and nowhere else.
    """
    program = as_program(spec)
    for note in advice(program):
        warnings.warn(str(note), SpecsolveWarning, stacklevel=2)
    return program


def tidy(spec: SpecLike, sources: Mapping[str, Source]) -> dict[str, pl.DataFrame]:
    """The tables a solve of *spec* attaches from *sources*, one per name the spec declares.

    Every source is read and checked as [`build`][] does. The tables are what
    an archive holds under ``sources/``, less its ``specsolve_run`` column, so
    a returned table goes back in as a source unchanged.

    Args:
        spec: As [`check`][] takes it.
        sources: As [`build`][] takes them.

    Returns:
        Each dimension as ``(dim)``: its labels once each, in the order
        ``shift`` counts, so a label's row is its position. The labels
        of a ``str`` dimension are ``String``, whatever encoding they arrived
        in. A dimension with members as one column per member, each tuple
        once. Each parameter as ``(dims…, value)``, a column over a dimension
        with members holding a struct of the members, and each mapping, under
        ``subject.mapping``, as its subject's key and its own column. Every other column is in the type it arrived in,
        a datetime in microseconds.

    Raises:
        LanguageError: A construct outside the language.
        DataError: As [`build`][] refuses the sources.
    """
    program = as_program(spec)
    return attach_sources(program, as_sources(program, sources))[0]


def attach_sources(
    program: Program,
    sources: Mapping[str, ReadSource],
    lap: Lap = untimed,
    last: tuple[dict[str, pl.DataFrame], BuiltModel] | None = None,
    changed: Collection[str] = (),
) -> tuple[dict[str, pl.DataFrame], AttachedSources, BuiltModel | None]:
    """*sources* read as [`tidy`][] returns them, and attached to *program*: the one way a caller's data reaches a build.

    A source that those named *changed* leave alone, with the labels it is
    over, is taken from *last* unread and unchecked, and so is a condition or
    an assumption that reads nothing that changed. The build in *last* comes
    back at the labels the data has now, where only those differ.
    """
    if last is None:
        tables = tidy_sources(program, sources, lap)
        return tables, attach(program, encoded(program, tables, lap), lap), None
    (read, build), kept = last, _unchanged(program, changed)
    checks = build.attached.checks
    tables = tidy_sources(program, sources, lap, read, kept, () if checks is None else checks.compared)
    build = relabelled_build(build, {d: labels_of(program, read, d) for d in program.dimensions})
    attached = encoded(program, tables, lap, build.attached, kept, read)
    return tables, attach(program, attached, lap, build.attached), build


def _unchanged(program: Program, changed: Collection[str]) -> frozenset[str]:
    """The sources of *program* that a replacement of those named *changed* leaves as they were checked.

    A source's checks read its own table and the labels of each dimension it
    is over or maps to, an alias's being those of the dimension it aliases, and a
    ``missing: {by: ...}`` the table it reads a label from, so it is
    unchanged only where none of them is in *changed*.
    """

    def labels(dims: Iterable[str]) -> set[str]:
        own = {program.dimensions[d].alias or d for d in dims}
        return own | {program.dimensions[m].alias or m for d in own for m in program.dimensions[d].over}

    read = {name: {name, *labels(p.dims), *_read_by(program, p)} for name, p in program.parameters.items()}
    read |= {d: labels([d]) for d, declared in program.dimensions.items() if declared.alias is None}
    read |= {
        source: {source, *labels([subject, *(d for _, d in mapping_columns(program, subject, mapping))])}
        for subject, source, mapping in mapping_sources(program)
    }
    return frozenset(name for name, names in read.items() if not names & set(changed))


def _read_by(program: Program, p: Parameter) -> set[str]:
    """The sources a ``missing: {by: ...}`` reads a label from: the dimension table's own, and its mapping's.

    An alias has no source, so its table is read from those of the dimension it aliases.
    """
    if not isinstance(p.missing, MissingBy):
        return set()
    subject = program.dimensions[p.missing.by].alias or p.missing.by
    return {subject, mapping_source(subject, p.missing.column)}


def evaluate(spec: SpecLike, sources: Mapping[str, Source], expression: str | Mapping[str, object]) -> pl.DataFrame:
    """The value of *expression* over a spec with no variables — arithmetic, no solver.

    A spec with only dimensions, parameters, mappings and ``expressions:``
    is a calculation: each expression reads only the attached data. This
    attaches *sources* and values one expression, the way
    [`evaluate`][specsolve._answer.result.Result.evaluate] does at a
    solution. The spec is read as [`solve`][] reads it; one that declares
    variables belongs there.

    Args:
        spec: As [`check`][] takes it.
        sources: As [`build`][] takes them.
        expression: What one ``expressions:`` entry takes — a name the spec
            declares, an expression string, or the mapping carrying ``cases:``
            with ``dims:`` and ``otherwise:``.

    Returns:
        The value, ``(dims…, value)`` over the expression's own dimensions. Only
        this expression's query is built.

    Raises:
        LanguageError: A construct outside the language, or a name
            the spec does not declare.
        SpecsolveError: A spec that declares variables, constraints or an
            objective.
        DataError: A source that is missing, unreadable, or the wrong shape,
            or a divisor with no value where the expression divides.
    """
    spec = as_spec(spec)
    program = as_program(spec)
    declared = [
        *([f'variables ({", ".join(sorted(program.variables))})'] if program.variables else []),
        *([f'constraints ({", ".join(sorted(program.constraints))})'] if program.constraints else []),
        *(['an objective'] if program.objective is not None else []),
    ]
    if declared:
        raise SpecsolveError(
            f'evaluate takes a spec with no variables — dimensions, parameters, mappings and expressions, '
            f'evaluated as arithmetic. This one declares {", ".join(declared)}, which makes it a problem to solve: a '
            f'variable has no value until a solver picks one. Solve it with sps.solve(spec, sources), or '
            f'drop the decision to evaluate the arithmetic that remains.'
        )
    _, attached, _ = attach_sources(program, as_sources(program, sources))
    return readback.expressions_of(attached, partial(expression_node, spec)).value(expression)


def values_alone(source: ReadSource, last: pl.DataFrame, changes: Mapping[str, tuple] = {}) -> pl.DataFrame | None:
    """*source* as the tidy table it replaces *last* by, where it differs in its finite values alone, or has *changes*' labels in the places of theirs, else ``None``."""
    if changes:
        last = at_labels(last, changes)
    if isinstance(source, pl.LazyFrame):
        source = source.collect(engine='in-memory')
    if not isinstance(source, pl.DataFrame):
        return None
    if source.columns != last.columns:
        if not set(last.columns) <= set(source.columns):
            return None
        source = source.select(last.columns)
    if source.schema != last.schema or source.height != last.height:
        return None
    *keys, value = source.get_columns()
    if value.null_count() or not (value.dtype != pl.Float64 or np.isfinite(value.to_numpy()).all()):
        return None
    if not all(key.equals(was) for key, was in zip(keys, last.get_columns(), strict=False)):
        return None
    return source


class Model:
    """A spec with your data attached to it — what [`build`][] returns.

    ``check`` → ``Program`` (the math) → ``build`` → ``Model`` (the math with
    your data) → ``solve`` → ``Result`` (one answer).

    One build feeds any number of [`solve`][] and [`write`][] calls;
    [`update`][] puts new numbers on it without re-reading the YAML, and
    [`diagnostics`][] says what it did. Nothing has to be released;
    [`close`][] hands a large model back early.
    """

    def __init__(self, spec: SpecLike, sources: Mapping[str, Source]) -> None:
        self._clock = Clock()
        self._spec = as_spec(spec)
        self._program = as_program(self._spec)
        self._clock.lap('load')
        self._sources = as_sources(self._program, sources)
        self._tidied: dict[str, pl.DataFrame] = {}
        #: ``None`` once closed, or released by an update that raised.
        self._built: BuiltModel | None = None
        #: Outlives ``_built``.
        self._measured = Measured()
        #: Kept between solves and across rebuilds.
        self._solver: sinks.Solver | None = None
        #: The build the solver was last given, which says where each of its columns and rows was.
        self._loaded: BuiltModel | None = None
        #: ``None`` once a load, a build or [`close`][] changes what the solver holds.
        self._solved: SolveStatus | None = None
        self._readers: dict = {}
        self._base = None
        self._stale: set = set()
        #: What each update since the solver was last given the model reached, or ``None`` once one built.
        self._reached: list | None = None
        self._build()

    def _standing(self, doing: str) -> BuiltModel:
        """The built model, or why there is not one *doing* what the caller asked."""
        if self._built is None:
            raise SpecsolveError(
                f'there is no built model {doing}: it was closed, or an update raised and released '
                f'it rather than leaving half of one behind. Build it again — update() with data it can '
                f'attach, or build() from the start.'
            )
        return self._built

    def _build(self, changed: Collection[str] = ()) -> None:
        """Build from what is attached now; a failure closes the model rather than leaving it stale.

        What the build read is kept for an archive, since a path may be
        rewritten by then. An entry that reads nothing the new data changed is
        taken from the build before ([`Assembly`][specsolve._engine.assembly.Assembly]).
        """
        lap = self._clock.lap
        self._measure_again()
        self._readers, self._reached, self._base = {}, None, None
        last = None if self._built is None else (self._tidied, self._built)
        try:
            self._tidied, attached, build = attach_sources(self._program, self._sources, lap, last, changed)
            standing = None if build is None else (build, self._measured)
            self._built = None
            self._solved = None
            self._measured = Measured()
            self._built = Assembly(attached, self._measured, lap, standing).run()
        except BaseException:
            self.close()
            raise

    def update(self, sources: Mapping[str, Source]) -> Model:
        """Put new numbers on the same model, in place.

        ::

            model.update({'cap_hat': capacity}).solve()

        ``model.update(x)`` answers what ``build(spec, sources | x)`` answers,
        whatever changed. Data that changes which coordinates a condition admits
        renumbers solver indices, so the model is loaded into a new solver
        rather than pushed onto the loaded one, and an LP starts from the
        basis the last solve ended on;
        [`solver_instances`][specsolve._answer.records.Metrics.solver_instances] says which ran.

        Results taken before the update keep reading their own tables, and
        keep their build's index tables alive until dropped or until
        [`close`][specsolve._answer.result.Result.close] is called. A sweep, a
        rolling horizon or a myopic pathway is
        [`solve_over`][specsolve._sweep.solve_over.solve_over], which runs this loop.

        A parameter whose own source and whose dimensions' labels *sources*
        leaves alone is not read or checked again: a file rewritten in place at
        a path it was built from is read once its name is passed again.

        Args:
            sources: Only what changed; the rest keeps what [`build`][]
                attached. A dimension's labels count too, which is how a
                coordinate set grows.

        Returns:
            This object.

        Raises:
            DataError: A name the spec does not declare, refused before
                anything changes. Data the build refuses releases the model, as
                a build that raises does.
        """
        self._clock.start()
        read = as_sources(self._program, sources)
        self._sources |= read
        self._labels = {n: sources[n] for n in sources if n in self._program.dimensions}
        if not self._follow({n: sources[n] if isinstance(sources[n], pl.DataFrame) else r for n, r in read.items()}):
            self._build(sources.keys())
        return self

    def _moved_labels(self, dims: Collection[str], given: Collection[str]) -> dict[str, tuple[pl.Series, pl.Series]] | None:
        """The labels each of *dims* had and has now, where only a position is read of them and every table over them is *given*, else ``None``."""
        program, attached, changes = self._program, self._built.attached, {}
        for d in dims:
            declared = program.dimensions[d]
            last = self._tidied[d]
            if (
                declared.alias is not None or declared.over
                or any(o.alias == d or d in o.over for o in program.dimensions.values())
                or d in attached.checks.compared
                or any(d in p.dims and name not in given for name, p in program.parameters.items())
            ):
                return None
            labels = self._labels[d]
            if isinstance(labels, pl.LazyFrame):
                labels = labels.collect()
            if isinstance(labels, pl.DataFrame):
                labels = labels.to_series() if labels.width == 1 else None
            if labels is None or isinstance(labels, str | Path) or not isinstance(labels, pl.Series | list | tuple | np.ndarray | range):
                return None
            try:
                now, was = pl.Series(d, labels), last[d]
            except (TypeError, pl.exceptions.PolarsError):
                return None
            if now.len() != was.len() or now.dtype != was.dtype or now.null_count() or now.n_unique() != now.len():
                return None
            changes[d] = was, now
        return changes

    def _mapped(self, dims: Collection[str]) -> list[str]:
        return [n for n in self._tidied if '.' in n and n.split('.')[0] in dims]

    def _follow(self, read: Mapping[str, ReadSource]) -> bool:
        """Whether *read* gives new values alone, now in the model; the build is left to do anything else."""
        model = self._built
        if model is None:
            return False
        names = frozenset(n for n in read if n in self._program.parameters)
        maps = {n for n in read if '.' in n}
        read, mapped = {n: r for n, r in read.items() if n not in maps}, {n: read[n] for n in maps}
        changes = self._moved_labels(read.keys() - names, names) if len(names) < len(read) and read.keys() <= names | self._program.dimensions.keys() else {}
        if changes is None or len(names) + len(changes) < len(read):
            return False
        if names not in self._readers:
            self._readers[names] = readers(model, names)
        if (entries := self._readers[names]) is None:
            return False
        tables, values = {}, {}
        for name in names:
            table = values_alone(read[name], self._tidied[name], {d: c for d, c in changes.items() if d in self._program.parameters[name].dims})
            if table is None:
                return False
            tables[name], values[name] = table, table.get_column('value')
        self._clock.lap('tidy')
        if (found := followed(model, entries, values)) is None:
            return False
        self._built, reached = found
        self._stale |= {key for key, _ in entries}
        if set(self._mapped(changes)) != maps:
            return False
        for name, source in mapped.items():
            over = {d: c for d, c in changes.items() if d in self._tidied[name].columns}
            if not source.select(self._tidied[name].columns).equals(moved := at_labels(self._tidied[name], over)):
                return False
            tables[name] = moved
        if changes:
            self._built = self._at_the_labels(changes)
        self._tidied |= tables | {d: now.to_frame() for d, (_, now) in changes.items()}
        self._solved = None
        self._reached = None if self._reached is None else [*self._reached, reached]
        self._clock.lap('build')
        return True

    def _at_the_labels(self, changes: Mapping[str, tuple[pl.Series, pl.Series]]) -> BuiltModel:
        """The build at new labels, each table an index is read by moved only once it is read."""
        model = self._built
        if self._base is None:
            self._base = model
        base = self._base
        now = dict(model.attached.dimensions) | {d: Dimension.of(d, series) for d, (_, series) in changes.items()}
        moved = {d: (base.attached.dimensions[d].labels, now[d].labels) for d in changes}

        def later(table: pl.LazyFrame, dims: Iterable[str]) -> pl.LazyFrame:
            over = {d: moved[d] for d in dims if d in moved}
            if not over:
                return table
            schema = dict(table.collect_schema()) | {d: labels.dtype for d, (_, labels) in over.items()}
            return table.map_batches(lambda t: at_labels(t, over), schema=schema)

        def placed(p):
            present = p.present
            if present is not None:
                present = replace(present, table=later(present.table, present.keys))
            return replace(p, table=later(p.table, p.dims), present=present)

        attached = model.attached
        parameters = {
            name: at_labels(t.collect(engine='in-memory'), {d: (attached.dimensions[d].labels, now[d].labels) for d in changes}).lazy()
            if any(d in changes for d in attached.program.parameters[name].dims) else t
            for name, t in attached.parameters.items()
        }
        return replace(
            model,
            attached=replace(attached, dimensions=now, parameters=parameters),
            variables={n: placed(p) for n, p in base.variables.items()},
            constraints={n: placed(p) for n, p in base.constraints.items()},
        )

    def solve(
        self,
        *,
        solver_name: str = 'highs',
        solver_options: Mapping[str, object] | None = None,
        also_record: Sequence[str] | None = None,
        archive: str | Path | None = None,
        outputs: Iterable[Output] = (),
        start: Result | Start | Literal['previous'] | None = 'previous',
    ) -> Result:
        """Hand the built model to a solver and solve it.

        A solver that can stay loaded is kept between calls, so an updated
        model pushes only its numbers; [`diagnostics`][] counts the solves
        that loaded it again.

        Args:
            solver_name: ``highs``, which ships with the package; ``gurobi``,
                which needs the ``[gurobi]`` extra; or ``xpress``, which needs
                the ``[xpress]`` extra.
            solver_options: Forwarded to the solver verbatim, in its own
                vocabulary, so a time limit is ``time_limit``, ``TimeLimit`` or
                ``timelimit``. Gurobi's are applied when its environment is
                created, so ``ComputeServer``, ``TokenServer`` and
                ``WLSAccessID`` reach it too. The result's
                [`provenance`][specsolve._answer.result.Result.provenance]
                records the value of an option that changes the answer, such
                as a time limit or a gap, and the name alone of any other.
            also_record: Option names whose value the result records as
                well, beside the ones the solver records already, in any
                letter case. Name no credential here: an archive goes to
                shared storage.
            archive: Where to write the spec, the data attached to it **now**,
                and this answer, so that
                [`read_archive`][specsolve._archive.read_archive] gives all
                three back and the model solves again from the file alone. A
                ``.zip`` suffix packs it into one file; anything else is a
                directory. What the build and its solves spent goes in beside
                the answer, as
                [`Metrics`][specsolve._answer.records.Metrics]. Each
                source goes in as the table [`tidy`][] returns, with
                ``specsolve_run`` added, and members are stored uncompressed.
                The answer returned carries the archived
                [`sources`][specsolve._answer.result.Result.sources]: the paths
                under ``sources/`` for a directory, the tables for a zip.
            outputs: Each [`Output`][specsolve.types.Output] the answer
                carries beside the primal, the duals and the declared
                expressions: ``activity`` for the value of each constraint row's terms,
                ``reduced_cost`` for each variable's reduced cost, ``slack``
                for each constraint's distance to binding, and ``basis`` for
                the basis status each variable and constraint ended on, read
                with ``variable_basis`` and ``constraint_basis``. The result and its archive
                carry these and nothing else, and the reader of one not asked
                for refuses.
            start: What the solve begins from; it changes how the solver gets
                to the optimum, never which one. ``'previous'``, the default,
                carries on from the last solve: in the solver it left loaded,
                or, after an update that loads one again, an LP from the
                basis it ended on. Other solver options begin from nothing.
                ``None`` begins from nothing. An earlier answer, live or read
                from an archive, or a
                [`Start`][specsolve.types.Start] of tables keyed by reader, is
                matched by coordinate, so one from another build of the spec,
                with rows or columns gained or lost, starts it too. An LP starts from a basis where one is given, which an
                answer carries when solved with ``outputs={'basis'}``: a
                coordinate it leaves out starts at a bound if it is a
                variable's, and not binding if it is a constraint's. Otherwise
                an LP, and a mixed-integer model always, starts from values,
                which the solver completes and repairs. Where a solver takes
                values for an LP and no gain from them is known, the solve
                warns.

        Returns:
            The solution, holding this model.

        Raises:
            SpecsolveError: A solver name nothing serves, one this environment
                cannot run, a bare string as *also_record* or *outputs*, a
                name in *outputs* that is not an output, a *start* word other
                than ``'previous'``, or a *start* this
                model or solver cannot start from: a key that names no reader, a table naming no entry or
                lacking its dimensions, a basis status outside the five words, a
                basis alone for a mixed-integer model, a start that lands on
                no coordinate, or values for an LP that the solver cannot
                take.
            LayoutError: An *archive* directory that already holds something,
                refused before the solve.
        """
        self._clock.start()
        return self._solve(SolveOptions.of(solver_name, solver_options, also_record, outputs), start, archive)

    def _solve(
        self,
        options: SolveOptions,
        start: Result | Start | Literal['previous'] | None = 'previous',
        archive: str | Path | None = None,
    ) -> Result:
        """[`solve`][] with its options already checked; starts no clock, so its laps run on from the build or update.

        An archive's metrics row is written last, so its ``archive_seconds``
        covers every other member; writing and landing it are in [`timings`][],
        not in the row.
        """
        out = None if archive is None else Path(archive)
        if out is not None:
            parquet.require('archive=')
            check_the_target(out)
        if isinstance(start, Mapping):
            read = self._read_start(start)
        else:
            refuse_unknown_start(start, self._program)
            read = start
        solver, reloaded = self._handoff(options.solver_name, options.solver_options, start=read)
        self._clock.count_a_solve(reloaded=reloaded)
        model = self._standing('to hand over')
        vectors = solver.run(model.tables, basis='basis' in options.outputs)
        self._clock.lap('solve')
        self._solved = vectors.status
        solved = readback.result(
            model, vectors, options.solver_name, partial(expression_node, self._spec), options.outputs
        )
        answered = self._with_record_fields(solved, options.solver_name, options.solver_options, options.also_record)
        self._clock.lap('readback')
        answered = replace(answered, _answer=replace(answered._answer, metrics=self._metrics(self._clock.run)))
        if out is not None:
            answered = self._archive(out, answered)
        self._clock.next_run()
        return answered

    def _read_start(self, start: Start) -> dict[str, dict[str, pl.LazyFrame]]:
        """*start*'s tables read against this build, as a solver takes them; a closed model is refused before its names."""
        dimensions = self._standing('to start').attached.dimensions
        refuse_unknown_start(start, self._program)
        return read_start(cast('Mapping[str, Mapping[str, Source]]', start), self._program, self._tidied, dimensions)

    def _archive(self, out: Path, answered: Result) -> Result:
        """Write this model, what is attached to it now, and *answered* to *out*; *answered* with the row it recorded.

        The metrics row is the last member written, so its ``archive_seconds``
        covers every other one.
        """

        def metrics() -> pl.DataFrame:
            nonlocal answered
            self._clock.lap('archive')
            recorded = self._metrics(self._clock.run)
            answered = replace(answered, _answer=replace(answered._answer, metrics=recorded))
            return pl.DataFrame([recorded._asdict()], schema_overrides=METRICS_SCHEMA)

        write_archive(out, self._spec, self._tidied, answer=answered._save, metrics=metrics)
        answered = replace(answered, _sources=carried_sources(out, self._tidied))
        self._clock.lap('archive')
        return answered

    def _handoff(
        self,
        solver_name: str,
        solver_options: Mapping[str, object] | None,
        *,
        start: Result | Mapping[str, Mapping[str, pl.LazyFrame]] | Literal['previous'] | None = 'previous',
    ) -> tuple[sinks.Solver, bool]:
        """[`solve`][] up to the run, lapped as ``handoff``: the solver, and whether it was loaded again.

        A load or push that raises leaves no solver loaded, so the next handoff
        loads one. Counts no solve, so a benchmark that times this alone leaves
        the counters true.
        """
        lap = self._clock.lap
        model = self._standing('to hand over')
        if self._reached is not None and start == 'previous' and self._solver is not None:
            current, reached = self._solver, self._reached
            if current.name == solver_name and current.has_options(solver_options):
                current.push(model.tables, reached)
                self._loaded, self._reached, self._solved = model, [], None
                lap('handoff', 'push')
                return current, False
        self._reached = []
        matched = None if start is None or isinstance(start, str) else readback.matched_start(model, start, solver_name)
        lap('handoff', 'match')
        self.check_sink(solver_name)
        self._solved = None
        lap('handoff', 'capability')
        current, self._solver = self._solver, None
        was, self._loaded = self._loaded, model
        carried = None if was is None or start != 'previous' else partial(readback.carried_basis, was, model)
        self._solver = sinks.loaded(current, solver_name, model.tables, solver_options, carried)
        reloaded = self._solver is not current
        lap('handoff', 'solver_instance' if reloaded else 'push')
        if not reloaded and start != 'previous':
            self._solver.start(None)
        if matched is not None:
            self._solver.start(matched)
        lap('handoff', 'start')
        return self._solver, reloaded

    def _metrics(self, run: int | None = None) -> Metrics:
        """The last build's sizes with the clocks over the whole life or over *run*."""
        measured = self._measured
        return self._clock.metrics(measured.columns, measured.rows, measured.nonzeros, run)

    def _with_record_fields(
        self,
        answer: Result,
        solver_name: str,
        solver_options: Mapping[str, object] | None,
        also_record: Sequence[str],
    ) -> Result:
        """*answer* with what only this model knows of the solve: when it ended, its provenance and the spec.

        Every step between the read-back and the caller lives here, so the read
        benchmark, which builds an answer without a solver, pays what a solve
        pays. Only an option on the solver's ``recorded_options`` keeps its
        value: an archive goes to storage other people read, and a list of what
        to hide would leak whatever it missed. The options are one JSON object,
        since several BI tools cannot read a column of structs, in strict JSON:
        a numpy scalar as its Python number, and a non-finite float as the
        string ``"inf"``, ``"-inf"`` or ``"nan"``, as ``time_limit=inf`` is
        HiGHS's own default.
        """
        served = sinks.solver(solver_name)
        recorded = served.recorded_options | {name.casefold() for name in also_record}
        options: dict[str, object] = {}
        for name, value in (solver_options or {}).items():
            kept = value.item() if isinstance(value, np.generic) else value
            if isinstance(kept, float) and not math.isfinite(kept):
                kept = str(kept)
            options[name] = kept if name.casefold() in recorded else NOT_RECORDED
        provenance = Provenance(
            solver_name,
            installed_version(served.requires[0]),
            json.dumps(options, sort_keys=True, default=str, allow_nan=False),
            installed_version('specsolve'),
            installed_version('mathspec'),
        )
        record = answer._answer.record._replace(solved_at=datetime.now(UTC), **provenance._asdict())
        return replace(answer, _spec=self._spec, _answer=replace(answer._answer, record=record))

    def write(self, path: str | Path, *, names: bool = False) -> Path:
        """Write the built model to *path*, in the format its suffix names.

        Args:
            path: Where to write; the suffix picks the format.
            names: Name each column and row by its entry and coordinate,
                ``p(2030,wind)`` and ``balance(2030)``, rather than ``x7`` and
                ``c3``. A label keeps letters, digits and
                ``!"#$%&'.;?@`{|}~`` and writes any other character as ``_``;
                an entry with no dimensions is ``total()``. LP and MPS name a
                model the same way either way.

        Returns:
            The path written.

        Raises:
            ValueError: A suffix nothing writes.
            SpecsolveError: What [`check_sink`][] refuses for this suffix and
                *names*.
        """
        self._clock.start()
        path = Path(path)
        suffix = path.suffix.lower()
        chosen = sinks.writer(suffix)
        self.check_sink(suffix)
        built = self._standing('to hand over')
        chosen.write(built.tables, path, readback.file_names(built) if names else NUMBERED)
        self._clock.lap('write')
        return path

    def check_sink(self, sink: str, *, names: bool = False) -> None:
        """Refuse the built model where *sink* cannot take it; no solve, no file.

        ::

            sps.build('dispatch.yaml', sources).check_sink('highs')

        The answer is read off the built model, not the file: a square the
        data prices at zero, an integer variable with no built column or a set
        with no members asks for nothing. [`solve`][] and [`write`][] refuse
        exactly what this refuses, with the same message.

        Args:
            sink: A solver name (``highs``, ``gurobi``, ``xpress``) or an
                output suffix (``.lp``, ``.mps``).
            names: Also refuse what [`write`][]'s *names* refuses: two
                coordinates of one entry that write as one name. Read
                by an output suffix only.

        Raises:
            SpecsolveError: A construct the sink cannot take, naming it and the
                sinks that do; a name belonging to no sink; *names* for a sink
                that writes no file; or, with *names*, two coordinates of one
                entry that write as one name.
        """
        built = self._standing('to hand over')
        if (refused := sinks.refusal(built.tables, sink)) is not None:
            raise SpecsolveError(refused)
        if names and sink.lower() not in sinks.WRITERS:
            raise SpecsolveError(f'names= is read by a written file ({", ".join(sinks.WRITERS)}), not by {sink!r}.')
        if names:
            readback.file_names(built)

    def row(self, name: str, /, **coordinate: Label) -> ConstraintRow:
        """One built constraint row at one coordinate — its terms, sense and constant.

        The verb for *this row is wrong and I do not know why*. It reads the
        **built** model and needs no solve: a term whose variable was absent
        is missing, and a row a ``where`` leaves absent is not there at all. A
        column has no reader: a variable's bounds are in the spec, and its
        coefficients are this read transposed.

        Args:
            name: A declared constraint. Positional, so a dimension may be
                called ``name``.
            coordinate: One label per dimension of that constraint, all of them.

        Returns:
            The terms as ``(variable, coordinate, coefficient)``, beside the
            comparison and the constant.

        Raises:
            SpecsolveError: No constraint is called *name*, or the coordinate names the wrong dimensions, holds a label
                its dimension cannot hold, matches no row the build produced,
                or the model has been closed.

        Example:
            >>> print(model.row('balance', snapshot=1))  # doctest: +SKIP
            balance[snapshot=1]: +1 p[snapshot=1, tech=wind] +50 p[snapshot=1, tech=gas] >= 60
        """
        return readback.row(self._standing(f"to read '{name}' out of"), name, coordinate)

    def infeasible_subsystem(self) -> InfeasibleSubsystem:
        """The rows and bounds that make the last solve infeasible, by entry and coordinate.

        The verb for *this model has no solution and I do not know why*. It
        asks the solver that ran the last solve for an IIS (irreducible
        infeasible subsystem). The search runs only on this call, since it can
        cost more than the solve, and under the solve's ``solver_options``, so
        a solver's IIS settings and time limit go there. Read a member row's
        terms with [`row`][].

        Every sink finds one for a linear model. For a discrete model, every
        sink leaves out the integrality that makes the rows and bounds
        conflict, and ``highs`` can find none where integrality causes the
        conflict.

        Raises:
            SpecsolveError: The model has not been solved since it was built,
                updated or closed; the last solve was not infeasible; or the
                solver found no subsystem, or stopped at a limit before it was
                irreducible.

        Example:
            >>> model.solve().termination_condition  # doctest: +SKIP
            'infeasible'
            >>> print(model.infeasible_subsystem())  # doctest: +SKIP
            balance[snapshot=1] == 200
            p[snapshot=1, tech=gas] <= 100 (upper bound)
            p[snapshot=1, tech=wind] <= 50 (upper bound)
        """
        if self._solved is None:
            raise SpecsolveError(
                'there is no solve to explain: this model has not been solved since it was built, '
                'updated or closed. Solve it, and ask infeasible_subsystem() while the last solve is the infeasible one.'
            )
        if self._solved.termination_condition != 'infeasible':
            raise SpecsolveError(
                f'an infeasible subsystem explains why a model has no solution, and the last solve '
                f'terminated {self._solved.termination_condition!r} rather than infeasible.'
            )
        assert self._solver is not None, 'a solve leaves a solver, and whatever drops it drops the status too'
        model = self._standing('to hand over')
        found = self._solver.infeasible_subsystem()
        if found is None:
            raise SpecsolveError(
                _no_infeasible_subsystem_message(self._solver.name, readback.discrete_variables(model))
            )
        return readback.infeasible_subsystem(model, found)

    def _evaluator(
        self,
        primals: Mapping[str, pl.DataFrame],
        duals: Mapping[str, pl.DataFrame] | None,
        no_duals: str | None,
    ) -> Callable[[str | Mapping[str, object]], pl.DataFrame]:
        """The reader of an expression the file never named, over a saved solution laid back on this build."""
        built = self._standing('to hand over')
        return readback.evaluator(built, primals, duals, no_duals, partial(expression_node, self._spec))

    def metrics(self) -> Metrics:
        """This model's size, counters and clocks over its whole life, taken now.

        ``solves`` counts every solve, and each clock sums every lap of its
        phase in [`timings`][]. A result's
        [`metrics`][specsolve.types.Result.metrics] is its run's, frozen when
        it was handed back, so an archive's landing, which comes after, is in
        the run here and not in the result. Answerable after [`close`][], and
        after a build that raised, which leaves the sizes at zero.
        """
        return self._metrics()

    def timings(self) -> pl.DataFrame:
        """Every lap of this model's life, one row each: ``(run, phase, step, entry, seconds)``.

        Each lap begins where the one before it ended, so the rows of a phase
        add up to its ``*_seconds`` in [`metrics`][], and the rows of a run to
        what the model took between handing back two results. ``run`` counts
        the results handed back before the lap: ``0`` up to the first.
        ``step`` says what a lap did inside a phase that has steps, and
        ``entry`` names the entry it built. The build's steps are
        ``variables``, ``sos`` and ``constraints``, one row per entry; the
        ``objective``, which has no name; ``matrix``, every constraint's share
        stacked into one matrix in row order; and ``sink_tables``, the rest of
        what a solver is handed. An entry's seconds are its own: they hold when the
        entries build in another order. An update logs an entry it takes from
        the build before as ``kept``, the objective under the name
        ``objective``. The tidy's steps are ``read``, every path read at once, and ``shape``, one row per dimension, mapping and
        parameter, each shaped to its columns and their types, the first
        parameter's also holding every parameter's shaping, and a last row
        with no entry for the refusal that needs every source read. The
        attach's steps are ``encode``, one row per table and parameter,
        its labels turned into its dimensions' own type; ``content``, one row
        per table and parameter, checked to hold only its dimensions'
        labels, no coordinate twice, and a row wherever it refuses to lack
        one; ``fill``, the missing rows a divisor reads written in;
        ``specialize``, each condition the data decides read once and the
        program rewritten with them; and ``assumptions``, the spec's
        assumptions checked. An update logs a ``shape``, ``encode`` and
        ``content`` row only for a parameter it reads again. The
        handoff's steps are ``match``, the ``start=`` matched to this build; ``capability``, the
        solver checked to take the model; ``push``, the loaded solver kept and the new
        numbers pushed onto it, or ``solver_instance``, a new solver instance
        given the model, the loaded one closed, as
        [`solver_instances`][specsolve._answer.records.Metrics.solver_instances]
        counts them; and ``start``, the start given to the solver, or its last
        solve forgotten. The same steps for every
        solver. Elsewhere both are null.
        """
        return self._clock.timings()

    def diagnostics(self) -> Diagnostics:
        """What the build looks like that the answer does not show: what it left out and how its numbers spread.

        Answerable after [`close`][], and after a build that raised. A raise
        leaves the sizes at zero, since they are taken once a model is whole,
        and everything measured before it stands.
        """
        self._measure_again()
        return self._measured.diagnostics()

    def _measure_again(self) -> None:
        """The ranges of each entry an update followed, read off its numbers."""
        model, measured = self._built, self._measured
        if model is None:
            return
        for kind, name in self._stale:
            t = model.tables
            if kind == 'variable':
                p = model.variables[name]
                measured.bounds[name] = _magnitude_range(*(t.cols[c].slice(p.start, p.height).to_numpy() for c in (InternalColumn.LB, InternalColumn.UB)))
            elif kind == 'constraint':
                p = model.constraints[name]
                lo, hi = t.row_starts[p.start], t.row_starts[p.start + p.height]
                measured.constant[name] = _magnitude_range(t.rows[InternalColumn.CONSTANT].slice(p.start, p.height).to_numpy())
                measured.coefficients[name] = _magnitude_range(t.matrix[InternalColumn.COEFFICIENT].slice(lo, hi - lo).to_numpy())
            else:
                measured.objective_range = _magnitude_range(t.obj[InternalColumn.COEFFICIENT].to_numpy())
        self._stale = set()

    def close(self) -> None:
        """Release the built model, and any solver still holding it. A [`Result`][] keeps its own tables."""
        if self._solver is not None:
            self._solver.close()
            self._solver = None
        self._built = self._loaded = None
        self._solved = None

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.close()
        return False


def _no_infeasible_subsystem_message(solver_name: str, discrete: Sequence[str]) -> str:
    """Why an infeasible solve's solver found no subsystem."""
    if discrete and solver_name == 'highs':
        return (
            f'HiGHS found no subsystem, and this model declares integer variables '
            f'({", ".join(discrete)}), so integrality may be what conflicts, which HiGHS can search '
            f'without. Solve with gurobi or xpress, which search with it.'
        )
    return (
        f'the model is infeasible, and the {solver_name} sink found no subsystem that explains it. The '
        f"search runs under the solve's own solver_options, so a time limit there can stop it short."
    )


def build(spec: SpecLike, sources: Mapping[str, Source]) -> Model:
    """Attach *sources* to *spec* and build it — the model with your data on it.

    Args:
        spec: As [`check`][] takes it.
        sources: Parameter names to parquet paths or in-memory tables, and
            dimension names to their labels — a table of labels, a parquet path,
            or a bare sequence — wherever the YAML declares none. The shapes a
            value may take, and what attaching refuses, are
            [the data contract](https://specsolve.readthedocs.io/en/latest/reference/data/).
            Each is read once and kept without a copy, so it must not change
            while the model or its answers are in use; change data through
            [`Model.update`][].

    Returns:
        The built model.

    Raises:
        LanguageError: A construct outside the language.
        DataError: A source that is missing, unreadable, or the wrong shape.
    """
    return Model(spec, sources)


def solve(
    spec: SpecLike,
    sources: Mapping[str, Source],
    *,
    solver_name: str = 'highs',
    solver_options: Mapping[str, object] | None = None,
    also_record: Sequence[str] | None = None,
    archive: str | Path | None = None,
    outputs: Iterable[Output] = (),
    start: Result | Start | None = None,
) -> Result:
    """Build *spec* and solve it in one call.

    To solve the same spec again with new numbers, use [`build`][] and
    [`Model.update`][].

    Args:
        spec: As [`check`][] takes it.
        sources: As [`build`][] takes them.
        solver_name: As [`Model.solve`][] takes it.
        solver_options: As [`Model.solve`][] takes them.
        also_record: As [`Model.solve`][] takes them.
        archive: As [`Model.solve`][] takes it — a ``.zip``, or a directory.
        outputs: As [`Model.solve`][] takes them.
        start: As [`Model.solve`][] takes it.

    Returns:
        The solution. It owns its tables; the model and the solver are
        released before this returns.

    Raises:
        SpecsolveError: A solver name nothing serves, or *outputs* that
            [`Model.solve`][] refuses — both checked before the build — or as
            [`Model.solve`][] raises.
    """
    options = SolveOptions.of(solver_name, solver_options, also_record, outputs)
    model = build(spec, sources)
    try:
        return model._solve(options, start, archive)
    finally:
        model.close()


def write(
    spec: SpecLike,
    sources: Mapping[str, Source],
    path: str | Path,
    *,
    names: bool = False,
) -> Path:
    """Build *spec* and write it to *path*, in the format its suffix names.

    Args:
        spec: As [`check`][] takes it.
        sources: As [`build`][] takes them.
        path: Where to write; ``.lp`` and ``.mps`` ship, and name a model's
            columns and rows the same way.
        names: Name each column and row by its entry and coordinate, as
            [`Model.write`][specsolve._api.Model.write] does.

    Returns:
        The path written.

    Raises:
        ValueError: A suffix nothing writes — checked before the build.
        SpecsolveError: A construct the format has no section for, read off the
            built model, naming the sinks that take it; or, with *names*, two
            coordinates of one entry that write as one name.
    """
    sinks.writer(Path(path).suffix.lower())
    with build(spec, sources) as model:
        return model.write(path, names=names)


@dataclass(frozen=True)
class SolveOptions:
    """How one call solves, checked by [`of`][specsolve._api.SolveOptions.of] before anything is read or built.

    So a sweep's first slice is not the first to find out, and a sweep hands
    the same one to every slice, pickled where a slice runs in another process.
    """

    solver_name: str
    solver_options: dict[str, object] | None
    also_record: tuple[str, ...]
    outputs: frozenset[Output]

    @classmethod
    def of(
        cls,
        solver_name: str,
        solver_options: Mapping[str, object] | None,
        also_record: Sequence[str] | None,
        outputs: Iterable[str],
    ) -> SolveOptions:
        """The options a verb was called with, in the types a solve reads; refuses what no solve can run with."""
        if isinstance(also_record, str):
            raise SpecsolveError(
                f'also_record={also_record!r} is one string, which would name each of its letters. '
                f'Pass a list: also_record=[{also_record!r}].'
            )
        _refuse_a_value_not_recorded(solver_options)
        asked = _checked_outputs(outputs)
        sinks.solver(solver_name)
        return cls(solver_name, dict(solver_options or {}) or None, tuple(also_record or ()), asked)


def _refuse_a_value_not_recorded(solver_options: Mapping[str, object] | None) -> None:
    """Refuse an option whose value is the marker an archive writes for a value it did not keep.

    The marker reaches a call through a result's solver settings; passed on,
    the solver would run on a string nobody chose.
    """
    unrecorded = [
        name for name, value in (solver_options or {}).items() if isinstance(value, str) and value == NOT_RECORDED
    ]
    if unrecorded:
        raise SpecsolveError(
            f"solver_options gives {', '.join(map(repr, sorted(unrecorded)))} the value '{NOT_RECORDED}', which an "
            f'archive writes for a value it did not keep. Pass the value itself, or drop the option. To keep a '
            f'value in later archives, name the option in also_record.'
        )


def _checked_outputs(outputs: Iterable[str]) -> frozenset[Output]:
    """*outputs* as the outputs an answer carries on request; refuses a bare string and a name that is no output."""
    if isinstance(outputs, str):
        raise SpecsolveError(
            f'outputs={outputs!r} is one string, which would name each of its letters. '
            f'Pass a set: outputs={{{outputs!r}}}.'
        )
    asked = frozenset(outputs)
    if unknown := sorted(asked - set(OUTPUTS)):
        raise SpecsolveError(
            f'outputs names {", ".join(map(repr, unknown))}, and an answer carries only '
            f'{", ".join(map(repr, OUTPUTS))} on request. The primal, the duals and the declared '
            f'expressions are carried always and are not named here.'
        )
    return frozenset(OUTPUTS).intersection(asked)


# ---------------------------------------------------------------------------
# what a solve starts from
# ---------------------------------------------------------------------------


class Start(TypedDict, total=False):
    """What a solve starts from, given as tables: under the name of each reader, a table per entry in that reader's shape.

    Each table is ``(dims…, value)`` and is matched by coordinate, so it may
    leave out entries and coordinates. ``primal`` gives values, and
    ``variable_basis`` and ``constraint_basis`` give a basis status in
    [`Result.variable_basis`][]'s words, as a string or as that ``Enum``. An
    earlier [`Result`][] is the same, from the tables it carries. Given to
    [`solve_over`][specsolve._sweep.solve_over.solve_over], a table that carries the
    sliced dimension is cut per slice, as a source is.

    Example::

        start: Start = {
            'primal': {'on': on},
            'variable_basis': {'p': p_status},
            'constraint_basis': {'balance': balance_status},
        }
    """

    primal: Mapping[str, pl.DataFrame]
    variable_basis: Mapping[str, pl.DataFrame]
    constraint_basis: Mapping[str, pl.DataFrame]


def refuse_unknown_start(start: object, program: Program) -> None:
    """Refuse a *start* word but ``'previous'``, a key no reader takes, or an entry its reader lacks; asks the names alone."""
    if isinstance(start, str) and start != 'previous':
        raise SpecsolveError(f"start= takes 'previous' as a word, and not {start!r}.")
    if not isinstance(start, Mapping):
        return
    readers = tuple(Start.__annotations__)
    if unknown := sorted(set(start) - set(readers)):
        raise SpecsolveError(
            f'start= takes, under the name of the reader that returns it, a table per entry: '
            f'{", ".join(map(repr, readers))}, and not {", ".join(map(repr, unknown))}.'
        )
    for reader, tables in cast('Mapping[str, Mapping[str, Source]]', start).items():
        per = ENTRIES[reader]
        declared = program.constraints if per == 'constraint' else program.variables
        if missing := next((name for name in tables if name not in declared), None):
            raise SpecsolveError(f'start= names under {reader!r} an {unknown_name_message(per, missing, declared)}')
