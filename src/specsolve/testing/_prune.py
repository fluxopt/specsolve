"""A spec cut down to what one network builds, guarded so that it refuses a network that needs more.

The cut is decided by the data and the rest follows from the file: an entry
that the data builds nothing for is deleted, then every entry that nothing
kept reads. Each deletion of the first kind leaves an assumption behind,
which holds on the data and fails on data that would build a row of what
was deleted. So the smaller spec builds the model the spec builds on every
network it accepts.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from mathspec import program

from specsolve._api import attach_sources
from specsolve._engine.specialize import false_under
from specsolve._inputs import as_program, as_spec

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mathspec.program import Condition, Mask, Program

    from specsolve._inputs import Source, SpecLike

    type Written = dict[str, dict[str, object]]

#: The sections whose entries build rows or check data, so a spec keeps one unless the data rules it out.
_ROOTS = ('variables', 'constraints', 'piecewise', 'assumptions')

#: The sections whose entries are kept only where a kept entry reads them.
_READ = ('dimensions', 'relations', 'parameters', 'conditions', 'expressions', 'macros')

_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def prune(spec: SpecLike, sources: Mapping[str, Source]) -> tuple[dict[str, object], frozenset[str]]:
    """*spec* less every entry *sources* builds nothing for, and every entry left that nothing reads.

    An entry is deleted where it spans a dimension without a label, or where
    its ``where:`` is false at every coordinate for a reason the data settles
    everywhere, such as a flag that is false for every row. A ``cases:`` arm
    whose ``when:`` is false so is deleted the same way. A variable that a
    kept entry still reads is kept. A ``where:`` that holds at some
    coordinate is kept, even where its terms leave nothing to build.

    Each deletion adds an assumption under ``assumptions:``: the fact that
    settled the ``where:``, such as ``NOT committable``, one per fact, or a
    count of the labels of a dimension without one, which must be 0.
    So the pruned spec refuses data on which the spec would build a row that
    the pruned spec lacks, and builds the same model on any other data.
    Check that with [`assert_build_equal`][specsolve.testing.assert_build_equal],
    passing the deleted names as ``removed=``.

    Returns:
        The pruned spec, as a mapping in the form of a spec file, and the
        names it no longer declares. Pass *sources* less those names to it:
        a build refuses a source the spec does not declare.

    Raises:
        DataError: As [`build`][specsolve.build] refuses *sources*.
    """
    declared = as_spec(spec)
    attached = attach_sources(as_program(declared.expand()), sources)[1]
    whole = declared.to_dict()
    written: Written = {key: cast('dict[str, object]', held) for key, held in whole.items() if isinstance(held, dict)}
    empty = {
        d: _no_labels(d, written['dimensions'][d])
        for d in declared.program.dimensions
        if not attached.dimensions[d].size
    }
    written, cut = _cases_cut(declared.program, written, attached.settled, empty)
    deleted, ruled = _deleted(declared.program, written, attached.settled, empty)
    pruned: Written = {
        section: {name: entry for name, entry in entries.items() if (section, name) not in deleted}
        if section in _ROOTS
        else entries
        for section, entries in written.items()
    }
    pruned.setdefault('assumptions', {}).update(_guards(written, ruled | cut, empty))
    pruned = _unread_dropped(pruned)
    return whole | pruned, frozenset(_names(written) - _names(pruned))


def _cases_cut(
    compiled: Program, written: Written, settled: Mapping[Condition, bool], empty: Mapping[str, str]
) -> tuple[Written, dict[str, list[str]]]:
    """*written* less each ``cases:`` arm whose ``when:`` the data settles false, and the facts that settle each.

    An arm is named ``<expression>.<arm>``. An entry left with ``otherwise:``
    alone is written as that expression. An entry keeps every arm where the
    arms left are not over each dimension its ``dims:`` names: mathspec
    refuses a ``dims:`` the expression is not over, and an entry that reads
    the expression over that dimension would not carry it either.
    """
    expressions = dict(written.get('expressions', {}))
    cut: dict[str, list[str]] = {}
    for name, entry in expressions.items():
        cases = _entry_field(entry, 'cases')
        held = compiled.expressions[name].expression
        if not isinstance(entry, dict) or not isinstance(cases, dict) or not isinstance(held, program.Cases):
            continue
        dead = {
            arm: facts
            for arm, region in zip(cases, held.regions, strict=False)
            if (facts := _facts(region.when, settled, empty)) is not None
        }
        live = {arm: case for arm, case in cases.items() if arm not in dead}
        spanned = {
            d
            for arm, region in zip([*cases, 'otherwise'], held.regions, strict=True)
            if arm not in dead
            for d in (*(region.when.dims if arm in live else ()), *region.value.dims)
        }
        if not dead or not spanned.issuperset(held.dims):
            continue
        cut |= {f'{name}.{arm}': facts for arm, facts in dead.items()}
        rest = {key: value for key, value in entry.items() if key not in ('cases', 'otherwise')}
        expressions[name] = rest | (
            {'cases': live, 'otherwise': entry['otherwise']} if live else {'expression': entry['otherwise']}
        )
    return ({**written, 'expressions': expressions} if expressions else written), cut


def _deleted(
    compiled: Program, written: Written, settled: Mapping[Condition, bool], empty: Mapping[str, str]
) -> tuple[set[tuple[str, str]], dict[str, list[str]]]:
    """The entries the data builds nothing for, as ``(section, name)``, and the facts that rule out each, by name.

    A variable that some entry left in place reads is taken back out of the
    deletion, until none is: deleting a variable a constraint reads would
    leave the constraint reading a name the spec does not declare.
    """
    ruled: dict[tuple[str, str], list[str]] = {}
    for section, name, dims, where in _gated(compiled):
        if crossed := sorted(set(empty).intersection(dims)):
            ruled[section, name] = [empty[crossed[0]]]
        elif where is not None and (facts := _facts(where, settled, empty)) is not None:
            ruled[section, name] = facts
    while kept_read := {key for key in ruled if key[0] == 'variables' and key[1] in _reads(written, set(ruled))}:
        for key in kept_read:
            del ruled[key]
    return set(ruled), {name: facts for (_, name), facts in ruled.items()}


def _gated(compiled: Program) -> Iterator[tuple[str, str, tuple[str, ...], Mask | None]]:
    """Each entry that builds rows or checks data, with the dimensions it spans and the ``where:`` that gates it."""
    for name, v in compiled.variables.items():
        yield 'variables', name, v.dims, v.where
    for name, c in compiled.constraints.items():
        yield 'constraints', name, c.dims, c.where
    for name, p in compiled.piecewise.items():
        yield 'piecewise', name, (*p.frame, p.along), p.where
    for name, a in compiled.assumptions.items():
        yield 'assumptions', name, (*a.holds.dims, *(a.where.dims if a.where is not None else ())), a.where


def _guards(written: Written, ruled: dict[str, list[str]], empty: Mapping[str, str]) -> dict[str, object]:
    """One assumption per fact that rules an entry or an arm out, naming what it rules out."""
    taken = _names(written)
    dims = {fact: dim for dim, fact in empty.items()}
    by_fact: dict[str, list[str]] = defaultdict(list)
    for name, facts in sorted(ruled.items()):
        for fact in facts:
            by_fact[fact].append(name)
    guards: dict[str, object] = {}
    for fact, names in sorted(by_fact.items(), key=lambda item: (item[0] not in dims, item[0])):
        if fact in dims:
            name, said = f'no_{dims[fact]}', f'{dims[fact]} has no label, so {_listed(names)} build nothing'
        else:
            name, said = f'pruned_{names[0].split(".")[0]}', f'{_listed(names)} build nothing while this holds'
        guards[_fresh(name, taken)] = {'holds': fact, 'description': said}
    return guards


def _facts(where: Mask, settled: Mapping[Condition, bool], empty: Mapping[str, str]) -> list[str] | None:
    """The conditions that hold on the data and together make *where* false everywhere.

    ``None`` where *where* holds at some coordinate, or where a fact it
    needs has no spelling as a condition: an entry no assumption can guard
    stays. A count along a dimension without a label is settled by the
    dimension, so its fact is the count of the dimension's labels.
    """
    if not false_under(where, settled):
        return None
    facts = [
        empty[atom.over]
        if isinstance(atom, program.CountComparison) and atom.over in empty
        else _fact(atom, settled[atom])
        for atom in _deciding(where, settled)
    ]
    return None if None in facts else sorted({fact for fact in facts if fact is not None})


def _deciding(where: Mask, settled: Mapping[Condition, bool]) -> list[Condition]:
    """The settled atoms of *where* that rule it out, fewer where fewer do.

    Each is dropped in turn where the rest still settle *where* false, so
    ``committable AND p_nom_mod > 0`` with both false keeps one of them: a
    guard on fewer facts refuses fewer networks than it has to.
    """
    held: list[Condition] = [atom for atom in where.atoms if atom in settled]
    for atom in list(held):
        rest = [a for a in held if a != atom]
        if false_under(where, {a: settled[a] for a in rest}):
            held = rest
    return held


def _fact(atom: Condition, value: bool) -> str | None:
    """*atom* as a condition that holds where it reads *value*, or ``None`` where it is not one a file writes alone."""
    match atom:
        case program.ParameterDefined(name=name) | program.RelationDefined(name=name):
            text = name
        case program.ParameterComparison(name=name, op=op, value=literal):
            shown = _literal(literal)
            text = None if shown is None else f'{name} {op} {shown}'
        case program.RelationComparison(name=name, column=column, op=op, value=literal):
            shown = _literal(literal)
            text = None if shown is None else f'{name}[{column}] {op} {shown}' if column else f'{name} {op} {shown}'
        case _:
            text = None
    if text is None or value:
        return text
    return _negated(text)


def _literal(value: object) -> str | None:
    """*value* as a condition writes it, or ``None`` for one that has no spelling there."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int | float):
        return repr(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"
    return None


def _negated(condition: str) -> str:
    """``NOT`` *condition*, bracketed unless it is one name."""
    return f'NOT {condition}' if _NAME.fullmatch(condition) else f'NOT ({condition})'


def _no_labels(dim: str, entry: object) -> str:
    """The condition that *dim* has no label: a count along it of a condition true at every label, which is 0.

    The counted condition compares the dimension with a label of its own
    type, as a condition on a dimension has to, and is true whether or not
    that label is one of the dimension's.
    """
    dtype = _entry_field(entry, 'dtype') or 'str'
    labels = _entry_field(entry, 'one_of')
    label = {'int': '0', 'float': '0', 'datetime': "'2000-01-01'"}.get(str(dtype))
    if label is None:
        label = f"'{labels[0]}'" if isinstance(labels, list) and labels else "''"
    return f'count({dim} == {label} OR {dim} != {label}, over={dim}) == 0'


def _unread_dropped(spec: Written) -> Written:
    """*spec* less each entry of the sections in `_READ` that no entry kept reads, to a fixed point."""
    sections = {section: entries for section, entries in spec.items() if section in _READ}
    kept: Written = {section: {} for section in sections}
    read = _tokens({s: e for s, e in spec.items() if s not in _READ})
    while True:
        found = {
            (section, name)
            for section, entries in sections.items()
            for name in entries
            if name in read and name not in kept[section]
        }
        if not found:
            break
        for section, name in found:
            kept[section][name] = sections[section][name]
        read |= _tokens([sections[section][name] for section, name in found])
    return {section: kept.get(section, entries) for section, entries in spec.items()}


def _reads(written: Written, deleted: set[tuple[str, str]]) -> set[str]:
    """Every name an entry outside *deleted* reads, through the sections in `_READ` as far as they go."""
    kept = {
        section: {n: e for n, e in entries.items() if (section, n) not in deleted} if section in _ROOTS else entries
        for section, entries in written.items()
    }
    return _tokens(_unread_dropped(kept))


def _tokens(node: object) -> set[str]:
    """Every name in the strings under *node*, its descriptions apart.

    A label or a keyword that spells a name keeps that entry, which costs a
    smaller cut and never a wrong one.
    """
    if isinstance(node, str):
        return set(_NAME.findall(node))
    if isinstance(node, dict):
        return {t for key, value in node.items() if key != 'description' for t in _tokens(value)}
    if isinstance(node, Sequence):
        return {t for item in node for t in _tokens(item)}
    return set()


def _entry_field(entry: object, key: str) -> object:
    """*key* of an entry written as a mapping, or ``None``."""
    return entry.get(key) if isinstance(entry, dict) else None


def _names(spec: Mapping[str, object]) -> set[str]:
    """Every name *spec* declares, across its sections."""
    return {name for entries in spec.values() if isinstance(entries, dict) for name in entries}


def _fresh(name: str, taken: set[str]) -> str:
    """*name*, or *name* with the first number that makes it a name *taken* does not hold; *taken* then holds it."""
    fresh, n = name, 1
    while fresh in taken:
        n += 1
        fresh = f'{name}_{n}'
    taken.add(fresh)
    return fresh


def _listed(names: list[str]) -> str:
    """*names* as a list in prose."""
    return names[0] if len(names) == 1 else f'{", ".join(names[:-1])} and {names[-1]}'
