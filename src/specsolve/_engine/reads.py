"""Which sources an entry of a program reads, so an update knows which entries a changed source reaches.

An entry is read as a tree, and every name in it that the program declares
counts as read. A construct added to the language is then covered without a
line here, and a name counted for nothing costs a rebuild, never a wrong
model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING

from mathspec import program

from specsolve._names import mapping_source

if TYPE_CHECKING:
    from collections.abc import Iterator


def _names(node: object) -> Iterator[str]:
    """Every string under *node*, without a description, and without a dimension table: the node beside it names the columns it reads."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        yield from _names(tuple(node.items()))
    elif isinstance(node, (tuple, frozenset)):
        for item in node:
            yield from _names(item)
    elif is_dataclass(node) and not isinstance(node, program.DimensionTable):
        for f in fields(node):
            if f.name != 'description':
                yield from _names(getattr(node, f.name))


def sources_of(p: program.Program, *nodes: object) -> frozenset[str]:
    """The sources that *nodes* of *p* read, and the variables they name.

    A parameter is read with the dimensions it is over and what its
    ``missing:`` reads, an alias with the dimension it aliases, a dimension
    with its members, and a mapping with the dimension of its labels.
    """
    mappings: dict[str, list[tuple[str, str]]] = {}
    for subject, table in p.dimension_tables.items():
        for mapping in p.mappings_of(subject):
            mappings.setdefault(mapping, []).append((mapping_source(subject, mapping), table.dim(mapping)))
    found: set[str] = set()
    pending = list(_names(nodes))
    while pending:
        if (name := pending.pop()) in found:
            continue
        for source, dim in mappings.get(name, ()):
            if source not in found:
                found.add(source)
                pending.append(dim)
        if name in p.parameters:
            pending += [*p.parameters[name].dims, *_names(p.parameters[name].missing)]
        elif name in p.dimensions:
            pending += [*filter(None, [p.dimensions[name].alias]), *p.dimensions[name].over]
        elif name in p.conditions:
            pending += _names(p.conditions[name].condition)
        elif name not in p.variables:
            continue
        found.add(name)
    return frozenset(found)


@dataclass(frozen=True)
class EntryReads:
    """What [`sources_of`][] says of each entry, asked once for a program, as no data changes it."""

    variables: Mapping[str, frozenset[str]]
    constraints: Mapping[str, frozenset[str]]
    objective: frozenset[str]

    @classmethod
    def of(cls, p: program.Program) -> EntryReads:
        """Each entry of *p* as compiled, before any data settled a condition of it."""
        return cls(
            {name: sources_of(p, v) - {name} for name, v in p.variables.items()},
            {name: sources_of(p, c) for name, c in p.constraints.items()},
            sources_of(p, p.objective),
        )
