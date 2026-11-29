"""Write PyPSA's `carbon_management` with every component under one dimension, `name`, losing nothing.

    pixi run python -m bench.ab.carbon_management_unified.convert

Reads `../carbon_management/` and writes `spec.yaml` and `sources/` beside
this file. Every entry of PyPSA's spec is kept, and so is every row of its
data. The conversion is mechanical:

- Each component dimension becomes `name`, and each label is prefixed with
  its component, `Generator AL1 0 solid biomass`, since 450 PyPSA names are
  used by two components.
- An entry over a component keeps that component in its `where:`, through
  the marker `in_<Component>`: 1 for a name of that component, absent for
  every other name. A `sum` or `count` over a component multiplies its
  operand by the marker, so that it still adds only that component.
- A family of entries named `<Component>_<attribute>`, one per component, is
  merged into one entry `<attribute>` where every member reads the same once
  so rewritten. Merging is decided to a fixed point, since a member that
  reads an entry of another family reads the same only if that family
  merges too. A family that does not agree keeps one entry per component.
- A relation keyed by a component keeps the rows it refused to miss through
  an assumption, since the names of other components have no row in it.

`unified_spec`, `unified_sources` and `unified_columns` are the three halves
of the conversion; `tests` in `bench/test_harness.py` holds them to building
PyPSA's LP with `specsolve.testing.assert_build_equal`.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import yaml
from mathspec import to_spec

import specsolve as sps

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

HERE = Path(__file__).resolve().parent
CAPTURE = HERE.parent / 'carbon_management'

#: The component dimensions of PyPSA's spec, longest first so that `StorageUnit_` is not read as `Store`.
COMPONENTS = ('StorageUnit', 'Transformer', 'Generator', 'Process', 'Store', 'Line', 'Link', 'Load')

#: The one dimension every component becomes.
NAME = 'name'

#: The sections whose entries are named after their component.
SECTIONS = (
    'parameters',
    'relations',
    'conditions',
    'variables',
    'expressions',
    'constraints',
    'piecewise',
    'assumptions',
    'macros',
)

#: The sections whose names live apart from the rest, as a parameter and a constraint may share a name.
_NAMESPACE = {'constraints': 'constraints', 'assumptions': 'assumptions', 'piecewise': 'piecewise'}

#: A token of expression text: a quoted label, a number, or a name; only names are rewritten.
_TOKEN = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|(?P<name>[A-Za-z_]\w*)""")


def marker(*components: str) -> str:
    """The parameter that is 1 for a name of one of *components* and absent for every other name."""
    return 'in_' + '_'.join(sorted(components))


def component_of(name: str) -> tuple[str, str] | None:
    """``(component, attribute)`` of an entry named after its component, or ``None``."""
    for component in COMPONENTS:
        if name.startswith(f'{component}_'):
            return component, name.removeprefix(f'{component}_')
    return None


@dataclass(frozen=True)
class Plan:
    """What the conversion does to each entry: its new name, and the components it stands for."""

    renamed: dict[tuple[str, str], str]
    """Every entry of the old spec by ``(section, old name)``, with its new name.

    Keyed by section, since a parameter and a constraint may share a name,
    `StorageUnit_p_set`, and merge into different entries.
    """

    tokens: dict[str, str]
    """The new name of each entry that expression text can read: no constraint, assumption or curve."""

    members: dict[tuple[str, str], tuple[str, ...]]
    """Every new entry over `name`, by ``(section, new name)``, with the components it stands for."""

    spans: dict[str, frozenset[str]]
    """Every entry of the old spec, by the components it is indexed over."""

    sums: dict[str, tuple[str, ...]]
    """Every new named expression that adds one sum per component as one sum over all of them, by its components."""


def unified_spec(spec: Mapping[str, object]) -> tuple[dict[str, object], Plan]:
    """*spec* with every component under `name`, and the plan that says what became of each entry."""
    plan = _merged(spec)
    support = _supports(spec, plan)
    out: dict[str, object] = {key: copy.deepcopy(value) for key, value in spec.items() if key not in SECTIONS}
    dimensions = {k: v for k, v in dict(out['dimensions']).items() if k not in COMPONENTS}
    dimensions[NAME] = {'description': 'every component of the network, each label its component and its PyPSA name'}
    out['dimensions'] = dimensions
    out['objective'] = _final(spec['objective'], plan, support)
    for section in SECTIONS:
        entries = dict(spec.get(section) or {})
        written: dict[str, object] = {}
        for old, entry in entries.items():
            new = plan.renamed[(section, old)]
            if new in written:
                continue
            body = _final(entry, plan, support)
            if new in plan.sums and section == 'expressions':
                own = marker(component_of(old)[0])
                body = _retokened(body, {own: marker(*plan.sums[new])})
            if (section, new) in plan.members:
                body = _scoped(section, new, body, plan.members[(section, new)])
            written[new] = body
        out[section] = written
    parameters = dict(out['parameters'])
    for members in _marker_sets(plan):
        parameters[marker(*members)] = {
            'dims': [NAME],
            'missing': 'absent',
            'description': f'1 for a name that is a {" or a ".join(f"`{c}`" for c in members)}, absent for every other name',
        }
    out['parameters'] = parameters
    out['assumptions'] = dict(out['assumptions']) | _kept_refusals(spec, plan)
    return out, plan


def _marker_sets(plan: Plan) -> list[tuple[str, ...]]:
    """Every set of components a marker is written for: each component on its own, and each set an entry stands for."""
    sets = {(c,) for c in COMPONENTS} | set(plan.members.values()) | set(plan.sums.values())
    return sorted(sets, key=lambda s: (len(s), s))


def _final(entry: object, plan: Plan, support: Mapping[str, frozenset[str]]) -> object:
    """*entry* as the unified spec writes it: rewritten, masks it does not need left out, merged sums collapsed."""
    body = _rewritten(entry, plan.tokens, plan.spans, support)
    return _collapsed(body, set(plan.sums)) if plan.sums else body


def _merged(spec: Mapping[str, object]) -> Plan:
    """Which members of each family merge: every group that reads the same once rewritten, to a fixed point.

    A family starts as one group of the members indexed over their own
    component that sum over no component of their own. A group splits into
    the classes of members that read the same, and a class of one member
    leaves it, until no group splits. The largest group of a family takes
    the attribute's name.
    """
    over = _component_dims(spec)
    spans = {
        name: frozenset(dims & set(COMPONENTS))
        for (section, name), dims in over.items()
        if _NAMESPACE.get(section, 'named') == 'named'
    }
    families: dict[tuple[str, str], dict[str, str]] = {}
    for section in SECTIONS:
        for name in spec.get(section) or {}:
            if (owner := component_of(name)) is not None:
                families.setdefault((section, owner[1]), {})[owner[0]] = name
    taken = _plain_names(spec)
    groups: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    summing: set[tuple[str, str]] = set()
    for key, family in families.items():
        entries = dict(spec[key[0]])
        able = tuple(
            c
            for c in COMPONENTS
            if c in family and c in over.get((key[0], family[c]), set()) and not _sums_over(entries[family[c]], c)
        )
        adds = tuple(
            c
            for c in COMPONENTS
            if key[0] == 'expressions'
            and c in family
            and c not in over.get((key[0], family[c]), set())
            and _sums_over(entries[family[c]], c)
        )
        if len(able) > 1:
            groups[key] = [able]
        elif len(adds) > 1:
            groups[key] = [adds]
            summing.add(key)
        else:
            groups[key] = []
    while True:
        while True:
            renamed = _renamed(spec, families, groups, taken)
            tokens = _tokens(renamed)
            split = {
                key: _split(spec, key[0], families[key], gs, tokens, spans, key in summing)
                for key, gs in groups.items()
            }
            if split == groups:
                break
            groups = split
        unread = {
            key: [g for g in gs if _added_wherever_read(spec, [families[key][c] for c in g])]
            for key, gs in groups.items()
            if key in summing
        }
        if all(unread[key] == groups[key] for key in unread):
            break
        groups |= unread
    members: dict[tuple[str, str], tuple[str, ...]] = {}
    for (section, _), family in families.items():
        for component, old in family.items():
            if component in over.get((section, old), set()):
                key = (section, renamed[(section, old)])
                members[key] = (*members.get(key, ()), component)
    held = {name: tuple(sorted(components)) for name, components in members.items()}
    sums = {
        renamed[(key[0], families[key][group[0]])]: tuple(sorted(group)) for key in summing for group in groups[key]
    }
    return Plan(renamed, _tokens(renamed), held, spans, sums)


def _split(
    spec: Mapping[str, object],
    section: str,
    family: Mapping[str, str],
    groups: list[tuple[str, ...]],
    renamed: Mapping[str, str],
    spans: Mapping[str, frozenset[str]],
    adds: bool,
) -> list[tuple[str, ...]]:
    """*groups* split into the classes of members that read the same once rewritten; a class of one leaves.

    A member that *adds* its component's sum is read with its own marker as
    any marker, since the merged sum is over all of the group's components.
    """
    entries = dict(spec[section])
    out = []
    for group in groups:
        classes: dict[str, list[str]] = {}
        for component in group:
            body = _without_descriptions(_rewritten(entries[family[component]], renamed, spans))
            if adds:
                body = _retokened(body, {marker(component): 'OWN_MARKER'})
            classes.setdefault(yaml.safe_dump(body, sort_keys=True), []).append(component)
        out += [tuple(c) for c in classes.values() if len(c) > 1]
    return sorted(out, key=lambda g: (-len(g), COMPONENTS.index(g[0])))


def _added_wherever_read(spec: Mapping[str, object], members: list[str]) -> bool:
    """Whether every text that reads one of *members* adds all of them, each once, as terms of its top-level sum.

    Only then is one sum over all their components the same as their sum:
    a text that reads one member alone would read the others' rows too.
    """
    named = set(members)
    texts = [t for section in (*SECTIONS, 'objective') for t in _texts(spec.get(section) or {})]
    for text in texts:
        read = [m.group('name') for m in _TOKEN.finditer(text) if m.group('name') in named]
        if not read:
            continue
        added = [term for sign, term in _terms(text) if sign == '+' and term in named]
        if sorted(read) != sorted(members) or sorted(added) != sorted(members):
            return False
    return True


def _terms(text: str) -> list[tuple[str, str]]:
    """The top-level terms of a sum, each with its sign: ``a - b * c`` is ``[('+', 'a'), ('-', 'b * c')]``."""
    terms, depth, quote, start, sign = [], 0, '', 0, '+'
    previous = ''
    for i, c in enumerate(text):
        if quote:
            quote = '' if c == quote else quote
        elif c in '\'"':
            quote = c
        elif c in '([':
            depth += 1
        elif c in ')]':
            depth -= 1
        elif c in '+-' and depth == 0 and previous and previous not in '(*/,=<>+-' and not _exponent(text, i):
            terms.append((sign, text[start:i].strip()))
            sign, start = c, i + 1
        if not c.isspace():
            previous = c
    terms.append((sign, text[start:].strip()))
    _, first = terms[0]
    if first.startswith('-'):
        terms[0] = ('-', first[1:].strip())
    return terms


def _exponent(text: str, i: int) -> bool:
    """Whether the sign at *i* is the exponent's of a number such as ``1e-5``."""
    return i >= 2 and text[i - 1] in 'eE' and text[i - 2].isdigit()


def _collapsed(entry: object, sums: set[str]) -> object:
    """*entry* with each merged sum that its text adds more than once added once: it stands for all of its members."""
    if isinstance(entry, str):
        read = [m.group('name') for m in _TOKEN.finditer(entry) if m.group('name') in sums]
        if len(read) == len(set(read)):
            return entry
        kept, seen = [], set()
        for sign, term in _terms(entry):
            if term in sums and term in seen:
                continue
            seen.add(term)
            kept.append((sign, term))
        head = ('-' if kept[0][0] == '-' else '') + kept[0][1]
        return head + ''.join(f' {sign} {term}' for sign, term in kept[1:])
    if isinstance(entry, list):
        return [_collapsed(v, sums) for v in entry]
    if isinstance(entry, dict):
        return {k: v if k == 'description' else _collapsed(v, sums) for k, v in entry.items()}
    return entry


def _retokened(entry: object, swaps: Mapping[str, str]) -> object:
    """*entry* with each name in *swaps* replaced, whole names only, descriptions left as written."""
    if isinstance(entry, str):
        return _TOKEN.sub(lambda m: swaps.get(m.group('name'), m.group(0)) if m.group('name') else m.group(0), entry)
    if isinstance(entry, list):
        return [_retokened(v, swaps) for v in entry]
    if isinstance(entry, dict):
        return {k: v if k == 'description' else _retokened(v, swaps) for k, v in entry.items()}
    return entry


def _supports(spec: Mapping[str, object], plan: Plan) -> dict[str, frozenset[str]]:
    """The components each old entry can have a row for, by its old name: what a sum's mask may leave out.

    An entry the unified spec keeps to its components has rows for them
    alone. A named expression or a macro can have a row wherever anything
    it reads has one, which over-counts and so only keeps a mask.
    """
    support: dict[str, frozenset[str]] = {}
    for section in ('parameters', 'variables', 'conditions', 'relations'):
        for old in spec.get(section) or {}:
            members = plan.members.get((section, plan.renamed[(section, old)]))
            support[old] = frozenset(members or ())
    reading = {
        old: _names(entry) for section in ('expressions', 'macros') for old, entry in (spec.get(section) or {}).items()
    }

    def of(name: str, seen: frozenset[str]) -> frozenset[str]:
        if name in support:
            return support[name]
        if name not in reading or name in seen:
            return frozenset()
        return frozenset().union(*(of(n, seen | {name}) for n in reading[name]))

    for name in reading:
        support[name] = of(name, frozenset())
    return support


def _plain_names(spec: Mapping[str, object]) -> set[str]:
    """Every name the spec declares that is not named after a component, dimensions included."""
    names = set(dict(spec['dimensions'])) - set(COMPONENTS) | {NAME}
    for section in SECTIONS:
        names |= {n for n in spec.get(section) or {} if component_of(n) is None}
    return names


def _renamed(
    spec: Mapping[str, object],
    families: Mapping[tuple[str, str], Mapping[str, str]],
    groups: Mapping[tuple[str, str], list[tuple[str, ...]]],
    taken: set[str],
) -> dict[tuple[str, str], str]:
    """Each entry's new name: the attribute for a family's largest group, made unique, else its old name.

    A further group of the family is named after the attribute and its
    components, `p_lower_Store_StorageUnit`.
    """
    renamed = {(section, n): n for section in SECTIONS for n in spec.get(section) or {}}
    used: dict[str, set[str]] = {}
    for section in SECTIONS:
        names = used.setdefault(_NAMESPACE.get(section, 'named'), set())
        names |= {n for n in spec.get(section) or {} if component_of(n) is not None}
    used['named'] |= taken
    for key in sorted(groups):
        names = used.setdefault(_NAMESPACE.get(key[0], 'named'), set())
        for i, group in enumerate(groups[key]):
            attribute = key[1] if i == 0 else f'{key[1]}_{"_".join(group)}'
            name = attribute if attribute not in names else f'{attribute}_of'
            while name in names:
                name += '_'
            names.add(name)
            for component in group:
                renamed[(key[0], families[key][component])] = name
    return renamed


def _tokens(renamed: Mapping[tuple[str, str], str]) -> dict[str, str]:
    """The new name of each entry that expression text can read, by its old name."""
    return {old: new for (section, old), new in renamed.items() if _NAMESPACE.get(section, 'named') == 'named'}


def _component_dims(spec: Mapping[str, object]) -> dict[tuple[str, str], set[str]]:
    """The dimensions each entry is indexed over, by ``(section, name)``, as mathspec's program says.

    A condition and a named expression carry their dimensions in the
    program. An assumption does not, so its `holds:` and `where:` are read
    as conditions of their own, and its dimensions are theirs together. A
    macro has none: it is text, indexed where it is used.
    """
    probe = copy.deepcopy(dict(spec))
    conditions = dict(probe.get('conditions') or {})
    asked: dict[str, list[str]] = {}
    for name, entry in dict(spec.get('assumptions') or {}).items():
        body = {'holds': entry} if isinstance(entry, str) else entry
        for part in ('holds', 'where'):
            if part in body:
                key = f'probe_{len(conditions)}'
                conditions[key] = {'condition': body[part]}
                asked.setdefault(name, []).append(key)
    probe['conditions'] = conditions
    program = to_spec(probe).program
    dims: dict[tuple[str, str], set[str]] = {}
    for section in ('parameters', 'variables', 'constraints', 'expressions', 'conditions'):
        for name, entry in getattr(program, section).items():
            if not name.startswith('probe_'):
                dims[(section, name)] = set(entry.dims)
    for name, entry in program.relations.items():
        dims[('relations', name)] = set(entry.dims)
    for name, entry in dict(spec.get('piecewise') or {}).items():
        dims[('piecewise', name)] = set(entry.get('dims', []))
    for name, keys in asked.items():
        dims[('assumptions', name)] = set().union(*(program.conditions[k].dims for k in keys))
    return dims


def _relation_dims(entry: Mapping[str, object]) -> set[str]:
    """The dimensions of a relation's columns."""
    dims = set()
    for side in ('key', 'values'):
        held = entry.get(side)
        if isinstance(held, str):
            dims.add(held)
        elif isinstance(held, list):
            dims |= set(held)
        elif isinstance(held, dict):
            dims |= set(held.values())
    return dims


def _sums_over(entry: object, component: str) -> bool:
    """Whether *entry* sums or counts over *component*, which a merged entry could not keep to one component."""
    return any(component in dims for text in _texts(entry) for _, dims in _aggregations(text))


def _texts(entry: object) -> Iterable[str]:
    """Every string of *entry* that is not a description."""
    if isinstance(entry, str):
        yield entry
    elif isinstance(entry, dict):
        for key, value in entry.items():
            if key != 'description':
                yield from _texts(value)
    elif isinstance(entry, list):
        for value in entry:
            yield from _texts(value)


def _names(entry: object) -> set[str]:
    """Every name read anywhere in *entry*."""
    return {m.group('name') for text in _texts(entry) for m in _TOKEN.finditer(text) if m.group('name')}


def _without_descriptions(entry: object) -> object:
    if isinstance(entry, dict):
        return {k: _without_descriptions(v) for k, v in entry.items() if k != 'description'}
    if isinstance(entry, list):
        return [_without_descriptions(v) for v in entry]
    return entry


def _rewritten(
    entry: object,
    renamed: Mapping[str, str],
    spans: Mapping[str, frozenset[str]],
    support: Mapping[str, frozenset[str]] | None = None,
) -> object:
    """*entry* with each component dimension as `name`, each entry under its new name, and each aggregation masked.

    *spans* says which components each old entry is indexed over, which an
    aggregation with no `over=` sums over. Keys of a relation's column
    mappings are rewritten too, as a column named after its dimension is
    renamed with it.
    """
    if isinstance(entry, str):
        return _rewritten_text(entry, renamed, spans, support)
    if isinstance(entry, list):
        return [_rewritten(v, renamed, spans, support) for v in entry]
    if isinstance(entry, dict):
        out = {}
        for key, value in entry.items():
            if key == 'description':
                out[key] = value
            elif key in ('key', 'values') and isinstance(value, dict):
                out[key] = {_name_token(k, renamed): _rewritten(v, renamed, spans, support) for k, v in value.items()}
            else:
                out[key] = _rewritten(value, renamed, spans, support)
        return out
    return entry


def _name_token(token: str, renamed: Mapping[str, str]) -> str:
    """One name as the unified spec writes it."""
    if token in COMPONENTS:
        return NAME
    return renamed.get(token, token)


def _rewritten_text(
    text: str,
    renamed: Mapping[str, str],
    spans: Mapping[str, frozenset[str]],
    support: Mapping[str, frozenset[str]] | None,
) -> str:
    """Expression or condition text, its aggregations over a component masked and its names rewritten."""
    masked = _masked(text, spans, support)
    return _TOKEN.sub(lambda m: _name_token(m.group('name'), renamed) if m.group('name') else m.group(0), masked)


def _aggregations(text: str) -> list[tuple[str, list[str]]]:
    """``(function, over dims)`` of each `sum` and `count` call in *text*, nested ones included."""
    found = []
    for _, function, args in _calls(text):
        if function in ('sum', 'count'):
            over = next((a.split('=', 1)[1].strip() for a in args if re.match(r'\s*over\s*=', a)), '')
            found.append((function, [d.strip() for d in over.strip('[]').split(',') if d.strip()]))
    return found


def _calls(text: str) -> list[tuple[int, str, list[str]]]:
    """``(position, function, arguments)`` of every call in *text*, each argument as written."""
    calls = []
    for match in re.finditer(r'([A-Za-z_]\w*)\s*\(', text):
        end = _closing(text, match.end() - 1)
        calls.append((match.start(), match.group(1), _arguments(text[match.end() : end])))
    return calls


def _closing(text: str, opening: int) -> int:
    """The position of the bracket that closes the one at *opening*, quotes skipped."""
    depth, i, quote = 0, opening, ''
    while i < len(text):
        c = text[i]
        if quote:
            quote = '' if c == quote else quote
        elif c in '\'"':
            quote = c
        elif c in '([':
            depth += 1
        elif c in ')]':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f'unbalanced brackets in {text!r}')


def _arguments(inner: str) -> list[str]:
    """The top-level arguments of a call, split at commas outside brackets and quotes."""
    args, depth, quote, start = [], 0, '', 0
    for i, c in enumerate(inner):
        if quote:
            quote = '' if c == quote else quote
        elif c in '\'"':
            quote = c
        elif c in '([':
            depth += 1
        elif c in ')]':
            depth -= 1
        elif c == ',' and depth == 0:
            args.append(inner[start:i])
            start = i + 1
    args.append(inner[start:])
    return args


def _masked(text: str, spans: Mapping[str, frozenset[str]], support: Mapping[str, frozenset[str]] | None = None) -> str:
    """*text* with the operand of each `sum` or `count` over a component kept to that component, innermost first.

    An aggregation names its component in `over=`, or, with no `over=`,
    adds every dimension of its operand: then the component is the one the
    entries it reads are indexed over. An operand over two components has
    no one marker, and is refused rather than guessed. With *support*, a
    mask is left out where nothing the operand reads has a row beyond its
    component.
    """
    for start, function, args in sorted(_calls(text), key=lambda c: -c[0]):
        if function not in ('sum', 'count'):
            continue
        over = next((a.split('=', 1)[1].strip() for a in args if re.match(r'\s*over\s*=', a)), None)
        opening = text.index('(', start)
        end = _closing(text, opening)
        operand, *rest = _arguments(text[opening + 1 : end])
        if over is not None:
            components = {d.strip() for d in over.strip('[]').split(',') if d.strip() in COMPONENTS}
        else:
            read = {m.group('name') for m in _TOKEN.finditer(operand) if m.group('name')}
            components = set().union(*(spans.get(n, frozenset()) for n in read))
        if not components:
            continue
        if len(components) > 1:
            raise ValueError(f'{text!r} sums over {sorted(components)} at once, which no one marker keeps apart')
        (component,) = components
        read = {m.group('name') for m in _TOKEN.finditer(operand) if m.group('name')}
        reach = frozenset().union(*(support.get(n, frozenset()) for n in read)) if support is not None else None
        if reach and reach <= {component}:
            continue
        joined = 'AND' if function == 'count' else '*'
        kept = f'({operand.strip()}) {joined} {marker(component)}'
        text = f'{text[: opening + 1]}{kept}{"," if rest else ""}{",".join(rest)}{text[end:]}'
    return text


def _scoped(section: str, name: str, body: object, members: tuple[str, ...]) -> object:
    """*body* kept to the names of *members*: in its `where:` or its condition.

    A parameter keeps to its components through its `where:`, so its
    `missing:` still applies to them alone. A relation has no `where:`: one
    that refused a missing row reads one as absent, since the names of other
    components have no row, and [`_kept_refusals`][] refuses one for its own
    components. A named expression and a macro are
    not kept: every entry that reads one is, and a sum over `name` masks its
    operand.
    """
    membership = _membership(members)
    if section == 'assumptions' and isinstance(body, str):
        body = {'holds': body}
    if not isinstance(body, dict):
        return body
    if section == 'relations':
        return body | {'missing': 'absent'} if body.get('missing', 'refused') == 'refused' else body
    if section == 'conditions':
        return body | {'condition': f'{membership} AND {_bracketed(body["condition"])}'}
    if section in ('expressions', 'macros'):
        return body
    where = body.get('where')
    return body | {'where': f'{membership} AND {_bracketed(where)}' if where else membership}


def _bracketed(text: str) -> str:
    """*text* in brackets, unless it is one name."""
    return text if re.fullmatch(r'[A-Za-z_]\w*', text.strip()) else f'({text})'


def _kept_refusals(spec: Mapping[str, object], plan: Plan) -> dict[str, object]:
    """An assumption per relation that refused a missing row, so that it still refuses one for its own components."""
    kept: dict[str, object] = {}
    for old, entry in dict(spec['relations']).items():
        new = plan.renamed[('relations', old)]
        if ('relations', new) not in plan.members or entry.get('missing', 'refused') != 'refused':
            continue
        members = plan.members[('relations', new)]
        kept[f'{new}_has_a_row'] = {
            'holds': new,
            'where': _membership(members),
            'description': f'every {", ".join(members)} has a row in `{new}`',
        }
    return kept


def _membership(members: tuple[str, ...]) -> str:
    """The condition true at the names of *members*: their marker, a number that has a row there alone."""
    return marker(*members)


def unified_sources(
    spec: Mapping[str, object], tables: Mapping[str, pl.DataFrame], plan: Plan
) -> dict[str, pl.DataFrame]:
    """*tables*, the tidy data of PyPSA's *spec*, as the unified spec reads them.

    Every label of a component is prefixed with it, a table of a merged
    family is the stack of its members' tables, and `name` and the markers
    are new.
    """
    dims = _column_dims(spec)
    out: dict[str, list[pl.DataFrame]] = {}
    for old, table in tables.items():
        if old in COMPONENTS:
            continue
        frame = table.drop('specsolve_position', strict=False)
        for column, dim in dims.get(old, {}).items():
            if dim in COMPONENTS and column in frame.columns:
                labelled = pl.lit(f'{dim} ') + pl.col(column).cast(pl.String)
                frame = frame.with_columns(labelled.alias(column)).rename({column: NAME if column == dim else column})
        out.setdefault(plan.tokens.get(old, old), []).append(frame)
    stacked = {name: pl.concat(frames, how='diagonal_relaxed') for name, frames in out.items()}
    labels = [
        tables[c].select(pl.lit(f'{c} ') + pl.col(c).cast(pl.String)).to_series().alias(NAME)
        for c in COMPONENTS
        if c in tables
    ]
    stacked[NAME] = pl.concat(labels).to_frame()
    named = dict(zip([c for c in COMPONENTS if c in tables], labels, strict=True))
    for members in _marker_sets(plan):
        held = [named[c] for c in members if c in named]
        series = pl.concat(held) if held else pl.Series(NAME, [], pl.String)
        stacked[marker(*members)] = series.to_frame().with_columns(value=pl.lit(1.0))
    return stacked


def _column_dims(spec: Mapping[str, object]) -> dict[str, dict[str, str]]:
    """Each table's columns that hold labels of a dimension, by the table's old name."""
    dims: dict[str, dict[str, str]] = {}
    for name, entry in dict(spec['parameters']).items():
        dims[name] = {d: d for d in entry.get('dims', [])}
    for name, entry in dict(spec['relations']).items():
        columns: dict[str, str] = {}
        for side in ('key', 'values'):
            held = entry.get(side)
            if isinstance(held, str):
                columns[held] = held
            elif isinstance(held, list):
                columns |= {h: h for h in held}
            elif isinstance(held, dict):
                columns |= dict(held)
        dims[name] = columns
    return dims


def unified_columns(plan: Plan) -> Callable[[str, pl.DataFrame], tuple[str, pl.DataFrame]]:
    """The column map from PyPSA's spec to the unified one, as `assert_build_equal` takes it."""

    def mapped(variable: str, coordinates: pl.DataFrame) -> tuple[str, pl.DataFrame]:
        for component in COMPONENTS:
            if component in coordinates.columns:
                labelled = pl.lit(f'{component} ') + pl.col(component).cast(pl.String)
                coordinates = coordinates.with_columns(labelled.alias(component)).rename({component: NAME})
        return plan.renamed.get(('variables', variable), variable), coordinates

    return mapped


def captured() -> tuple[dict[str, object], dict[str, object]]:
    """PyPSA's spec as `../carbon_management/` holds it, and its sources."""
    spec = yaml.safe_load((CAPTURE / 'spec.yaml').read_text())
    sources: dict[str, object] = {p.stem: str(p) for p in sorted((CAPTURE / 'sources').glob('*.parquet'))}
    sources |= yaml.safe_load((CAPTURE / 'scalars.json').read_text())
    return spec, sources


def written() -> tuple[str, dict[str, pl.DataFrame], Plan]:
    """What `main` writes: the unified spec as YAML, its tables by name, and the plan that maps the two."""
    spec, sources = captured()
    unified, plan = unified_spec(spec)
    tables = unified_sources(spec, sps.tidy(to_spec(spec).expand('piecewise'), sources), plan)
    return to_spec(unified).to_yaml(), tables, plan


def main() -> None:
    """Write `spec.yaml` and `sources/` beside this file from `../carbon_management/`."""
    text, tables, _ = written()
    (HERE / 'spec.yaml').write_text(text)
    folder = HERE / 'sources'
    folder.mkdir(exist_ok=True)
    for stale in folder.glob('*.parquet'):
        stale.unlink()
    for name, table in sorted(tables.items()):
        table.write_parquet(folder / f'{name}.parquet', compression='zstd')


if __name__ == '__main__':
    main()
