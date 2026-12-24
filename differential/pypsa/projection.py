"""A rung's model: the one file, cut to what the rung builds.

The file states every row PyPSA can emit; a rung's network builds some of
them. Its projection keeps the constraints with rows built and the variables
with columns built, drops from every kept expression the additive terms over
variables the rung never builds, or parameters, mappings and dimensions with
members it never feeds — they contribute nothing — and keeps the parameters,
mappings and dimensions those entries still name. The parity runner writes one per rung,
solves it and holds it to PyPSA's objective.
"""

from __future__ import annotations

import re
from typing import Any

import yaml
from mathspec._grammar import parse
from mathspec._syntax import (
    BinaryOperatorNode,
    ColumnsNode,
    ComparisonNode,
    FunctionCallNode,
    NameNode,
    NumberNode,
    ParsedNode,
    UnaryOperatorNode,
)

NAME = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')
COLUMNS = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\[([^\]]*)\]')


def names(text: str) -> set[str]:
    """Every name *text* reads, and each mapping it reads as ``subject.mapping``, the key its source is named by."""
    text = text or ''
    read = {f'{table}.{column.strip()}' for table, columns in COLUMNS.findall(text) for column in columns.split(',')}
    return set(NAME.findall(text)) | read


def _mappings(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each mapping of the raw file by its source's name, ``subject.mapping``, in the file's order."""
    return {
        f'{subject}.{mapping}': block
        for subject, mappings in raw.get('mappings', {}).items()
        for mapping, block in mappings.items()
    }


def _is_dead(node: ParsedNode, dead: set[str]) -> bool:
    """A name that is *dead*, or a read of a table that is or of one of its columns whose mapping is."""
    if isinstance(node, NameNode):
        return node.name in dead
    if isinstance(node, ColumnsNode):
        return node.table in dead or any(f'{node.table}.{column}' in dead for column in node.columns)
    return False


def _pruned(node: ParsedNode, dead: set[str]) -> ParsedNode | None:
    """*node* with every term over a *dead* name cut; ``None`` where nothing is left, which is zero.

    A product, a quotient or a power with a dead factor is zero, and so is an
    operator call whose operand is zero or whose keyword reads a dead mapping,
    dimension with members or parameter. A sum keeps its live terms, inside
    brackets as well as at the top. A factor a cut leaves at one folds away, so ``x * (1 - a * b)`` with
    ``a`` dead reads ``x``.
    """
    if isinstance(node, NameNode | ColumnsNode):
        return None if _is_dead(node, dead) else node
    if isinstance(node, UnaryOperatorNode):
        inner = _pruned(node.operand, dead)
        return None if inner is None else UnaryOperatorNode(node.op, inner)
    if isinstance(node, BinaryOperatorNode):
        left, right = _pruned(node.left, dead), _pruned(node.right, dead)
        if node.op == '**' and right is None:
            return NumberNode(1.0) if left is not None else None
        if node.op == '*' and left is not None and right is not None:
            if _is_one(right):
                return left
            if _is_one(left):
                return right
        if node.op not in ('+', '-'):
            return None if left is None or right is None else BinaryOperatorNode(node.op, left, right)
        if left is None and right is None:
            return None
        if left is None:
            return right if node.op == '+' else UnaryOperatorNode('-', right)
        return left if right is None else BinaryOperatorNode(node.op, left, right)
    if isinstance(node, FunctionCallNode):
        if any(_is_dead(v, dead) for v in node.kwargs.values()):
            return None
        args = [_pruned(arg, dead) for arg in node.args]
        if any(arg is None for arg in args):
            return None
        return FunctionCallNode(node.name, tuple(args), dict(node.kwargs))
    return node


def _is_one(node: ParsedNode) -> bool:
    return isinstance(node, NumberNode) and node.value == 1


def _cut(expression: str, dead: set[str]) -> str | None:
    """*expression* without the terms that name a dead name; ``None`` when both sides lose every term.

    The text comes back as written where nothing is cut.
    """
    if not names(expression) & dead:
        return expression
    parsed = parse(expression)
    if isinstance(parsed, ComparisonNode):
        left, right = _pruned(parsed.left, dead), _pruned(parsed.right, dead)
        if left is None and right is None:
            return None
        zero = NumberNode(0.0)
        return str(ComparisonNode(parsed.op, zero if left is None else left, zero if right is None else right))
    kept = _pruned(parsed, dead)
    return None if kept is None else str(kept)


def _mentions(block: dict[str, Any]) -> set[str]:
    """Every declared name a block reads — through a ``cases:`` block's regions as well as its own keys."""
    found = names(str(block.get('expression', ''))) | names(str(block.get('where', '')))
    found |= names(str(block.get('condition', '')))
    found |= names(' '.join(str(v) for v in (block.get('bounds') or {}).values()))
    if 'cases' in block:
        found |= names(str(block.get('otherwise', '')))
        for case in block['cases'].values():
            found |= names(str(case.get('when', ''))) | names(str(case.get('expression', '')))
    return found


def _surviving(expressions: dict[str, Any], dead: set[str]) -> dict[str, dict[str, Any]]:
    """Every named expression with a term left once the *dead* names are cut, each as a mapping.

    An expression that loses every term is dead in turn, so the expressions
    that add it lose that term too: the cut runs until nothing more dies. A
    cased quantity is kept whole.
    """
    blocks = {name: block if isinstance(block, dict) else {'expression': block} for name, block in expressions.items()}
    gone: set[str] = set()
    while True:
        survived = {}
        for name, block in blocks.items():
            if 'cases' in block:
                survived[name] = block
                continue
            cut = _cut(block['expression'], dead | gone)
            if cut is not None:
                survived[name] = {**block, 'expression': cut}
        newly = set(blocks) - set(survived) - gone
        if not newly:
            return survived
        gone |= newly


def project(raw: dict[str, Any], parity: dict[str, Any]) -> dict[str, Any]:
    """The projection of *raw* (the file as a dict) onto what *parity* says the rung built.

    A cased quantity is kept whole, because only its regions' conditions may say
    whether a region applies. Expressions and named conditions keep the file's
    order, so the output is stable across processes. A variable a kept
    quantity or condition names is declared as written, even where the rung builds
    no column for it.
    """
    variables = {n: v for n, v in raw['variables'].items() if parity['built_columns'].get(n)}
    fed = set(parity['attached_nonempty'])
    with_members = {n for n, d in raw['dimensions'].items() if (d or {}).get('over')}
    dead = (
        (set(raw['variables']) - set(variables))
        | (set(raw['parameters']) - fed)
        | (set(_mappings(raw)) - fed)
        | (with_members - fed)
    )
    survived = _surviving(raw.get('expressions', {}), dead)
    dead |= set(raw.get('expressions', {})) - set(survived)
    constraints = {}
    for name, block in raw['constraints'].items():
        if not parity['built_rows'].get(name):
            continue
        cut = _cut(block['expression'], dead)
        if cut is not None:
            constraints[name] = {**block, 'expression': cut}
    objective = {**raw['objective'], 'expression': _cut(raw['objective']['expression'], dead)}

    mentioned: set[str] = set()
    for block in (*constraints.values(), *variables.values(), objective):
        mentioned |= _mentions(block)
    conditions = raw.get('conditions', {})
    kept: dict[str, dict[str, Any]] = {'expressions': {}, 'conditions': {}, 'variables': variables}
    sources = {'expressions': survived, 'conditions': conditions, 'variables': raw['variables']}
    while reached := [
        (kind, n) for kind, held in sources.items() for n in held if n in mentioned and n not in kept[kind]
    ]:
        for kind, name in reached:
            kept[kind][name] = sources[kind][name]
            mentioned |= _mentions(sources[kind][name])
    expressions = {n: block for n, block in survived.items() if n in kept['expressions']}
    named_conditions = {n: block for n, block in conditions.items() if n in kept['conditions']}
    parameters = {n: p for n, p in raw['parameters'].items() if n in mentioned}
    mappings: dict[str, dict[str, Any]] = {}
    for source, block in _mappings(raw).items():
        if source in mentioned:
            subject, mapping = source.split('.')
            mappings.setdefault(subject, {})[mapping] = block
    dims = mentioned & set(raw['dimensions'])
    for block in (*variables.values(), *constraints.values(), *parameters.values()):
        dims |= set(block.get('dims', []))
    for subject, held in mappings.items():
        dims |= {subject, *(block['dim'] for block in held.values())}
    dims = _with_what_they_read(raw['dimensions'], dims)
    dimensions = {n: d for n, d in raw['dimensions'].items() if n in dims}
    out = {k: v for k, v in raw.items() if k in ('version', 'description')}
    out['dimensions'] = dimensions
    if mappings:
        out['mappings'] = mappings
    out['parameters'] = parameters
    out['variables'] = variables
    out['constraints'] = constraints
    if expressions:
        out['expressions'] = expressions
    if named_conditions:
        out['conditions'] = named_conditions
    out['objective'] = objective
    return out


def _with_what_they_read(declared: dict[str, Any], dims: set[str]) -> set[str]:
    """*dims* and every dimension one of them is over or aliases, and so on down."""
    pending, reached = list(dims), set()
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            block = declared[name] or {}
            pending += [*block.get('over', ()), *filter(None, [block.get('alias')])]
    return reached


class _Compact(yaml.SafeDumper):
    """Lists and scalar-only mappings inline — ``dims: [snapshot, generator]``, ``bounds: {lower: 0}`` — as the file writes them."""


def _inline_list(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)


def _inline_scalar_mapping(dumper: yaml.SafeDumper, data: dict) -> yaml.Node:
    flat = all(isinstance(v, (str, int, float, bool)) or v is None for v in data.values())
    return dumper.represent_mapping('tag:yaml.org,2002:map', data, flow_style=flat and len(data) <= 3)


_Compact.add_representer(list, _inline_list)
_Compact.add_representer(dict, _inline_scalar_mapping)


def dump(projected: dict[str, Any]) -> str:
    return yaml.dump(projected, Dumper=_Compact, sort_keys=False, allow_unicode=True, width=100)
