"""Every expression up to a bounded depth over two dimensions, and the rewrites that must not move it.

Each node carries the dimensions and degree it produces, and a constructor returns None for what the language would
refuse, so a load error is a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import pytest

from tests.conftest import LAW_DIMS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@dataclass(frozen=True)
class Node:
    """One expression: its text, its dimensions, its degree, and whether no partly absent variable is inside."""

    text: str
    dims: frozenset[str]
    degree: int
    total: bool

    def __str__(self) -> str:
        return self.text


#: The leaves: a total variable, a partly absent one, a parameter, and a literal.
LEAVES = (
    Node('x', frozenset({'f', 't'}), 1, total=True),
    Node('y', frozenset({'f', 't'}), 1, total=False),
    Node('w', frozenset({'f'}), 0, total=True),
    Node('2', frozenset(), 0, total=True),
)


def negate(a: Node) -> Node:
    return Node(f'-({a})', a.dims, a.degree, a.total)


def add(a: Node, b: Node) -> Node:
    return Node(f'({a}) + ({b})', a.dims | b.dims, max(a.degree, b.degree), a.total and b.total)


def multiply(a: Node, b: Node) -> Node | None:
    if a.degree + b.degree > 2:
        return None
    return Node(f'({a}) * ({b})', a.dims | b.dims, a.degree + b.degree, a.total and b.total)


def summed(a: Node, over: str) -> Node | None:
    if over not in a.dims:
        return None
    return Node(f'sum({a}, over={over})', a.dims - {over}, a.degree, a.total)


def shifted(a: Node, over: str) -> Node | None:
    """With no ``edge=`` the vacated edge is absent, so a shift is never total."""
    if over not in a.dims:
        return None
    return Node(f'shift({a}, along={over}, offset=1)', a.dims, a.degree, total=False)


#: Every way to grow an expression by one node, ordered so a failing id can be found again.
UNARY: tuple[Callable[[Node], Node | None], ...] = (
    negate,
    partial(summed, over='f'),
    partial(summed, over='t'),
    partial(shifted, over='t'),
)
BINARY: tuple[Callable[[Node, Node], Node | None], ...] = (add, multiply)


def _grown(previous: tuple[Node, ...]) -> tuple[Node, ...]:
    grown = list(previous)
    grown += [made for grow in UNARY for a in previous if (made := grow(a)) is not None]
    grown += [made for grow in BINARY for a in previous for b in previous if (made := grow(a, b)) is not None]
    return tuple(dict.fromkeys(grown))


def space(depth: int) -> tuple[Node, ...]:
    """Every well-formed expression of at most *depth* nodes deep, deduplicated, at any degree."""
    grown: tuple[Node, ...] = LEAVES
    for _ in range(depth - 1):
        grown = _grown(grown)
    return grown


def stride(cases: tuple, spec: str) -> tuple:
    """The shard ``i/n`` of *cases*, every n-th offset by i, so consecutive cases of one cost spread over the legs.

    Raises:
        pytest.UsageError: If *spec* is not ``i/n`` with ``0 <= i < n``; a shard nobody runs is coverage lost.
    """
    i, _, n = spec.partition('/')
    if not (i.isdigit() and n.isdigit() and 0 <= int(i) < int(n)):
        raise pytest.UsageError(f'--sweep-shard takes `i/n` with 0 <= i < n, not {spec!r}')
    return cases[int(i) :: int(n)]


@dataclass(frozen=True)
class Rewrite:
    """A rule and the pair it produced, so a failure names both spellings."""

    rule: str
    before: Node
    after: Node


def _negate_through_sum(pool: tuple[Node, ...], over: str) -> Iterator[Rewrite]:
    for a in pool:
        inner = summed(a, over)
        if a.degree == 1 and inner is not None:
            yield Rewrite('negate-through-sum', summed(negate(a), over), negate(inner))


def _reduction_is_linear(pool: tuple[Node, ...], over: str) -> Iterator[Rewrite]:
    """``sum(a + b)`` is ``sum(a) + sum(b)`` only while both are total, and only for a linear summand (#942)."""
    for a in pool:
        for b in pool:
            summand = add(a, b)
            parts = summed(summand, over), summed(a, over), summed(b, over)
            if summand.degree == 1 and all(part is not None for part in parts):
                whole, left, right = parts
                yield Rewrite('reduction-is-linear', whole, add(left, right))


def rewrites() -> tuple[Rewrite, ...]:
    """Every rule-carrying pair over the total depth-two operands, ordered by rule and then by operand."""
    pool = tuple(node for node in _grown(LEAVES) if node.total)
    built = [
        pair
        for rule in (_negate_through_sum, _reduction_is_linear)
        for over in sorted(LAW_DIMS)
        for pair in rule(pool, over)
    ]
    built += [Rewrite('double-negation', negate(negate(a)), a) for a in pool if a.degree == 1]
    return tuple(built)
