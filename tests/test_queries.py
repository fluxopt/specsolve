"""The query builder is lazy: a program node goes in and a query comes out, no row read.

This is the only place query shape is asserted. Every property here can
regress while every model still solves to the right answer:

- ``AGGREGATE`` absent from ``Sum``, through a relation or not; duplicates collapse once,
  in the terminal ``SUM(coeff) GROUP BY row, col`` at assembly.
- ``OVER`` absent from a translation, which joins the dimension table twice instead.
- the modulo appearing only when a translation wraps.
- a dimension comparison *filtering* a column the table already carries rather
  than joining to find it, and a constant bound costing no join at all.
- ``SEMI JOIN`` present for a condition that reads some of the table's dimensions and
  absent for one that reads them all.
- ``INNER`` rather than ``LEFT`` for a name the condition is certain of, and ``LEFT``
  again once that name sits under an ``Or``.

The tables are empty LazyFrames with the right schemas: a schema is all it takes
to build a query. The assertions are about shape, not exact text.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import program

from specsolve._attached import AttachedSources, Dimension
from specsolve._engine.conditions import narrowed
from specsolve._engine.indices import Indexed
from specsolve._engine.queries import QueryBuilder, _nonzero
from specsolve._engine.scope import Scope
from specsolve._engine.terms import ExpressionTerms, Term
from specsolve._names import COEFF, COL, CONSTANT
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Mapping

#: A generator's bus: the single-valued map, keyed by the generator.
GEN_BUS = program.Relation((('generator', 'generator'), ('bus', 'bus')), ('generator',))

PROGRAM = program.Program(
    parameters={
        'cost': program.Parameter(('generator',)),
        'load': program.Parameter(('snapshot',)),
        'available': program.Parameter(('generator',)),
    },
    variables={'p': program.Variable(('snapshot', 'generator'))},
    constraints={},
    objective=program.Objective('minimize', program.VariableReference('p', dims=('generator', 'snapshot'))),
    dimensions={
        'snapshot': program.Dimension(ordered=True),
        'generator': program.Dimension(),
        'bus': program.Dimension(),
    },
    relations={'gen_bus': GEN_BUS},
)

P = program.VariableReference('p', dims=('generator', 'snapshot'))
Q = program.VariableReference('q', dims=('generator', 'snapshot'))
COST = program.ParameterReference('cost', dims=('generator',))
LOAD = program.ParameterReference('load', dims=('snapshot',))

#: The join every grouping case here reads: out of `generator`, into `bus`.
GEN_BUS_JOIN = program.JoinColumns('gen_bus', GEN_BUS, joined=('generator',), grouped=('bus',))

#: Each dimension's labels as they arrived, held uncast, so every table over one stays the plain type its schema names.
DIMENSIONS = {
    'snapshot': Dimension('snapshot', pl.Series(range(24), dtype=pl.Int64), None),
    'generator': Dimension('generator', pl.Series(['g0', 'g1', 'g2']), None),
    'bus': Dimension('bus', pl.Series(['b0', 'b1']), None),
}
RELATIONS = {'gen_bus': pl.LazyFrame(schema={'generator': pl.String, 'bus': pl.String})}
PARAMETERS = {
    'cost': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
    'load': pl.LazyFrame(schema={'snapshot': pl.Int64, 'value': pl.Float64}),
    'available': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
}
VARIABLES = {'p': Indexed(pl.LazyFrame(schema={'snapshot': pl.Int64, 'generator': pl.String, COL: pl.Int64}), 0, 0)}


def attached() -> AttachedSources:
    """The data a query is written against — schemas only, no rows."""
    return AttachedSources(
        parameters=PARAMETERS,
        dimensions=DIMENSIONS,
        relations=RELATIONS,
        parameter_rows={},
        program=PROGRAM,
        given={},
    )


def declared(dtypes: Mapping[str, str] = MappingProxyType({})) -> program.Program:
    """PROGRAM with the declared dtypes a case needs."""
    return replace(
        PROGRAM,
        parameters={n: replace(p, dtype=dtypes.get(n, p.dtype)) for n, p in PROGRAM.parameters.items()},
    )


def builder(dtypes: Mapping[str, str] = MappingProxyType({})) -> QueryBuilder:
    return QueryBuilder(Scope(declared(dtypes), attached(), VARIABLES))


def columns(table: pl.LazyFrame) -> list[str]:
    return table.collect_schema().names()


def query(table: pl.LazyFrame) -> str:
    """The query plan as text — what an admissibility judgement is read off."""
    return table.explain(optimized=False)


def joins(table: pl.LazyFrame) -> int:
    """How many joins the plan performs, counted on the ``… JOIN:`` headers polars prints."""
    return query(table).count('JOIN:')


# ---------------------------------------------------------------------------
# expressions
# ---------------------------------------------------------------------------


def test_a_variable_turns_into_one_linear_term_over_its_dims():
    terms = builder().expression(P, 'test')
    assert len(terms.linear) == 1
    assert not terms.constant
    term = terms.linear[0]
    assert term.dims == ('snapshot', 'generator')
    assert term.kind == 'linear'
    assert columns(term.table) == ['snapshot', 'generator', COL, COEFF]


def test_a_parameter_is_a_constant_term_not_a_linear_one():
    terms = builder().expression(COST, 'test')
    assert not terms.linear
    assert terms.constant[0].dims == ('generator',)
    assert terms.constant[0].kind == 'constant'
    assert columns(terms.constant[0].table) == ['generator', CONSTANT]


def test_addition_concatenates_terms_rather_than_joining():
    """An LP row is a sum of terms, so ``+`` needs no query at all."""
    terms = builder().expression(program.Add(P, P, dims=P.dims), 'test')
    assert len(terms.linear) == 2


def test_multiplying_a_variable_by_a_parameter_joins_on_the_shared_dim():
    terms = builder().expression(program.Multiply(P, COST, dims=P.dims), 'test')
    term = terms.linear[0]
    assert term.dims == ('snapshot', 'generator')
    assert columns(term.table) == ['snapshot', 'generator', COL, COEFF]
    assert 'JOIN' in query(term.table)


def test_a_quadratic_product_in_an_affine_position_is_an_invariant_not_a_refusal():
    """A quadratic product in an affine position is the lane contradicting itself.

    The assert stands in front of a term whose second variable would be
    silently dropped.
    """
    with pytest.raises(AssertionError, match='quadratic product in an affine position'):
        builder().expression(program.Multiply(P, P, dims=P.dims), 'test')


# ---------------------------------------------------------------------------
# shape operators — each rewrites exactly one dimension column
# ---------------------------------------------------------------------------


def test_sum_drops_the_dim_it_sums_over_without_aggregating():
    """The aggregate lives in the terminal assembly, not in the term."""
    terms = builder().expression(program.Sum(P, (program.Axis('generator'),), dims=('snapshot',)), 'test')
    term = terms.linear[0]
    assert term.dims == ('snapshot',)
    assert columns(term.table) == ['snapshot', COL, COEFF]
    assert 'AGGREGATE' not in query(term.table)


def test_a_factor_with_a_sum_under_it_is_added_up_before_the_product():
    """`p * sum(load, over=snapshot)` holds one row per slot of `p`.

    A sum leaves one row per term for assembly to add up. Joined to `p` as
    it was, each of those rows repeated every term, so the product held one row
    per slot and snapshot, and a year of hourly snapshots ran out of memory.
    """
    snapshots, generators = range(24), ['a', 'b', 'c']
    data = replace(
        attached(),
        parameters=dict(PARAMETERS, load=pl.LazyFrame({'snapshot': list(snapshots), 'value': [1.0] * 24})),
    )
    slots = pl.LazyFrame(
        {
            'snapshot': [s for s in snapshots for _ in generators],
            'generator': generators * len(snapshots),
            COL: range(len(snapshots) * len(generators)),
        }
    )
    total = program.Sum(LOAD, (program.Axis('snapshot'),), dims=())
    terms = QueryBuilder(Scope(declared(), data, {'p': Indexed(slots, 0, 72)})).expression(
        program.Multiply(P, total, dims=P.dims), 'test'
    )
    rows = terms.linear[0].table.collect()
    assert rows.height == 72, 'one row per slot of p, not one per slot and snapshot'
    assert rows[COEFF].unique().to_list() == [24.0], 'every term carries the whole total'


def narrowed_builder() -> QueryBuilder:
    """A query builder over two variables with a condition, since a presence only narrows across terms."""
    over = ('snapshot', 'generator')
    where = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
    masked = program.Program(
        parameters=PROGRAM.parameters,
        variables={
            'p': program.Variable(over, where=where),
            'q': program.Variable(over, where=where),
        },
        constraints={},
        objective=PROGRAM.objective,
        dimensions=PROGRAM.dimensions,
    )
    tables = dict(VARIABLES, q=VARIABLES['p'])
    return QueryBuilder(Scope(masked, attached(), tables))


def test_a_reduction_carries_absence_between_terms_and_not_into_the_one_it_came_from():
    """`sum(p + q)` sums where each exists, and neither is checked against itself.

    Narrowing a term by its own coordinates returns the rows it was
    given, so a lone term with a condition costs no join.
    """
    both = narrowed_builder().expression(
        program.Sum(program.Add(P, Q, dims=P.dims), (program.Axis('generator'),), dims=('snapshot',)), 'test'
    )
    assert [joins(t.table) for t in both.linear] == [1, 1]
    assert all('SEMI JOIN' in query(t.table) for t in both.linear)

    alone = narrowed_builder().expression(program.Sum(P, (program.Axis('generator'),), dims=('snapshot',)), 'test')
    assert joins(alone.linear[0].table) == 0


def test_a_reduction_narrows_by_existence_and_does_not_deduplicate():
    """A semi-join asks whether a key occurs, so a distinct on its right changes no row."""
    terms = narrowed_builder().expression(
        program.Sum(program.Add(P, Q, dims=P.dims), (program.Axis('generator'),), dims=('snapshot',)), 'test'
    )
    assert 'UNIQUE' not in query(terms.linear[0].table)


def _with_pu(rows: pl.DataFrame) -> QueryBuilder:
    """A query builder whose `pu` is over ``(snapshot, generator)`` under ``missing: absent``, holding *rows*."""
    masked = replace(
        PROGRAM,
        parameters={**PROGRAM.parameters, 'pu': program.Parameter(('snapshot', 'generator'), missing='absent')},
    )
    data = replace(
        attached(),
        parameters={**PARAMETERS, 'pu': rows.lazy()},
        parameter_rows={'pu': rows.height},
        program=masked,
    )
    return QueryBuilder(Scope(masked, data, VARIABLES))


_EVERY_SNAPSHOT = pl.DataFrame(
    {'snapshot': [s for s in range(24) for _ in ('g0', 'g1')], 'generator': ['g0', 'g1'] * 24, 'value': 1.0}
)


@pytest.mark.parametrize(
    ('presence', 'keys'),
    [
        pytest.param(lambda: narrowed_builder()._variable_term('p'), ('generator',), id='a variable by its condition'),
        pytest.param(
            lambda: _with_pu(_EVERY_SNAPSHOT)._parameter_term('pu'),
            ('generator',),
            id='a parameter whole along one dimension',
        ),
        pytest.param(
            lambda: _with_pu(_EVERY_SNAPSHOT.slice(1))._parameter_term('pu'),
            ('snapshot', 'generator'),
            id='a parameter with a hole along both',
        ),
    ],
)
def test_a_presence_is_keyed_only_by_the_dimensions_it_is_sparse_along(presence, keys: tuple[str, ...]) -> None:
    """A `cases:` region over fewer dimensions widens a presence to their product, so a key the term is whole along costs that product."""
    [held] = presence().presences
    assert held.joined_on == keys, 'keyed by the dimensions the term has a hole along'


@pytest.mark.parametrize(
    ('held', 'claims'),
    [
        pytest.param(['g0'], [{'snapshot': [0, 1]}], id='one region over another dimension'),
        pytest.param(['g0', 'g2'], [{'generator': ['g1']}], id='one region over the same dimension'),
        pytest.param([], [{'snapshot': [3]}, {'generator': ['g0', 'g1']}], id='two nested regions, nothing held'),
    ],
)
def test_a_presence_outside_its_regions_admits_what_its_complement_written_out_would(
    held: list[str], claims: list[dict[str, list]]
) -> None:
    """The claimed rows stand in for the region's complement, which is a product less those rows; a filter must not tell them apart."""
    from specsolve._engine.terms import Presence, Unclaimed

    scope = builder().scope
    unclaimed = tuple(Unclaimed(pl.LazyFrame(c), tuple(c)) for c in claims)
    presence = Presence(pl.LazyFrame({'generator': held}, schema={'generator': pl.String}), ('generator',), unclaimed)
    rows = scope.product(('snapshot', 'generator')).select('snapshot', 'generator')
    on = presence.join_columns(('snapshot', 'generator'))
    kept = presence.narrow(rows, on).collect().sort('snapshot', 'generator')
    written_out = presence.materialized(scope, ('snapshot', 'generator'))
    expected = written_out.narrow(rows, written_out.join_columns(on)).collect().sort('snapshot', 'generator')
    assert kept.equals(expected), (
        'the claimed form keeps the rows the written-out complement keeps, no more, none twice'
    )
    assert kept.height > 0, 'the case admits some row, so the comparison is not of two empty tables'


#: A named expression, `cost * p`, for the cases that read it from one entry or two.
COST_P = program.ExpressionReference('cost_p', program.Multiply(P, COST, dims=P.dims), dims=P.dims)


def _reading_cost_p(entries: int) -> QueryBuilder:
    """A builder for a build whose *entries* constraints each read `cost_p` once."""
    zero = program.Constant(0.0, dims=())
    rows = {f'c{i}': program.Constraint(P.dims, COST_P, '>=', zero) for i in range(entries)}
    return QueryBuilder(Scope(replace(PROGRAM, constraints=rows), attached(), VARIABLES), builds=True)


@pytest.mark.parametrize(
    ('entries', 'built'),
    [
        pytest.param(2, 1, id='read by two entries, built once'),
        pytest.param(1, 2, id='read by one entry, built at each ask'),
    ],
)
def test_a_named_expression_is_built_once_per_build_where_entries_share_it(entries: int, built: int) -> None:
    """Each entry runs its own query, so an expression two of them read is held in memory once; one entry's stays a query its joins push into."""
    builder, calls = _reading_cost_p(entries), []

    def build() -> ExpressionTerms:
        calls.append(1)
        return ExpressionTerms((), ())

    first, second = (builder._named_terms('cost_p', build, drops_zeros=False) for _ in range(2))
    assert len(calls) == built, 'the expression is built once where the program reads it twice'
    assert (first is second) == (built == 1), 'and the second reader is handed what the first built'


def test_a_region_condition_is_read_once_per_build() -> None:
    """Regions in many entries test the same few conditions; each condition's coordinates are read once."""
    builder = _reading_cost_p(1)
    when = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
    assert builder._claimed(when, ('generator',)) is builder._claimed(when, ('generator',)), (
        'a second region testing the same condition reuses the first read'
    )


@pytest.mark.parametrize(
    ('expression', 'kind'),
    [
        pytest.param(program.Multiply(P, COST, dims=P.dims), 'linear', id='a-variable'),
        pytest.param(
            program.Multiply(program.Multiply(P, P, dims=P.dims), COST, dims=P.dims), 'quadratic', id='a-square'
        ),
    ],
)
def test_a_factor_zero_at_every_row_forms_no_product(expression: program.Expression, kind: str) -> None:
    """`cost` is zero at every row, so a product with it is zero: under ``drops_zeros`` none of it is joined."""
    zeros = pl.LazyFrame({'generator': ['g0', 'g1', 'g2'], 'value': [0.0, 0.0, 0.0]})
    data = replace(attached(), parameters={**PARAMETERS, 'cost': zeros}, parameter_rows={'cost': 3})
    builder = QueryBuilder(Scope(PROGRAM, data, VARIABLES), builds=True)

    def product(*, drops_zeros: bool) -> pl.LazyFrame:
        terms = builder.expression(expression, 'objective', admits_quadratic=True, drops_zeros=drops_zeros)
        (term,) = getattr(terms, kind)
        return term.table

    assert joins(product(drops_zeros=False)) > 0, 'a position that keeps its zeros joins the factors'
    assert joins(product(drops_zeros=True)) == 0, 'a product with a factor zero at every row joins nothing'


def test_a_build_bounds_only_the_parameters_a_product_with_a_variable_reads() -> None:
    """A bound is a pass over every row of a table, so a parameter no such product reads is never scanned."""
    zeros = pl.LazyFrame({'generator': ['g0', 'g1', 'g2'], 'value': [0.0, 0.0, 0.0]})
    data = replace(attached(), parameters={**PARAMETERS, 'cost': zeros}, parameter_rows={'cost': 3})
    builder = QueryBuilder(Scope(PROGRAM, data, VARIABLES), builds=True)
    builder.expression(program.Multiply(P, COST, dims=P.dims), 'objective', drops_zeros=True)
    builder.expression(program.Sum(LOAD, (program.Axis('snapshot'),), dims=()), 'objective', drops_zeros=True)
    assert set(builder._magnitudes) == {'cost'}, 'only the factor beside the variable is bounded, not `load`'


def test_a_factor_left_without_its_zeros_keeps_its_nulls() -> None:
    """A null is a coefficient the coverage check refuses, so only an exact zero leaves the factor."""
    table = pl.LazyFrame({'generator': ['g0', 'g1', 'g2'], CONSTANT: [0.0, None, 2.0]})
    (kept,) = _nonzero((Term(('generator',), table, 'constant'),))
    assert kept.table.collect()[CONSTANT].to_list() == [None, 2.0], 'the zero leaves, the null stays'


def test_sum_over_an_absent_dim_scales_by_that_dims_cardinality():
    """Linopy parity: summing a snapshot-only term over `generator` repeats it."""
    inner = program.Sum(P, (program.Axis('generator'),), dims=('snapshot',))
    terms = builder().expression(program.Sum(inner, (program.Axis('generator'),), dims=('snapshot',)), 'test')
    assert '3' in query(terms.linear[0].table)


def test_sum_swaps_the_source_dim_for_the_target_and_emits_no_aggregate():
    onto = ('bus', 'snapshot')
    node = program.Sum(program.Join(P, GEN_BUS_JOIN, dims=onto), GEN_BUS_JOIN.axes, dims=onto)
    term = builder().expression(node, 'test').linear[0]
    assert term.dims == ('snapshot', 'bus')
    assert columns(term.table) == ['snapshot', 'bus', COL, COEFF]
    assert 'AGGREGATE' not in query(term.table)
    assert joins(term.table) == 1


def test_translate_keeps_its_dims_and_joins_the_dim_table_twice():
    """Bounded halo: a row at ord *o* lands at ord *o + by*, no window."""
    term = builder().expression(program.Translate(P, 'snapshot', offset=1, wrap=True, dims=P.dims), 'test').linear[0]
    assert term.dims == ('snapshot', 'generator')
    assert columns(term.table) == ['generator', 'snapshot', COL, COEFF]
    assert joins(term.table) == 2
    assert 'OVER' not in query(term.table)


def test_wrapping_is_modulo_and_acyclic_is_not():
    cyclic = builder().expression(program.Translate(P, 'snapshot', offset=1, wrap=True, dims=P.dims), 't').linear[0]
    acyclic = builder().expression(program.Translate(P, 'snapshot', offset=1, wrap=False, dims=P.dims), 't').linear[0]
    assert '%' in query(cyclic.table)
    assert '%' not in query(acyclic.table)


def test_a_shape_operator_along_a_dim_the_expression_lacks_is_refused():
    with pytest.raises(SpecsolveError, match='shift'):
        builder().expression(program.Translate(COST, 'snapshot', offset=1, wrap=True, dims=COST.dims), 'test')


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------


def test_a_dimension_comparison_filters_a_column_already_in_the_table():
    """Pointwise, and free: no table is read to decide it."""
    table = narrowed(builder().scope, ('snapshot',), program.Mask(program.DimensionComparison('snapshot', '>', 0)))
    text = query(table)
    assert 'FILTER' in text
    assert 'JOIN' not in text


def test_a_parameter_condition_needs_a_join():
    table = narrowed(
        builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',)))
    )
    text = query(table)
    assert 'JOIN' in text
    assert 'FILTER' in text


def test_a_name_the_condition_is_certain_of_is_inner_joined():
    """The rows a left join would keep here are rows the filter then drops."""
    text = query(
        narrowed(builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',))))
    )
    assert 'INNER JOIN' in text
    assert 'LEFT JOIN' not in text


def test_the_same_condition_under_an_or_is_left_joined_again():
    """Under an ``Or`` a missing value can make the condition true, so no row is dropped early."""
    where = program.Mask(
        program.Or(
            program.ParameterDefined('available', ('generator',)),
            program.DimensionComparison('generator', '==', 'g'),
        )
    )
    text = query(narrowed(builder().scope, ('generator',), where))
    assert 'LEFT JOIN' in text
    assert 'INNER JOIN' not in text


def test_what_a_bare_name_asks_is_decided_by_its_entry():
    """Three readings, and the declared dtype picks — not the column that turned up."""
    numeric = query(
        narrowed(builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',))))
    )
    boolean = query(
        narrowed(
            builder({'available': 'bool'}).scope,
            ('generator',),
            program.Mask(program.ParameterDefined('available', ('generator',))),
        )
    )
    text = query(
        narrowed(
            builder({'available': 'str'}).scope,
            ('generator',),
            program.Mask(program.ParameterDefined('available', ('generator',))),
        )
    )

    assert 'is_finite' in numeric, 'a number has to be finite as well as present'
    assert 'is_finite' not in boolean, 'a boolean is its own answer'
    assert 'is_finite' not in text, 'and a string is defined wherever it has a row'
    assert 'is_not_null' in text


# ---------------------------------------------------------------------------
# tables and bounds
# ---------------------------------------------------------------------------


def test_a_table_cross_joins_its_dim_tables_and_carries_their_positions():
    table = narrowed(builder().scope, ('snapshot', 'generator'), None)
    assert columns(table) == ['snapshot', '__position snapshot__', 'generator', '__position generator__']
    assert 'CROSS' in query(table)


def test_a_table_with_no_condition_has_nothing_to_filter():
    assert 'FILTER' not in query(narrowed(builder().scope, ('snapshot', 'generator'), None))


def test_a_condition_reading_part_of_the_table_narrows_by_semi_join():
    """The condition is evaluated over the product of the dimensions it reads, and the full product semi-joined."""
    table = narrowed(
        builder().scope,
        ('snapshot', 'generator'),
        program.Mask(program.ParameterDefined('available', ('generator',))),
    )
    assert 'SEMI JOIN' in query(table)


def test_a_condition_reading_every_dim_filters_instead():
    """A full-width truth set is as wide as the product itself, so a filter replaces the semi-join."""
    where = program.Mask(
        program.And(
            program.ParameterDefined('load', ('snapshot',)),
            program.ParameterDefined('available', ('generator',)),
        )
    )
    assert 'SEMI JOIN' not in query(narrowed(builder().scope, ('snapshot', 'generator'), where))


def test_a_parameter_bound_joins_on_the_variable_table():
    variable = program.Variable(('snapshot', 'generator'), upper=COST)
    bounded = builder().bounds(VARIABLES['p'].table, 'p', variable)
    assert {'lb', 'ub'} <= set(columns(bounded))
    assert joins(bounded) == 1


def test_a_constant_bound_needs_no_join_at_all():
    bounded = builder().bounds(VARIABLES['p'].table, 'p', PROGRAM.variables['p'])
    assert {'lb', 'ub'} <= set(columns(bounded))
    assert joins(bounded) == 0


def test_a_side_the_program_leaves_open_is_an_infinite_column():
    """A program says an open side is `None`, and a relational sink reads an infinity in `lb` and `ub`."""
    variable = program.Variable(('snapshot', 'generator'), lower=None, upper=None)
    table = pl.LazyFrame({'snapshot': [0], 'generator': ['a'], COL: [0]})
    bounded = builder().bounds(table, 'p', variable).select('lb', 'ub').collect()
    assert bounded.row(0) == (float('-inf'), float('inf')), 'an open side is the infinity on that side'


def test_a_zero_edge_writes_its_rows_like_any_other_fill():
    """`edge=0` over a constant leaves a row, not a gap.

    The presence branch counts a filled slot as present, so the table has a
    row for it. Over a term there is nothing to write: the vacated slot
    contributes no term.
    """
    sources = AttachedSources(
        parameters={'load': pl.LazyFrame({'snapshot': [0, 1, 2], 'value': [10.0, 20.0, 30.0]})},
        dimensions={'snapshot': Dimension.of('snapshot', pl.Series([0, 1, 2]))},
        relations={},
        parameter_rows={'load': 3},
        program=PROGRAM,
        given={},
    )
    q = QueryBuilder(Scope(PROGRAM, sources, VARIABLES))
    shifted = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=0.0, dims=LOAD.dims)

    rows = q.expression(shifted, 'test').constant[0].table.collect().sort('snapshot')
    assert rows['snapshot'].to_list() == [0, 1, 2], 'the vacated snapshot has no row, so its zero is invisible'
    assert rows[CONSTANT].to_list() == [0.0, 10.0, 20.0], 'the fill is the value at the vacated slot'

    bare = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=None, dims=LOAD.dims)
    vacated = q.expression(bare, 'test').constant[0].table.collect().sort('snapshot')
    assert vacated['snapshot'].to_list() == [1, 2], 'a bare shift vacates, and that is a gap on purpose'
