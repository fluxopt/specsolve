"""The query builder is lazy: a program node goes in and a query comes out, and the one table read is a parameter's own, for its values, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import program

from specsolve._attached import AttachedSources, AttachPlan, Dimension
from specsolve._engine.conditions import Placement, admitted, narrowed
from specsolve._engine.factored import Factored, places_of
from specsolve._engine.queries import QueryBuilder, Solution, _ExpressionQuery
from specsolve._engine.scope import Scope
from specsolve._engine.terms import ExpressionTerms, Presence, Term, presences_of
from specsolve._names import InternalColumn
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Mapping

#: A generator's bus: the single-valued map, keyed by the generator.
GEN_BUS = program.DimensionTable((('generator', 'generator'), ('bus', 'bus')), ('generator',))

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
    dimension_tables={'generator': GEN_BUS},
)

P = program.VariableReference('p', dims=('generator', 'snapshot'))
Q = program.VariableReference('q', dims=('generator', 'snapshot'))
COST = program.ParameterReference('cost', dims=('generator',))
LOAD = program.ParameterReference('load', dims=('snapshot',))

#: A parameter under `missing: absent`, for the builders [`_with_pu`][] makes.
PU = program.ParameterReference('pu', dims=('snapshot', 'generator'))

#: A variable over `generator` alone, whose condition reads every dimension it has.
R = program.VariableReference('r', dims=('generator',))

#: A condition over `snapshot`, for a region its variable's condition does not read.
LOADED = program.Mask(program.ParameterComparison('load', '>', 0.0, ('snapshot',)))

#: The join every grouping case here reads: out of `generator`, into `bus`.
GEN_BUS_JOIN = program.JoinColumns('generator', GEN_BUS, joined=('generator',), grouped=('bus',))

#: Each dimension's labels as they arrived, kept uncast, so a table over one stays the plain type its schema names.
DIMENSIONS = {
    'snapshot': Dimension('snapshot', pl.Series(range(24), dtype=pl.Int64), None),
    'generator': Dimension('generator', pl.Series(['g0', 'g1', 'g2']), None),
    'bus': Dimension('bus', pl.Series(['b0', 'b1']), None),
}
TABLES = {'generator': pl.LazyFrame(schema={'generator': pl.String, 'bus': pl.String})}
PARAMETERS = {
    'cost': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
    'load': pl.LazyFrame(schema={'snapshot': pl.Int64, 'value': pl.Float64}),
    'available': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
}
VARIABLES = {
    'p': Placement(
        ('snapshot', 'generator'),
        pl.LazyFrame(schema={'snapshot': pl.Int64, 'generator': pl.String, InternalColumn.COL: pl.Int64}),
        0,
        0,
        None,
    )
}


def attached() -> AttachedSources:
    """The data a query is written against — schemas only, no rows."""
    return AttachedSources(
        parameters=PARAMETERS,
        dimensions=DIMENSIONS,
        tables=TABLES,
        parameter_rows={},
        program=PROGRAM,
        plan=AttachPlan(PROGRAM),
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


def numbers(p: Term) -> pl.Series:
    """The numbers *p* gives a build: each the model wrote, times and over the values at the rows its factors name."""
    return Factored.read(p.table.select(*places_of([p])[0]).collect(), (), [p]).numbers()


def query(table: pl.LazyFrame) -> str:
    """The query plan as text — what an admissibility judgement is read off."""
    return table.explain(optimized=False)


def joins(table: pl.LazyFrame) -> int:
    """How many joins the plan performs, counted on the ``… JOIN:`` headers polars prints."""
    return query(table).count('JOIN:')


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
    nowhere = pl.LazyFrame(schema={'generator': pl.String})
    tables = {
        name: replace(VARIABLES['p'], present=Presence(nowhere, ('generator',), of=('variable', name)))
        for name in ('p', 'q')
    }
    return QueryBuilder(Scope(masked, attached(), tables))


def _wholly_conditioned() -> QueryBuilder:
    """A query builder whose `r` has a condition over every dimension it has."""
    where = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
    masked = replace(PROGRAM, variables={'r': program.Variable(('generator',), where=where)})
    nowhere = pl.LazyFrame(schema={'generator': pl.String})
    held = Placement(
        ('generator',),
        nowhere.with_columns(pl.lit(0, dtype=pl.Int64).alias(InternalColumn.COL)),
        0,
        0,
        Presence(nowhere, ('generator',), of=('variable', 'r')),
    )
    return QueryBuilder(Scope(masked, attached(), {'r': held}))


def _dense_under_a_condition(missing: program.VariableMissing) -> QueryBuilder:
    """A query builder at a solution, whose `r` has a condition that admits every generator, declared with *missing*."""
    where = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
    masked = replace(PROGRAM, variables={'r': program.Variable(('generator',), where=where, missing=missing)})
    held = Placement(
        ('generator',), pl.LazyFrame({'generator': ['g0', 'g1', 'g2'], InternalColumn.COL: [0, 1, 2]}), 0, 3, None
    )
    solution = Solution(pl.Series([1.0, 2.0, 3.0]), None, {}, 'the probe solved nothing')
    return QueryBuilder(Scope(masked, attached(), {'r': held}), solution)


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


#: A condition over `generator`, for the cases that need one and read none of its rows.
AVAILABLE = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))

#: A named expression, `cost * p`, for the cases that read it from one entry or two.
COST_P = program.ExpressionReference('cost_p', program.Multiply(P, COST, dims=P.dims), dims=P.dims)


def _reading_cost_p(entries: int) -> QueryBuilder:
    """A builder for a build whose *entries* constraints each read `cost_p` once."""
    zero = program.Constant(0.0, dims=())
    rows = {f'c{i}': program.Constraint(P.dims, COST_P, '>=', zero) for i in range(entries)}
    reading = replace(PROGRAM, constraints=rows)
    shared = frozenset({'cost_p'} if entries > 1 else ())
    return QueryBuilder(Scope(reading, attached(), VARIABLES), builds=True, shared=shared)


class TestContract:
    class TestTablesAndBounds:
        def test_a_zero_edge_writes_its_rows_like_any_other_fill(self):
            """`edge=0` over a constant counts the filled coordinate as present, so it leaves a row, and a bare shift none."""
            sources = AttachedSources(
                parameters={'load': pl.LazyFrame({'snapshot': [0, 1, 2], 'value': [10.0, 20.0, 30.0]})},
                dimensions={'snapshot': Dimension.of('snapshot', pl.Series([0, 1, 2]))},
                tables={},
                parameter_rows={'load': 3},
                program=PROGRAM,
                plan=AttachPlan(PROGRAM),
                given={},
            )
            q = QueryBuilder(Scope(PROGRAM, sources, VARIABLES))
            shifted = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=0.0, dims=LOAD.dims)

            rows = q.expression(shifted, 'test').constant[0].table.collect().sort('snapshot')
            assert rows['snapshot'].to_list() == [0, 1, 2], 'the vacated snapshot has no row, so its zero is invisible'
            assert rows[InternalColumn.CONSTANT_TERM].to_list() == [0.0, 10.0, 20.0], (
                'the fill is the value at the vacated coordinate'
            )

            bare = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=None, dims=LOAD.dims)
            vacated = q.expression(bare, 'test').constant[0].table.collect().sort('snapshot')
            assert vacated['snapshot'].to_list() == [1, 2], 'a bare shift vacates, and that is a gap on purpose'


class TestRefusals:
    class TestShapeOperators:
        """Each rewrites exactly one dimension column."""

        def test_a_shape_operator_along_a_dim_the_expression_lacks_is_refused(self):
            with pytest.raises(SpecsolveError, match='shift'):
                builder().expression(program.Translate(COST, 'snapshot', offset=1, wrap=True, dims=COST.dims), 'test')


class TestEdgeCases:
    class TestExpressions:
        def test_a_variable_turns_into_one_linear_term_over_its_dims(self):
            terms = builder().expression(P, 'test')
            assert len(terms.linear) == 1, 'one variable, one linear term'
            assert not terms.constant, 'a variable alone carries no constant'
            term = terms.linear[0]
            assert term.dims == ('snapshot', 'generator'), "the term keeps the variable's dimensions in order"
            assert term.kind == 'linear'
            assert columns(term.table) == ['snapshot', 'generator', InternalColumn.COL, InternalColumn.COEFFICIENT], (
                'labels, then the column index and the coefficient'
            )

        def test_a_parameter_is_a_constant_term_not_a_linear_one(self):
            """It holds its values twice: as the constant, and as the number one beside the row of its own table each is read at."""
            terms = builder().expression(COST, 'test')
            assert not terms.linear, 'a parameter alone carries no linear term'
            term = terms.constant[0]
            assert term.dims == ('generator',), "the constant keeps the parameter's dimension"
            assert term.kind == 'constant'
            [factor] = term.factors
            assert set(columns(term.table)) == {
                'generator',
                InternalColumn.CONSTANT_TERM,
                InternalColumn.SCALE,
                factor.column,
            }, 'labels, the constant, and the number the model wrote beside the row of the value'
            assert (factor.values.parameter, factor.values.dims) == ('cost', ('generator',)), (
                "the values a coefficient reads are the parameter's own table"
            )
            assert not factor.divides, 'and they are multiplied in, not divided by'

        def test_addition_concatenates_terms_rather_than_joining(self):
            """An LP row is a sum of terms, so ``+`` needs no query at all."""
            terms = builder().expression(program.Add(P, P, dims=P.dims), 'test')
            assert len(terms.linear) == 2, '`p + p` concatenates two terms rather than joining them'

        def test_multiplying_a_variable_by_a_parameter_joins_on_the_shared_dim(self):
            terms = builder().expression(program.Multiply(P, COST, dims=P.dims), 'test')
            term = terms.linear[0]
            assert term.dims == ('snapshot', 'generator'), "the product keeps the variable's dimensions"
            [factor] = term.factors
            assert columns(term.table) == [
                'snapshot',
                'generator',
                InternalColumn.COL,
                InternalColumn.COEFFICIENT,
                InternalColumn.SCALE,
                factor.column,
            ], (
                'labels, then the column index, the coefficient, the number the model wrote and the row of the cost it is multiplied by'
            )

            assert (factor.values.parameter, factor.divides) == ('cost', False), (
                "the cost stays in the parameter's own table, a factor of the term"
            )
            assert 'JOIN' in query(term.table)

        def test_a_variable_referenced_twice_narrows_the_rows_once(self):
            """`p + q + p` narrows by the presences of `p` and `q`, once each: a second semi join by one removes no row (#2323)."""
            terms = narrowed_builder().expression(program.Add(program.Add(P, Q, dims=P.dims), P, dims=P.dims), 'test')
            assert len(presences_of(terms.linear)) == 2, 'one presence for p and one for q'

        @pytest.mark.parametrize(
            'read',
            [
                pytest.param(lambda e: e, id='the expression reads p twice'),
                pytest.param(lambda e: program.Add(e, P, dims=P.dims), id='the expression and a bare p'),
            ],
        )
        def test_a_shared_expression_narrows_by_its_variables_presence_once(self, read) -> None:
            """An expression two entries share is collected into memory, and its terms still carry `p`'s presence itself, so `p` narrows the rows once (#2269)."""
            shared = program.ExpressionReference('pp', program.Add(P, P, dims=P.dims), dims=P.dims)
            zero = program.Constant(0.0, dims=())
            rows = {f'c{i}': program.Constraint(P.dims, shared, '>=', zero) for i in range(2)}
            narrowed = narrowed_builder()
            builder = replace(
                narrowed,
                scope=replace(narrowed.scope, program=replace(narrowed.scope.program, constraints=rows)),
                builds=True,
                shared=frozenset({'pp'}),
            )
            terms = builder.expression(read(shared), 'test')
            assert len(presences_of(terms.linear)) == 1, 'one presence for p, however it was read'

        @pytest.mark.parametrize(
            ('builder', 'expression'),
            [
                pytest.param(
                    lambda: narrowed_builder(), program.Add(P, P, dims=P.dims), id='a condition over some dimensions'
                ),
                pytest.param(
                    lambda: _wholly_conditioned(), program.Add(R, R, dims=R.dims), id='a condition over every dimension'
                ),
                pytest.param(
                    lambda: narrowed_builder(),
                    program.Cases((program.Region(LOADED, program.Add(P, P, dims=P.dims)),), dims=P.dims),
                    id='inside a region',
                ),
                pytest.param(
                    lambda: narrowed_builder(),
                    program.Add(
                        program.Cases((program.Region(LOADED, P),), dims=P.dims),
                        program.Cases((program.Region(LOADED, P),), dims=P.dims),
                        dims=P.dims,
                    ),
                    id='in two regions under one condition',
                ),
                pytest.param(
                    lambda: _with_pu(_EVERY_SNAPSHOT),
                    program.Add(
                        program.Multiply(P, PU, dims=P.dims), program.Multiply(P, PU, dims=P.dims), dims=P.dims
                    ),
                    id='a parameter with no row at some coordinates',
                ),
            ],
        )
        def test_a_variable_read_twice_narrows_by_one_presence(self, builder, expression) -> None:
            """Each read of a variable or a parameter builds its presence again, and every one names it, so the rows are narrowed by it once (#2269)."""
            terms = builder().expression(expression, 'test')
            assert len(presences_of(terms.linear)) == 1, 'one presence for the variable, however often it is read'

        def test_a_dense_variable_carries_no_presence(self) -> None:
            """A condition that admits every coordinate leaves nothing for a presence to narrow, and each one costs a join."""
            term = replace(_dense_under_a_condition('absent'), solution=None).expression(R, 'test').linear[0]
            assert term.presences == (), '`r` is built at every generator, so no row can lie outside it'

        def test_a_dense_variable_is_read_back_with_nothing_to_fill(self) -> None:
            """A numeric `missing:` fills the coordinates a condition leaves out by a join, and a dense variable has none."""
            term = _dense_under_a_condition(0).expression(R, 'test').constant[0]
            assert joins(term.table) == 0, '`r` has a value at every generator, so no join looks for one to fill'

        def test_a_quadratic_product_in_an_affine_position_is_an_invariant_not_a_refusal(self):
            """A quadratic product in an affine position is the lane contradicting itself, and would drop a variable."""
            with pytest.raises(AssertionError, match='quadratic product in an affine position'):
                builder().expression(program.Multiply(P, P, dims=P.dims), 'test')

    class TestShapeOperators:
        """Each rewrites exactly one dimension column."""

        def test_sum_drops_the_dim_it_sums_over_without_aggregating(self):
            """The aggregate lives in the terminal assembly, not in the term."""
            terms = builder().expression(program.Sum(P, (program.Axis('generator'),), dims=('snapshot',)), 'test')
            term = terms.linear[0]
            assert term.dims == ('snapshot',), 'the summed dimension is gone'
            assert columns(term.table) == ['snapshot', InternalColumn.COL, InternalColumn.COEFFICIENT], (
                'labels, then the column index and the coefficient'
            )
            assert 'AGGREGATE' not in query(term.table)

        def test_a_factor_with_a_sum_under_it_is_added_up_before_the_product(self):
            """`p * sum(load, over=snapshot)` holds one row per coordinate of `p`, not one per coordinate and snapshot."""
            snapshots, generators = range(24), ['a', 'b', 'c']
            data = replace(
                attached(),
                parameters=dict(PARAMETERS, load=pl.LazyFrame({'snapshot': list(snapshots), 'value': [1.0] * 24})),
            )
            coordinates = pl.LazyFrame(
                {
                    'snapshot': [s for s in snapshots for _ in generators],
                    'generator': generators * len(snapshots),
                    InternalColumn.COL: range(len(snapshots) * len(generators)),
                }
            )
            total = program.Sum(LOAD, (program.Axis('snapshot'),), dims=())
            terms = QueryBuilder(
                Scope(declared(), data, {'p': Placement(('snapshot', 'generator'), coordinates, 0, 72, None)})
            ).expression(program.Multiply(P, total, dims=P.dims), 'test')
            term = terms.linear[0]
            [factor] = term.factors
            rows = term.table.collect()
            assert rows.height == 72, 'one row per coordinate of p, not one per coordinate and snapshot'
            assert factor.values.parameter is None, "the total is a value the query derived, and no parameter's table"
            assert factor.values.table[InternalColumn.CONSTANT_TERM].to_list() == [24.0], (
                'the load is added up once, before the product'
            )
            assert rows[InternalColumn.SCALE].unique().to_list() == [1.0], (
                'beside the coefficient is the number the model wrote, and the total is not multiplied into it'
            )
            assert numbers(term).unique().to_list() == [24.0], 'every term carries the whole total'

        def test_a_reduction_carries_absence_between_terms_and_not_into_the_one_it_came_from(self):
            """`sum(p + q)` sums where each exists, and a lone term is not narrowed by itself, so it costs no join."""
            both = narrowed_builder().expression(
                program.Sum(program.Add(P, Q, dims=P.dims), (program.Axis('generator'),), dims=('snapshot',)), 'test'
            )
            assert [joins(t.table) for t in both.linear] == [1, 1], (
                "each term is narrowed by the other's absence, with one join each"
            )
            assert all('SEMI JOIN' in query(t.table) for t in both.linear)

            alone = narrowed_builder().expression(
                program.Sum(P, (program.Axis('generator'),), dims=('snapshot',)), 'test'
            )
            assert joins(alone.linear[0].table) == 0

        def test_a_reduction_narrows_a_term_by_each_presence_once(self):
            """In `sum(p + q + p)` each term is narrowed by the one presence it does not carry: a repeat removes no row (#2323)."""
            terms = narrowed_builder().expression(
                program.Sum(
                    program.Add(program.Add(P, Q, dims=P.dims), P, dims=P.dims),
                    (program.Axis('generator'),),
                    dims=('snapshot',),
                ),
                'test',
            )
            assert [joins(t.table) for t in terms.linear] == [1, 1, 1], 'p by q, q by p once, the second p by q'

        def test_a_reduction_narrows_by_existence_and_does_not_deduplicate(self):
            """A semi-join asks whether a key occurs, so a distinct on its right changes no row."""
            terms = narrowed_builder().expression(
                program.Sum(program.Add(P, Q, dims=P.dims), (program.Axis('generator'),), dims=('snapshot',)), 'test'
            )
            assert 'UNIQUE' not in query(terms.linear[0].table)

        @pytest.mark.parametrize(
            ('presence', 'keys'),
            [
                pytest.param(
                    lambda: narrowed_builder().expression(P, 'test').linear[0],
                    ('generator',),
                    id='a variable by its condition',
                ),
                pytest.param(
                    lambda: _with_pu(_EVERY_SNAPSHOT).expression(PU, 'test').constant[0],
                    ('generator',),
                    id='a parameter whole along one dimension',
                ),
                pytest.param(
                    lambda: _with_pu(_EVERY_SNAPSHOT.slice(1)).expression(PU, 'test').constant[0],
                    ('snapshot', 'generator'),
                    id='a parameter with a gap along both',
                ),
            ],
        )
        def test_a_presence_is_keyed_only_by_the_dimensions_it_is_sparse_along(self, presence, keys: tuple[str, ...]):
            """A `cases:` region over fewer dimensions widens a presence to their product, so a key the term is whole along costs that product."""
            [held] = presence().presences
            assert held.keys == keys, 'keyed by the dimensions the term has a gap along'

        @pytest.mark.parametrize(
            ('held', 'claims'),
            [
                pytest.param(['g0'], [{'snapshot': [0, 1]}], id='one region over another dimension'),
                pytest.param(['g0', 'g2'], [{'generator': ['g1']}], id='one region over the same dimension'),
                pytest.param(
                    [], [{'snapshot': [3]}, {'generator': ['g0', 'g1']}], id='two nested regions, nothing held'
                ),
            ],
        )
        def test_a_presence_outside_its_regions_admits_what_its_complement_written_out_would(
            self, held: list[str], claims: list[dict[str, list]]
        ) -> None:
            """The claimed rows stand in for the region's complement, which is a product less those rows; a filter must not tell them apart."""
            scope = builder().scope
            unclaimed = tuple(Presence(pl.LazyFrame(c), tuple(c), of=('condition', AVAILABLE)) for c in claims)
            presence = Presence(
                pl.LazyFrame({'generator': held}, schema={'generator': pl.String}), ('generator',), unclaimed
            )
            rows = scope.product(('snapshot', 'generator')).select('snapshot', 'generator')
            kept = presence.narrow(rows).collect().sort('snapshot', 'generator')
            expected = presence.written_out(scope).narrow(rows).collect().sort('snapshot', 'generator')
            assert kept.equals(expected), (
                'the claimed form keeps the rows the written-out complement keeps, no more, none twice'
            )
            assert kept.height > 0, 'the case admits some row, so the comparison is not of two empty tables'

        @pytest.mark.parametrize(
            ('entries', 'in_memory'),
            [
                pytest.param(2, True, id='read by two entries, collected into memory'),
                pytest.param(1, False, id='read by one entry, left a query'),
            ],
        )
        def test_a_named_expression_is_built_once_per_build_and_collected_where_entries_share_it(
            self, monkeypatch: pytest.MonkeyPatch, entries: int, in_memory: bool
        ) -> None:
            """Each entry runs its own query, so an expression two of them read is collected into memory; one entry's stays a query its joins push into, the same terms at each ask."""
            builder, calls, real = _reading_cost_p(entries), [], _ExpressionQuery.terms

            def counted(self: _ExpressionQuery, e: program.Expression) -> ExpressionTerms:
                if e is COST_P.body:
                    calls.append(1)
                return real(self, e)

            monkeypatch.setattr(_ExpressionQuery, 'terms', counted)
            first, second = builder.expression(COST_P, 'first'), builder.expression(COST_P, 'second')
            assert len(calls) == 1, 'the expression is built once, however often the program reads it'
            assert first is second, 'and the second reader is handed what the first built'
            assert ('JOIN' not in query(first.linear[0].table)) == in_memory, (
                'the product is a table in memory only where two entries read it'
            )

        def test_a_named_expression_collected_in_memory_has_the_tables_it_was_built_with(self) -> None:
            """Every table a shared expression's terms read comes back from collection beside the term, presence and region it belongs to."""
            from specsolve._engine.queries import _collected_in_memory

            def table(column: str, *labels: str, numbers: tuple[str, ...] = ()) -> pl.LazyFrame:
                return pl.LazyFrame({column: list(labels)} | {name: [1.0] * len(labels) for name in numbers})

            linear = (InternalColumn.COL, InternalColumn.COEFFICIENT)

            claimed = (
                Presence(table('snapshot', 'u0'), ('snapshot',), of=('condition', AVAILABLE)),
                Presence(table('generator', 'u1'), ('generator',), of=('condition', ~AVAILABLE)),
            )
            terms = ExpressionTerms(
                (
                    Term(
                        ('generator',),
                        table('generator', 'p', numbers=linear),
                        'linear',
                        (Presence(table('generator', 'x0'), ('generator',)),),
                    ),
                    Term(
                        ('generator',),
                        table('generator', 'q', numbers=linear),
                        'linear',
                        (Presence(table('generator', 'x1'), ('generator',), claimed),),
                    ),
                    Term(
                        ('generator',),
                        table('generator', 'c', numbers=(InternalColumn.CONSTANT_TERM,)),
                        'constant',
                        (Presence(table('generator', 'x2'), ('generator',)),),
                        regions=(Presence(table('generator', 'r0'), ('generator',)),),
                    ),
                    Term(
                        ('generator',),
                        table('generator', 'pq', numbers=(*linear, InternalColumn.SECOND_COL)),
                        'quadratic',
                    ),
                )
            )

            def read(held: ExpressionTerms) -> list[tuple[str, dict[str, list]]]:
                return [
                    (f'{kind}[{i}]{where}', frame.collect().to_dict(as_series=False))
                    for kind in ('linear', 'constant', 'quadratic')
                    for i, p in enumerate(getattr(held, kind))
                    for where, frame in [
                        ('', p.table),
                        *((f'.presences[{j}]', x.table) for j, x in enumerate(p.presences)),
                        *((f'.regions[{j}]', x.table) for j, x in enumerate(p.regions)),
                        *(
                            (f'.presences[{j}].unclaimed[{k}] on {u.keys}', u.table)
                            for j, x in enumerate(p.presences)
                            for k, u in enumerate(x.unclaimed)
                        ),
                    ]
                ]

            assert read(_collected_in_memory(terms)) == read(terms), 'each collected table lands where its query stood'

        @pytest.mark.parametrize(
            ('pair', 'same'),
            [
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), of=('variable', 'p')),
                        Presence(u, ('generator',), of=('variable', 'p')),
                    ),
                    True,
                    id="one variable's presence in two tables",
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), of=('variable', 'p')),
                        Presence(t, ('generator',), of=('variable', 'q')),
                    ),
                    False,
                    id='two variables in one table',
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), of=('variable', 'p')),
                        Presence(t, ('snapshot',), of=('variable', 'p')),
                    ),
                    False,
                    id='one variable on other columns',
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), of=('parameter', 'pu')),
                        Presence(u, ('generator',), of=('parameter', 'pu')),
                    ),
                    True,
                    id="one parameter's presence in two tables",
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), of=('variable', 'p')),
                        Presence(t, ('generator',), of=('parameter', 'p')),
                    ),
                    False,
                    id='a variable and a parameter of one name',
                ),
                pytest.param(
                    lambda t, u: (Presence(t, ('generator',)), Presence(t, ('generator',))), True, id='one table'
                ),
                pytest.param(
                    lambda t, u: (Presence(t, ('generator',)), Presence(u, ('generator',))),
                    False,
                    id='two tables with the same rows',
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), (Presence(t, ('generator',), of=('condition', AVAILABLE)),)),
                        Presence(t, ('generator',), (Presence(u, ('generator',), of=('condition', AVAILABLE)),)),
                    ),
                    True,
                    id="one condition's claim in two tables",
                ),
                pytest.param(
                    lambda t, u: (
                        Presence(t, ('generator',), (Presence(t, ('generator',), of=('condition', AVAILABLE)),)),
                        Presence(t, ('generator',), (Presence(t, ('generator',), of=('condition', ~AVAILABLE)),)),
                    ),
                    False,
                    id="two conditions' claims in one table",
                ),
            ],
        )
        def test_two_presences_are_one_only_where_they_admit_the_same_rows(self, pair, same: bool) -> None:
            """A presence is one with another by the variable or condition it holds, never by a table that merely has the same rows (#2269)."""
            rows = {'generator': ['g0', 'g1']}
            a, b = pair(pl.LazyFrame(rows), pl.LazyFrame(rows))
            assert (a.identity == b.identity) == same, 'one presence where they must admit the same rows'

        def test_a_region_condition_is_read_once_per_build(self) -> None:
            """Regions in many entries test the same few conditions; each condition's coordinates are read once."""
            builder = _reading_cost_p(1)
            when = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
            first = admitted(builder.scope, ('generator',), when)
            assert admitted(builder.scope, ('generator',), when) is first, (
                'a second region testing the same condition reuses the first read'
            )

        def test_sum_over_an_absent_dim_scales_by_that_dims_cardinality(self):
            """Linopy parity: summing a snapshot-only term over `generator` repeats it."""
            inner = program.Sum(P, (program.Axis('generator'),), dims=('snapshot',))
            terms = builder().expression(program.Sum(inner, (program.Axis('generator'),), dims=('snapshot',)), 'test')
            assert '3' in query(terms.linear[0].table)

        def test_sum_swaps_the_source_dim_for_the_target_and_emits_no_aggregate(self):
            onto = ('bus', 'snapshot')
            node = program.Sum(program.Join(P, GEN_BUS_JOIN, dims=onto), GEN_BUS_JOIN.axes, dims=onto)
            term = builder().expression(node, 'test').linear[0]
            assert term.dims == ('snapshot', 'bus'), '`generator` is swapped for `bus`'
            assert columns(term.table) == ['snapshot', 'bus', InternalColumn.COL, InternalColumn.COEFFICIENT], (
                'labels, then the column index and the coefficient'
            )
            assert 'AGGREGATE' not in query(term.table)
            assert joins(term.table) == 1

        def test_translate_keeps_its_dims_and_joins_the_dim_table_twice(self):
            """Bounded halo: a row at ord *o* lands at ord *o + by*, no window."""
            term = (
                builder()
                .expression(program.Translate(P, 'snapshot', offset=1, wrap=True, dims=P.dims), 'test')
                .linear[0]
            )
            assert term.dims == ('snapshot', 'generator'), 'a shift keeps its dimensions'
            assert columns(term.table) == ['generator', 'snapshot', InternalColumn.COL, InternalColumn.COEFFICIENT], (
                'the shifted dimension is rejoined last, then the column index and the coefficient'
            )
            assert joins(term.table) == 2
            assert 'OVER' not in query(term.table)

        def test_wrapping_is_modulo_and_acyclic_is_not(self):
            cyclic = (
                builder().expression(program.Translate(P, 'snapshot', offset=1, wrap=True, dims=P.dims), 't').linear[0]
            )
            acyclic = (
                builder().expression(program.Translate(P, 'snapshot', offset=1, wrap=False, dims=P.dims), 't').linear[0]
            )
            assert '%' in query(cyclic.table)
            assert '%' not in query(acyclic.table)

    class TestConditions:
        def test_a_dimension_comparison_filters_a_column_already_in_the_table(self):
            """Pointwise, and free: no table is read to decide it."""
            table = narrowed(
                builder().scope, ('snapshot',), program.Mask(program.DimensionComparison('snapshot', '>', 0))
            )
            text = query(table)
            assert 'FILTER' in text
            assert 'JOIN' not in text

        def test_a_parameter_condition_needs_a_join(self):
            table = narrowed(
                builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',)))
            )
            text = query(table)
            assert 'JOIN' in text
            assert 'FILTER' in text

        def test_a_name_the_condition_is_certain_of_is_inner_joined(self):
            """The rows a left join would keep here are rows the filter then drops."""
            text = query(
                narrowed(
                    builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',)))
                )
            )
            assert 'INNER JOIN' in text
            assert 'LEFT JOIN' not in text

        def test_the_same_condition_under_an_or_is_left_joined_again(self):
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

        def test_what_a_bare_name_asks_is_decided_by_its_entry(self):
            """Three readings, and the declared dtype picks — not the column that turned up."""
            numeric = query(
                narrowed(
                    builder().scope, ('generator',), program.Mask(program.ParameterDefined('available', ('generator',)))
                )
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

    class TestTablesAndBounds:
        def test_a_table_cross_joins_its_dim_tables_and_carries_their_positions(self):
            table = narrowed(builder().scope, ('snapshot', 'generator'), None)
            positions = [InternalColumn.POSITION.of('snapshot'), InternalColumn.POSITION.of('generator')]
            assert columns(table) == ['snapshot', positions[0], 'generator', positions[1]], (
                'each dimension, then its position, in the order the product was asked for'
            )
            assert 'CROSS' in query(table)

        def test_a_table_with_no_condition_has_nothing_to_filter(self):
            assert 'FILTER' not in query(narrowed(builder().scope, ('snapshot', 'generator'), None))

        def test_a_condition_reading_part_of_the_table_narrows_by_semi_join(self):
            """The condition is evaluated over the product of the dimensions it reads, and the full product semi-joined."""
            table = narrowed(
                builder().scope,
                ('snapshot', 'generator'),
                program.Mask(program.ParameterDefined('available', ('generator',))),
            )
            assert 'SEMI JOIN' in query(table)

        def test_a_condition_reading_every_dim_filters_instead(self):
            """A full-width truth set is as wide as the product itself, so a filter replaces the semi-join."""
            where = program.Mask(
                program.And(
                    program.ParameterDefined('load', ('snapshot',)),
                    program.ParameterDefined('available', ('generator',)),
                )
            )
            assert 'SEMI JOIN' not in query(narrowed(builder().scope, ('snapshot', 'generator'), where))

        def test_a_parameter_bound_joins_on_the_variable_table(self):
            variable = program.Variable(('snapshot', 'generator'), upper=COST)
            bounded = builder().bounds(VARIABLES['p'].table, 'p', variable)
            assert {InternalColumn.LB, InternalColumn.UB} <= set(columns(bounded)), 'both bounds are columns'
            assert joins(bounded) == 1

        def test_a_constant_bound_needs_no_join_at_all(self):
            bounded = builder().bounds(VARIABLES['p'].table, 'p', PROGRAM.variables['p'])
            assert {InternalColumn.LB, InternalColumn.UB} <= set(columns(bounded)), 'both bounds are columns'
            assert joins(bounded) == 0

        def test_a_side_the_program_leaves_open_is_an_infinite_column(self):
            """A program says an open side is `None`, and a relational sink reads an infinity in `lb` and `ub`."""
            variable = program.Variable(('snapshot', 'generator'), lower=None, upper=None)
            table = pl.LazyFrame({'snapshot': [0], 'generator': ['a'], InternalColumn.COL: [0]})
            bounded = builder().bounds(table, 'p', variable).select(InternalColumn.LB, InternalColumn.UB).collect()
            assert bounded.row(0) == (float('-inf'), float('inf')), 'an open side is the infinity on that side'
