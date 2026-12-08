"""The query builder is lazy: a program node goes in and a query comes out, no row read, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import polars as pl
import pytest
from mathspec import program

from specsolve._attached import AttachedSources, Dimension
from specsolve._engine.conditions import narrowed
from specsolve._engine.indices import Placement, admitted
from specsolve._engine.queries import QueryBuilder, Solution, _collected_in_memory, shared_expressions
from specsolve._engine.scope import Scope
from specsolve._engine.terms import ExpressionTerms, Presence, Term, presences_of
from specsolve._names import COEFF, COL, CONSTANT
from specsolve.errors import SpecsolveError

GEN_BUS = program.Relation((('generator', 'generator'), ('bus', 'bus')), ('generator',))
P = program.VariableReference('p', dims=('generator', 'snapshot'))
Q = program.VariableReference('q', dims=('generator', 'snapshot'))
R = program.VariableReference('r', dims=('generator',))
COST = program.ParameterReference('cost', dims=('generator',))
LOAD = program.ParameterReference('load', dims=('snapshot',))
PU = program.ParameterReference('pu', dims=('snapshot', 'generator'))
AVAILABLE = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
LOADED = program.Mask(program.ParameterComparison('load', '>', 0.0, ('snapshot',)))
DEFINED = program.Mask(program.ParameterDefined('available', ('generator',)))
PP = program.ExpressionReference('pp', program.Add(P, P, dims=P.dims), dims=P.dims)
COST_P = program.ExpressionReference('cost_p', program.Multiply(P, COST, dims=P.dims), dims=P.dims)

PROGRAM = program.Program(
    parameters={
        'cost': program.Parameter(('generator',)),
        'load': program.Parameter(('snapshot',)),
        'available': program.Parameter(('generator',)),
    },
    variables={'p': program.Variable(('snapshot', 'generator'))},
    constraints={},
    objective=program.Objective('minimize', P),
    dimensions={
        'snapshot': program.Dimension(ordered=True),
        'generator': program.Dimension(),
        'bus': program.Dimension(),
    },
    relations={'gen_bus': GEN_BUS},
)

#: The data a query is written against: schemas only, no rows.
ATTACHED = AttachedSources(
    parameters={
        'cost': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
        'load': pl.LazyFrame(schema={'snapshot': pl.Int64, 'value': pl.Float64}),
        'available': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64}),
    },
    dimensions={
        'snapshot': Dimension('snapshot', pl.Series(range(24), dtype=pl.Int64), None),
        'generator': Dimension('generator', pl.Series(['g0', 'g1', 'g2']), None),
        'bus': Dimension('bus', pl.Series(['b0', 'b1']), None),
    },
    relations={'gen_bus': pl.LazyFrame(schema={'generator': pl.String, 'bus': pl.String})},
    parameter_rows={},
    program=PROGRAM,
    given={},
)
VARIABLES = {
    'p': Placement(
        ('snapshot', 'generator'),
        pl.LazyFrame(schema={'snapshot': pl.Int64, 'generator': pl.String, COL: pl.Int64}),
        0,
        0,
        None,
    )
}
EVERY_SNAPSHOT = pl.DataFrame(
    {'snapshot': [s for s in range(24) for _ in ('g0', 'g1')], 'generator': ['g0', 'g1'] * 24, 'value': 1.0}
)
NOWHERE = pl.LazyFrame(schema={'generator': pl.String})
T = pl.LazyFrame({'generator': ['g0', 'g1']})
U = pl.LazyFrame({'generator': ['g0', 'g1']})
G = ('generator',)


def _builder(
    dtypes: dict[str, str] | None = None, *, data: AttachedSources = ATTACHED, variables=VARIABLES, **kwargs
) -> QueryBuilder:
    """A query builder over PROGRAM with the declared parameter dtypes a case needs."""
    parameters = {n: replace(p, dtype=(dtypes or {}).get(n, p.dtype)) for n, p in PROGRAM.parameters.items()}
    return QueryBuilder(Scope(replace(PROGRAM, parameters=parameters), data, variables), **kwargs)


def _masked(variables: dict[str, program.Variable], held: dict[str, Placement], solution=None) -> QueryBuilder:
    masked = replace(PROGRAM, variables=variables)
    return QueryBuilder(Scope(masked, ATTACHED, held), solution)


def _narrowed() -> QueryBuilder:
    """`p` and `q` under one condition, since a presence only narrows across terms."""
    over = ('snapshot', 'generator')
    return _masked(
        {name: program.Variable(over, where=AVAILABLE) for name in ('p', 'q')},
        {
            name: replace(VARIABLES['p'], present=Presence(NOWHERE, ('generator',), of=('variable', name)))
            for name in ('p', 'q')
        },
    )


def _wholly_conditioned() -> QueryBuilder:
    """`r` under a condition over every dimension it has."""
    table = NOWHERE.with_columns(pl.lit(0, dtype=pl.Int64).alias(COL))
    present = Presence(NOWHERE, ('generator',), of=('variable', 'r'))
    return _masked(
        {'r': program.Variable(('generator',), where=AVAILABLE)}, {'r': Placement(R.dims, table, 0, 0, present)}
    )


def _dense(missing: program.VariableMissing) -> QueryBuilder:
    """A builder at a solution, whose `r` has a condition that admits every generator."""
    table = pl.LazyFrame({'generator': ['g0', 'g1', 'g2'], COL: [0, 1, 2]})
    return _masked(
        {'r': program.Variable(('generator',), where=AVAILABLE, missing=missing)},
        {'r': Placement(('generator',), table, 0, 3, None)},
        Solution(pl.Series([1.0, 2.0, 3.0]), None, {}, 'the probe solved nothing'),
    )


def _with_pu(rows: pl.DataFrame) -> QueryBuilder:
    """`pu` over ``(snapshot, generator)`` under ``missing: absent``, holding *rows*."""
    masked = replace(PROGRAM, parameters={**PROGRAM.parameters, 'pu': program.Parameter(PU.dims, missing='absent')})
    data = replace(
        ATTACHED,
        parameters={**ATTACHED.parameters, 'pu': rows.lazy()},
        parameter_rows={'pu': rows.height},
        program=masked,
    )
    return QueryBuilder(Scope(masked, data, VARIABLES))


def _sharing(base: QueryBuilder, expression: program.ExpressionReference, entries: int) -> QueryBuilder:
    """*base* as the builder of a build whose *entries* constraints each read *expression*."""
    zero = program.Constant(0.0, dims=())
    rows = {f'c{i}': program.Constraint(P.dims, expression, '>=', zero) for i in range(entries)}
    reading = replace(base.scope.program, constraints=rows)
    return replace(base, scope=replace(base.scope, program=reading), builds=True, shared=shared_expressions(reading))


def _sharing_pp() -> QueryBuilder:
    return _sharing(_narrowed(), PP, 2)


def columns(table: pl.LazyFrame) -> list[str]:
    return table.collect_schema().names()


def query(table: pl.LazyFrame) -> str:
    """The query plan as text, which an admissibility judgement is read off."""
    return table.explain(optimized=False)


def joins(table: pl.LazyFrame) -> int:
    return query(table).count('JOIN:')


def _over_bus(operand: program.Expression) -> program.Sum:
    join = program.JoinColumns('gen_bus', GEN_BUS, joined=('generator',), grouped=('bus',))
    return program.Sum(program.Join(operand, join, dims=('bus', 'snapshot')), join.axes, dims=('bus', 'snapshot'))


SUM_P = program.Sum(P, (program.Axis('generator'),), dims=('snapshot',))
PQ = program.Add(P, Q, dims=P.dims)
PP_BARE = program.Add(P, P, dims=P.dims)
IN_LOADED = program.Cases((program.Region(LOADED, P),), dims=P.dims)
P_PU = program.Multiply(P, PU, dims=P.dims)
OVER = ('snapshot', 'generator')
TERM = ['snapshot', 'generator', COL, COEFF]
SHIFTED = ['generator', 'snapshot', COL, COEFF]


class TestExpressions:
    @pytest.mark.parametrize(
        ('expression', 'kinds', 'dims', 'held', 'joined', 'says'),
        [
            pytest.param(P, ['linear'], OVER, TERM, 0, (), id='a-variable-is-one-linear-term'),
            pytest.param(COST, ['constant'], ('generator',), ['generator', CONSTANT], 0, (), id='a-parameter'),
            pytest.param(program.Add(P, P, dims=P.dims), ['linear'] * 2, OVER, TERM, 0, (), id='an-addition'),
            pytest.param(program.Multiply(P, COST, dims=P.dims), ['linear'], OVER, TERM, 1, (), id='a-product'),
            pytest.param(SUM_P, ['linear'], ('snapshot',), ['snapshot', COL, COEFF], 0, (), id='a-sum'),
            pytest.param(program.Sum(SUM_P, (program.Axis('generator'),), dims=('snapshot',)), ['linear'], ('snapshot',),
                         ['snapshot', COL, COEFF], 1, ('3',), id='a-sum-over-an-absent-dim-scales-by-its-cardinality'),
            pytest.param(_over_bus(P), ['linear'], ('snapshot', 'bus'), ['snapshot', 'bus', COL, COEFF], 1, (), id='a-sum-by'),
            pytest.param(program.Translate(P, 'snapshot', offset=1, wrap=True, dims=P.dims), ['linear'], OVER, SHIFTED, 2, ('%',),
                         id='a-cyclic-shift-is-modulo'),
            pytest.param(program.Translate(P, 'snapshot', offset=1, wrap=False, dims=P.dims), ['linear'], OVER, SHIFTED, 2, (),
                         id='an-acyclic-shift'),
        ],
    )  # fmt: skip
    def test_a_node_becomes_terms_over_its_dims_with_no_aggregate_and_no_window(
        self, expression, kinds, dims, held, joined, says
    ):
        """`+` concatenates, a sum leaves the aggregate to assembly, and a shift joins the dim table twice, no window."""
        terms = _builder().expression(expression, 'test')
        term = (*terms.linear, *terms.constant)[0]
        plan = query(term.table)
        assert [t.kind for t in (*terms.linear, *terms.constant)] == kinds, 'one term per operand, of its kind'
        assert (term.dims, columns(term.table), joins(term.table)) == (dims, held, joined), 'dims, columns and joins'
        assert all(s in plan for s in says)
        unsaid = {'AGGREGATE', 'OVER', '%'} - set(says)
        assert not [s for s in unsaid if s in plan], f'the plan holds one of {unsaid}'

    @pytest.mark.parametrize(
        ('expression', 'error', 'match'),
        [
            pytest.param(program.Multiply(P, P, dims=P.dims), AssertionError, 'quadratic product in an affine position',
                         id='a-quadratic-product-in-an-affine-position-is-an-invariant'),
            pytest.param(program.Translate(COST, 'snapshot', offset=1, wrap=True, dims=COST.dims), SpecsolveError, 'shift',
                         id='a-shape-operator-along-a-dim-the-expression-lacks'),
        ],
    )  # fmt: skip
    def test_what_the_builder_refuses(self, expression, error, match):
        with pytest.raises(error, match=match):
            _builder().expression(expression, 'test')

    @pytest.mark.parametrize(
        ('builder', 'expression', 'count'),
        [
            pytest.param(_narrowed, program.Add(PQ, P, dims=P.dims), 2, id='p-q-and-p-again-#2323'),
            pytest.param(_sharing_pp, PP, 1, id='a-shared-expression-reading-p-twice'),
            pytest.param(_sharing_pp, program.Add(PP, P, dims=P.dims), 1, id='a-shared-expression-and-a-bare-p'),
            pytest.param(_narrowed, program.Add(P, P, dims=P.dims), 1, id='a-condition-over-some-dimensions'),
            pytest.param(_wholly_conditioned, program.Add(R, R, dims=R.dims), 1, id='a-condition-over-every-dim'),
            pytest.param(_narrowed, program.Cases((program.Region(LOADED, PP_BARE),), dims=P.dims), 1, id='inside-a-region'),
            pytest.param(_narrowed, program.Add(IN_LOADED, IN_LOADED, dims=P.dims), 1, id='in-two-regions-under-one-condition'),
            pytest.param(partial(_with_pu, EVERY_SNAPSHOT), program.Add(P_PU, P_PU, dims=P.dims), 1,
                         id='a-parameter-with-no-row-at-some-coordinates'),
        ],
    )  # fmt: skip
    def test_a_variable_read_twice_narrows_by_one_presence(self, builder, expression, count) -> None:
        """Every read of a name, shared expressions included, names one presence, so the rows are narrowed by it once (#2269, #2323)."""
        terms = builder().expression(expression, 'test')
        assert len(presences_of(terms.linear)) == count, 'one presence per variable, however often it is read'

    @pytest.mark.parametrize(('builder', 'name', 'keys'), [
        pytest.param(_narrowed, 'p', [('generator',)], id='a-variable-by-its-condition'),
        pytest.param(partial(_with_pu, EVERY_SNAPSHOT), 'pu', [('generator',)], id='a-parameter-whole-along-one'),
        pytest.param(partial(_with_pu, EVERY_SNAPSHOT.slice(1)), 'pu', [('snapshot', 'generator')], id='a-gap-along-both'),
        pytest.param(partial(_dense, 'absent'), 'r', [], id='a-dense-variable-carries-none'),
    ])  # fmt: skip
    def test_a_presence_is_keyed_only_by_the_dimensions_it_is_sparse_along(self, builder, name, keys):
        """A key the term is whole along costs a region the product of it, and a dense variable has nothing to narrow."""
        built = builder()
        is_variable = name in built.scope.program.variables
        term = built._variable_term(name) if is_variable else built._parameter_term(name)
        assert [p.keys for p in term.presences] == keys, 'keyed by the dimensions the term has a gap along'

    def test_a_dense_variable_is_read_back_with_nothing_to_fill(self) -> None:
        """A numeric `missing:` fills what a condition leaves out by a join, and a dense variable has nothing left out."""
        assert joins(_dense(0)._solved_term('r').table) == 0, '`r` has a value at every generator'


class TestShapeOperators:
    def test_a_factor_with_a_sum_under_it_is_added_up_before_the_product(self):
        """`p * sum(load, over=snapshot)` holds one row per coordinate of `p`, not one per coordinate and snapshot."""
        generators = ['a', 'b', 'c']
        data = replace(
            ATTACHED,
            parameters={**ATTACHED.parameters, 'load': pl.LazyFrame({'snapshot': range(24), 'value': [1.0] * 24})},
        )
        coordinates = pl.LazyFrame(
            {'snapshot': [s for s in range(24) for _ in generators], 'generator': generators * 24, COL: range(72)}
        )
        total = program.Sum(LOAD, (program.Axis('snapshot'),), dims=())
        builder = _builder(data=data, variables={'p': Placement(OVER, coordinates, 0, 72, None)})
        rows = builder.expression(program.Multiply(P, total, dims=P.dims), 'test').linear[0].table.collect()
        assert rows.height == 72, 'one row per coordinate of p, not one per coordinate and snapshot'
        assert rows[COEFF].unique().to_list() == [24.0], 'every term carries the whole total'

    @pytest.mark.parametrize(('expression', 'joined'), [
        pytest.param(PQ, [1, 1], id='p-and-q-each-by-the-other'),
        pytest.param(P, [0], id='a-lone-term-by-nothing'),
        pytest.param(program.Add(PQ, P, dims=P.dims), [1, 1, 1], id='a-repeat-by-the-presence-once-#2323'),
    ])  # fmt: skip
    def test_a_reduction_narrows_a_term_by_each_presence_it_does_not_carry(self, expression, joined):
        """`sum(p + q)` sums where each exists, by a semi join that asks whether a key occurs, so nothing is deduplicated."""
        reduced = program.Sum(expression, (program.Axis('generator'),), dims=('snapshot',))
        terms = _narrowed().expression(reduced, 'test').linear
        assert [joins(t.table) for t in terms] == joined, 'one semi join per presence the term does not carry'
        assert all('SEMI JOIN' in query(t.table) for t in terms if joins(t.table))
        assert not [t for t in terms if 'UNIQUE' in query(t.table)], 'a distinct on the right changes no row'

    @pytest.mark.parametrize(('held', 'claims'), [
        pytest.param(['g0'], [{'snapshot': [0, 1]}], id='one-region-over-another-dimension'),
        pytest.param(['g0', 'g2'], [{'generator': ['g1']}], id='one-region-over-the-same-dimension'),
        pytest.param([], [{'snapshot': [3]}, {'generator': ['g0', 'g1']}], id='two-nested-regions-nothing-held'),
    ])  # fmt: skip
    def test_a_presence_outside_its_regions_admits_what_its_complement_written_out_would(self, held, claims):
        """The claimed rows stand in for the region's complement, which a filter must not tell apart."""
        scope = _builder().scope
        unclaimed = tuple(Presence(pl.LazyFrame(c), tuple(c), of=('condition', AVAILABLE)) for c in claims)
        presence = Presence(
            pl.LazyFrame({'generator': held}, schema={'generator': pl.String}), ('generator',), unclaimed
        )
        rows = scope.product(OVER).select(*OVER)
        kept = presence.narrow(rows).collect().sort(*OVER)
        assert kept.equals(presence.written_out(scope).narrow(rows).collect().sort(*OVER)), (
            'the claimed form keeps the rows the written-out complement keeps, no more, none twice'
        )
        assert kept.height > 0, 'the case admits some row, so the comparison is not of two empty tables'

    @pytest.mark.parametrize(('entries', 'built'), [
        pytest.param(2, 1, id='read-by-two-entries-built-once'),
        pytest.param(1, 2, id='read-by-one-built-at-each-ask'),
    ])  # fmt: skip
    def test_what_entries_share_is_read_once_per_build(self, entries: int, built: int) -> None:
        """An expression two entries read is collected into memory once, and a region's condition is read once."""
        builder, calls = _sharing(_builder(), COST_P, entries), []

        def build() -> ExpressionTerms:
            calls.append(1)
            return ExpressionTerms()

        first, second = builder._shared_terms('cost_p', build), builder._shared_terms('cost_p', build)
        assert len(calls) == built, 'the expression is built once where the program reads it twice'
        assert (first is second) == (built == 1), 'and the second reader is handed what the first built'
        read = admitted(builder.scope, ('generator',), AVAILABLE)
        assert admitted(builder.scope, ('generator',), AVAILABLE) is read, 'a second region reuses the first read'

    def test_a_named_expression_collected_in_memory_has_the_tables_it_was_built_with(self) -> None:
        """Every table a shared expression's terms read comes back beside the term, presence and region it belongs to."""

        def table(column: str, label: str) -> pl.LazyFrame:
            return pl.LazyFrame({column: [label]})

        claimed = (
            Presence(table('snapshot', 'u0'), ('snapshot',), of=('condition', AVAILABLE)),
            Presence(table('generator', 'u1'), ('generator',), of=('condition', ~AVAILABLE)),
        )
        g = ('generator',)
        terms = ExpressionTerms(
            (
                Term(g, table('generator', 'p'), 'linear', (Presence(table('generator', 'x0'), g),)),
                Term(g, table('generator', 'q'), 'linear', (Presence(table('generator', 'x1'), g, claimed),)),
                Term(g, table('generator', 'c'), 'constant', (Presence(table('generator', 'x2'), g),)),
                Term(g, table('generator', 'pq'), 'quadratic'),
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
                    *(
                        (f'.presences[{j}].unclaimed[{k}]', u.table)
                        for j, x in enumerate(p.presences)
                        for k, u in enumerate(x.unclaimed)
                    ),
                ]
            ]

        assert read(_collected_in_memory(terms)) == read(terms), 'each collected table lands where its query stood'

    @pytest.mark.parametrize(
        ('a', 'b', 'same'),
        [
            pytest.param(Presence(T, G, of=('variable', 'p')), Presence(U, G, of=('variable', 'p')), True, id='one-variable-in-two-tables'),
            pytest.param(Presence(T, G, of=('variable', 'p')), Presence(T, G, of=('variable', 'q')), False, id='two-variables-in-one-table'),
            pytest.param(Presence(T, G, of=('variable', 'p')), Presence(T, ('snapshot',), of=('variable', 'p')), False,
                         id='one-variable-on-other-columns'),
            pytest.param(Presence(T, G, of=('parameter', 'pu')), Presence(U, G, of=('parameter', 'pu')), True, id='one-parameter-in-two-tables'),
            pytest.param(Presence(T, G, of=('variable', 'p')), Presence(T, G, of=('parameter', 'p')), False,
                         id='a-variable-and-a-parameter-of-one-name'),
            pytest.param(Presence(T, G), Presence(T, G), True, id='one-table'),
            pytest.param(Presence(T, G), Presence(U, G), False, id='two-tables-same-rows'),
            pytest.param(Presence(T, G, (Presence(T, G, of=('condition', AVAILABLE)),)), Presence(T, G, (Presence(U, G, of=('condition', AVAILABLE)),)),
                         True, id='one-conditions-claim-in-two-tables'),
            pytest.param(Presence(T, G, (Presence(T, G, of=('condition', AVAILABLE)),)), Presence(T, G, (Presence(T, G, of=('condition', ~AVAILABLE)),)),
                         False, id='two-conditions-claims-in-one-table'),
        ],
    )  # fmt: skip
    def test_two_presences_are_one_only_where_they_admit_the_same_rows(self, a, b, same: bool) -> None:
        """A presence is one with another by what it holds, never by a table that merely has the same rows (#2269)."""
        assert (a.identity == b.identity) == same, 'one presence where they must admit the same rows'


class TestConditionsTablesAndBounds:
    @pytest.mark.parametrize(
        ('dtypes', 'dims', 'where', 'says', 'unsaid'),
        [
            pytest.param(None, ('snapshot',), program.Mask(program.DimensionComparison('snapshot', '>', 0)), ['FILTER'], ['JOIN'],
                         id='a-dimension-comparison-filters-a-column-already-there'),
            pytest.param(None, G, DEFINED, ['INNER JOIN', 'FILTER', 'is_finite'], ['LEFT JOIN'],
                         id='a-name-the-condition-is-certain-of-is-inner-joined-and-a-number-must-be-finite'),
            pytest.param(None, G, program.Mask(program.Or(DEFINED.root, program.DimensionComparison('generator', '==', 'g'))),
                         ['LEFT JOIN'], ['INNER JOIN'], id='under-an-or-a-missing-value-can-make-it-true-so-it-is-left-joined'),
            pytest.param({'available': 'bool'}, G, DEFINED, [], ['is_finite'], id='a-boolean-is-its-answer'),
            pytest.param({'available': 'str'}, G, DEFINED, ['is_not_null'], ['is_finite'], id='a-string-has-a-row'),
            pytest.param(None, OVER, None, ['CROSS'], ['FILTER'], id='a-table-cross-joins-its-dim-tables'),
            pytest.param(None, OVER, DEFINED, ['SEMI JOIN'], [], id='a-condition-reading-part-narrows-by-semi-join'),
            pytest.param(None, OVER, program.Mask(program.And(program.ParameterDefined('load', ('snapshot',)), DEFINED.root)),
                         [], ['SEMI JOIN'], id='a-condition-reading-every-dim-filters-instead'),
        ],
    )  # fmt: skip
    def test_a_condition_reads_only_what_it_needs(self, dtypes, dims, where, says, unsaid):
        """The declared dtype, not the column that turned up, picks what a bare name asks, and a table carries its positions."""
        table = narrowed(_builder(dtypes).scope, dims, where)
        plan = query(table)
        positions = [c for d in dims for c in (d, f'__position {d}__')]
        assert columns(table)[: len(positions)] == positions, 'each label beside its position'
        assert [s for s in says if s not in plan] == [], 'the plan holds what the condition needs'
        assert [s for s in unsaid if s in plan] == [], 'and nothing it does not'

    @pytest.mark.parametrize(
        ('variable', 'joined', 'row'),
        [
            pytest.param(program.Variable(OVER, upper=COST), 1, None, id='a-parameter-bound-joins'),
            pytest.param(program.Variable(OVER, lower=program.Constant(0.0, dims=()), upper=program.Constant(5.0, dims=())), 0,
                         (0.0, 5.0), id='a-constant-bound-needs-no-join'),
            pytest.param(program.Variable(OVER, lower=None, upper=None), 0, (float('-inf'), float('inf')),
                         id='a-side-the-program-leaves-open-is-an-infinity'),
        ],
    )  # fmt: skip
    def test_a_bound_is_a_column_beside_its_variable(self, variable, joined, row):
        table = pl.LazyFrame({'snapshot': [0], 'generator': ['a'], COL: [0]})
        bounded = _builder().bounds(table, 'p', variable)
        assert {'lb', 'ub'} <= set(columns(bounded)), 'both bounds stand beside the variable'
        assert joins(bounded) == joined
        if row:
            assert bounded.select('lb', 'ub').collect().row(0) == row, 'an open side is the infinity on that side'

    def test_a_zero_edge_writes_its_rows_like_any_other_fill(self):
        """`edge=0` over a constant counts the filled coordinate as present, so it leaves a row, and a bare shift none."""
        data = AttachedSources(
            parameters={'load': pl.LazyFrame({'snapshot': [0, 1, 2], 'value': [10.0, 20.0, 30.0]})},
            dimensions={'snapshot': Dimension.of('snapshot', pl.Series([0, 1, 2]))},
            relations={},
            parameter_rows={'load': 3},
            program=PROGRAM,
            given={},
        )
        q = QueryBuilder(Scope(PROGRAM, data, VARIABLES))
        shifted = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=0.0, dims=LOAD.dims)
        rows = q.expression(shifted, 'test').constant[0].table.collect().sort('snapshot')
        assert rows['snapshot'].to_list() == [0, 1, 2], 'the vacated snapshot has no row, so its zero is invisible'
        assert rows[CONSTANT].to_list() == [0.0, 10.0, 20.0], 'the fill is the value at the vacated coordinate'
        bare = program.Translate(LOAD, 'snapshot', 1, wrap=False, fill=None, dims=LOAD.dims)
        vacated = q.expression(bare, 'test').constant[0].table.collect().sort('snapshot')
        assert vacated['snapshot'].to_list() == [1, 2], 'a bare shift vacates, and that is a gap on purpose'
