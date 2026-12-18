"""The relational lane as such: matrix assembly, solver indices and the solver handoff, read off what a build holds, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from mathspec.program import (
    Add,
    Axis,
    Constant,
    Constraint,
    Expression,
    Join,
    JoinColumns,
    Mask,
    Multiply,
    Negate,
    Objective,
    Parameter,
    ParameterComparison,
    ParameterDefined,
    ParameterReference,
    Program,
    Relation,
    Sum,
    Variable,
    VariableReference,
)
from mathspec.program import Dimension as DeclaredDimension
from mathspec.spec import Spec

import specsolve as sps
from specsolve._attached import AttachedSources, Dimension, Positions
from specsolve._engine import assembly, conditions, queries, readback
from specsolve._engine.assembly import Assembly, _collapsed, _magnitude_range, _share_facts, _sorted_query
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope
from specsolve._engine.terms import Term
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS, WRITERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.tables import ranges
from specsolve._sources import tidy_sources
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import (
    SOLVER_VECTOR_LOAD,
    SOLVER_VECTOR_SPEC,
    build_program,
    override,
    primal_by_coordinate,
    solve_written_file,
)
from tests.differential import RTOL, differential
from tests.fixtures import raw_of
from tests.oracle import linopy, pd, transport_linopy_objective, xr

#: The smallest model with a parameter in the constant: `x >= rhs` over
#: two coordinates, `x` minimized and unbounded above.
RHS_SPEC = {
    'dimensions': {'i': {'dtype': 'int'}},
    'parameters': {'rhs': {'dims': ['i']}},
    'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0}}},  # no upper: +inf
    'constraints': {'c': {'dims': ['i'], 'expression': 'x >= rhs'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=i)'},
}


def relational_dispatch_program() -> Program:
    return Program(
        parameters={
            'p_max': Parameter(('generator',)),
            'cost': Parameter(('generator',)),
            'load': Parameter(('snapshot',)),
        },
        variables={
            'p': Variable(
                ('snapshot', 'generator'),
                where=Mask(ParameterComparison('p_max', '>', 0, ('generator',))),
                lower=Constant(0.0, dims=()),
                upper=ParameterReference('p_max', dims=('generator',)),
            )
        },
        constraints={
            'power_balance': Constraint(
                ('snapshot',),
                lhs=Sum(
                    VariableReference('p', dims=('generator', 'snapshot')),
                    over=(Axis('generator'),),
                    dims=('snapshot',),
                ),
                sense='==',
                rhs=ParameterReference('load', dims=('snapshot',)),
            )
        },
        objective=Objective('minimize', relational_total_cost()),
        dimensions={'snapshot': DeclaredDimension(dtype='int', ordered=True), 'generator': DeclaredDimension()},
    )


def relational_dispatch_sources(gens: pd.DataFrame, load: pd.DataFrame) -> dict:
    return {
        'p_max': gens[['generator', 'p_max']].rename(columns={'p_max': 'value'}),
        'cost': gens[['generator', 'cost']].rename(columns={'cost': 'value'}),
        'load': load,
        'snapshot': load[['snapshot']],
        'generator': gens[['generator']],
    }


#: The smallest string-dimension model: `x` bounded by `cap` over `node`, forced to it by `k`, minimized.
RELATIONAL_NODE_CAP_SPEC = {
    'dimensions': {'node': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['node']}},
    'variables': {'x': {'dims': ['node'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'k': {'dims': ['node'], 'expression': 'x >= cap'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=node)'},
}


def relational_total_cost() -> Sum:
    """``sum(p * cost, over=[generator, snapshot])``, the objective both programs here minimize."""
    p = VariableReference('p', dims=('generator', 'snapshot'))
    product = Multiply(p, ParameterReference('cost', dims=('generator',)), dims=p.dims)
    return Sum(product, over=(Axis('generator'), Axis('snapshot')), dims=())


@pytest.fixture
def relational_dispatch_data():
    """The spec's dispatch instance, with one generator retired to `p_max = 0`, which the `where` leaves absent."""
    rng = np.random.default_rng(7)
    n_s, n_g = 40, 6
    gens = pd.DataFrame(
        {
            'generator': [f'g{i}' for i in range(n_g)],
            'p_max': rng.uniform(50, 200, n_g).round(3),
            'cost': rng.uniform(5, 100, n_g).round(3),
        }
    )
    gens.loc[1, 'p_max'] = 0.0
    load = pd.DataFrame(
        {
            'snapshot': np.arange(n_s),
            'value': (rng.uniform(0.2, 0.7, n_s) * gens['p_max'].sum()).round(3),
        }
    )
    return gens, load


def dispatch_linopy_objective(gens: pd.DataFrame, load: pd.DataFrame) -> float:
    gi = gens.set_index('generator')
    li = load.set_index('snapshot')['value']
    p_max = xr.DataArray.from_series(gi['p_max'])
    cost = xr.DataArray.from_series(gi['cost'])
    load_da = xr.DataArray.from_series(li)

    m = linopy.Model()
    mask = (p_max > 0).broadcast_like(load_da * p_max)
    p = m.add_variables(lower=0, upper=p_max, coords=[li.index, gi.index], name='p', mask=mask)
    m.add_constraints(p.sum('generator') == load_da, name='power_balance')
    m.add_objective((p * cost).sum())
    m.solve(solver_name='highs', output_flag=False)
    return float(m.objective.value)


#: The transport network's wiring, as the three maps a nodal balance reads.
WIRING = {
    'gen_bus': Relation((('generator', 'generator'), ('bus', 'bus')), ('generator',)),
    'from': Relation((('line', 'line'), ('bus', 'bus')), ('line',)),
    'to': Relation((('line', 'line'), ('bus', 'bus')), ('line',)),
}


def _onto_bus(operand: Expression, name: str) -> Sum:
    """*operand* summed through relation *name* the way a nodal balance reads it: out of its key, onto the bus."""
    relation = WIRING[name]
    columns = JoinColumns(name, relation, joined=relation.key, grouped=relation.values)
    onto = tuple(sorted({*operand.dims} - {*columns.joined_dims} | {*columns.grouped_dims}))
    return Sum(Join(operand, columns, dims=onto), columns.axes, dims=onto)


def transport_program() -> Program:
    injection = Add(
        Add(
            _onto_bus(VariableReference('p', dims=('generator', 'snapshot')), 'gen_bus'),
            _onto_bus(VariableReference('f', dims=('line', 'snapshot')), 'to'),
            dims=('bus', 'snapshot'),
        ),
        Negate(_onto_bus(VariableReference('f', dims=('line', 'snapshot')), 'from'), dims=('bus', 'snapshot')),
        dims=('bus', 'snapshot'),
    )
    return Program(
        parameters={
            'p_max': Parameter(('generator',)),
            'cost': Parameter(('generator',)),
            'cap': Parameter(('line',)),
            'cap_low': Parameter(('line',)),
            'load': Parameter(('snapshot', 'bus')),
        },
        variables={
            'p': Variable(
                ('snapshot', 'generator'),
                lower=Constant(0.0, dims=()),
                upper=ParameterReference('p_max', dims=('generator',)),
            ),
            'f': Variable(
                ('snapshot', 'line'),
                lower=ParameterReference('cap_low', dims=('line',)),
                upper=ParameterReference('cap', dims=('line',)),
            ),
        },
        constraints={
            'balance': Constraint(
                ('snapshot', 'bus'),
                lhs=injection,
                sense='==',
                rhs=ParameterReference('load', dims=('bus', 'snapshot')),
            )
        },
        objective=Objective('minimize', relational_total_cost()),
        dimensions={
            'snapshot': DeclaredDimension(dtype='int', ordered=True),
            'bus': DeclaredDimension(),
            'generator': DeclaredDimension(),
            'line': DeclaredDimension(),
        },
        relations=WIRING,
    )


def transport_sources(gens, lines, load) -> dict:
    """The transport instance as `tidy_sources` hands it to the engine: a labels table a dimension, a relation a map."""
    return {
        'p_max': gens[['generator', 'p_max']].rename(columns={'p_max': 'value'}),
        'cost': gens[['generator', 'cost']].rename(columns={'cost': 'value'}),
        'cap': lines[['line', 'cap']].rename(columns={'cap': 'value'}),
        'cap_low': lines[['line']].assign(value=-lines['cap']),
        'load': load,
        'snapshot': load[['snapshot']].drop_duplicates(),
        'bus': load[['bus']].drop_duplicates(),
        'generator': gens[['generator']],
        'line': lines[['line']],
        'gen_bus': gens[['generator', 'bus']],
        'from': lines[['line', 'from_bus']].rename(columns={'from_bus': 'bus'}),
        'to': lines[['line', 'to_bus']].rename(columns={'to_bus': 'bus'}),
    }


def solve_built(built):
    """*built* solved by HiGHS and read back, with no model around it."""
    with Highs(built.tables) as solver:
        return readback.result(built, solver.run(built.tables), 'highs', None)


#: `south` has no generator, so the sum that caps its imports is empty there.
EMPTY_GROUP_SPEC = {
    'dimensions': {'generator': {}, 'bus': {'dtype': 'str'}},
    'relations': {'gen_bus': {'key': 'generator', 'values': 'bus'}},
    'parameters': {'capacity': {'dims': ['generator']}},
    'variables': {'imports': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {
        'import_limit': {'dims': ['bus'], 'expression': 'imports <= sum(capacity, over=generator, by=gen_bus[bus])'}
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(imports, over=bus)'},
}
EMPTY_GROUP_SOURCES = {
    'bus': ['north', 'south'],
    'generator': pl.DataFrame({'generator': ['g1', 'g2']}),
    'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'north']}),
    'capacity': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [3.0, 4.0]}),
}


#: `on` gates the variable `x`, the constraint `limit` and the region of `used` that `floor` reads.
SHARED_CONDITION_SPEC = {
    'dimensions': {'g': {}, 't': {'dtype': 'int', 'ordered': True}},
    'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}, 'cap': {'dims': ['g']}},
    'variables': {
        'x': {'dims': ['g', 't'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 'cap'}},
        'y': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 1}},
    },
    'expressions': {
        'used': {'dims': ['g', 't'], 'cases': {'running': {'when': 'on', 'expression': 'x'}}, 'otherwise': 'y'}
    },
    'constraints': {
        'limit': {'dims': ['g', 't'], 'where': 'on', 'expression': 'x <= cap'},
        'floor': {'dims': ['g', 't'], 'expression': 'used >= 1'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
}

SHARED_CONDITION_SOURCES = {
    'g': ['a', 'b', 'c'],
    't': [0, 1],
    'on': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, False, True]}),
    'cap': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]}),
}


def _conditions_read(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Mask, tuple[str, ...]]]:
    """Every condition a build goes on to read off the data, beside the dimensions it is read over, in order."""
    read: list[tuple[Mask, tuple[str, ...]]] = []
    for module in (conditions, queries):
        real = module.narrowed

        def spied(scope, dims, where, real=real):
            if where is not None:
                read.append((where, tuple(dims)))
            return real(scope, dims, where)

        monkeypatch.setattr(module, 'narrowed', spied)
    return read


def _under_a_condition(where: str | None, reads: tuple[str, ...]) -> tuple[dict, dict]:
    """`x` and the constraint `c` over ``(a, b, c)`` under *where*, which reads `level` over *reads*.

    `level` is 1 or 2, by the parity of the coordinate's sum, so ``level > 1`` keeps half the coordinates.
    """
    sizes = {'a': 3, 'b': 4, 'c': 5}
    entry = {'dims': ['c', 'a', 'b']} | ({'where': where} if where else {})
    spec = {
        'dimensions': {d: {'dtype': 'int'} for d in sizes},
        'parameters': {'level': {'dims': list(reads)}} if where else {},
        'variables': {'x': entry | {'bounds': {'lower': 0}}, 'y': {'dims': ['a', 'b', 'c'], 'bounds': {'lower': 0}}},
        'constraints': {'c': entry | {'expression': 'x + 2 * y + x * y <= 1'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
    }
    sources: dict[str, object] = {d: list(range(n)) for d, n in sizes.items()}
    if where:
        sources['level'] = pl.DataFrame(
            [
                dict(zip(reads, k, strict=True)) | {'value': 1.0 + sum(k) % 2}
                for k in np.ndindex(*(sizes[d] for d in reads))
            ]
        )
    return spec, sources


def _objective_table(program, sources):
    """`obj` as `{col: coeff}`, plus whether the aggregate was skipped."""
    built = build_program(program, sources)
    obj = built.tables.obj
    return dict(
        zip(obj[InternalColumn.COL].to_list(), obj[InternalColumn.COEFFICIENT].to_list(), strict=True)
    ), obj.height


def _network(ends: tuple[str, str]) -> tuple[dict, dict]:
    """A balance of flows in minus flows out; `ends` is the second line's endpoints."""
    spec = {
        'dimensions': {
            'snapshot': {'dtype': 'int', 'ordered': True},
            'bus': {'dtype': 'str'},
            'line': {},
        },
        'relations': {
            'from': {'key': 'line', 'values': 'bus'},
            'to': {'key': 'line', 'values': 'bus'},
        },
        'parameters': {'cap': {'dims': ['line']}, 'load': {'dims': ['snapshot', 'bus']}},
        'variables': {'f': {'dims': ['snapshot', 'line'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
        'constraints': {
            'balance': {
                'dims': ['snapshot', 'bus'],
                'expression': 'sum(f, over=line, by=to[bus]) - sum(f, over=line, by=from[bus]) == load',
            }
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(sum(f, over=line), over=snapshot)'},
    }
    sources = {
        'snapshot': [0, 1],
        'bus': ['b0', 'b1'],
        'line': pl.DataFrame({'line': ['l0', 'l1']}),
        'from': pl.DataFrame({'line': ['l0', 'l1'], 'bus': ['b0', ends[0]]}),
        'to': pl.DataFrame({'line': ['l0', 'l1'], 'bus': ['b1', ends[1]]}),
        'cap': pl.DataFrame({'line': ['l0', 'l1'], 'value': [10.0, 10.0]}),
        'load': pl.DataFrame(
            {'snapshot': [0, 0, 1, 1], 'bus': ['b0', 'b1', 'b0', 'b1'], 'value': [0.0, 0.0, 0.0, 0.0]}
        ),
    }
    return spec, sources


#: `a` spells its sparsity out as zeros rather than as absent rows, which is
#: what a caller handing over a dense table does. `i=1` is zero throughout, so
#: that row asserts `0 >= 10` and is infeasible.
SPELLED_ZEROS_LABELS = {'i': [0, 1], 'j': [0, 1, 2, 3]}

SPELLED_ZEROS_SPEC = {
    'dimensions': {'i': {'dtype': 'int'}, 'j': {'dtype': 'int'}},
    'parameters': {'a': {'dims': ['i', 'j'], 'missing': 0}},
    'variables': {'x': {'dims': ['j'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'c': {'dims': ['i'], 'expression': 'sum(a * x, over=j) >= 10'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=j)'},
}


def _spelled_zeros(rows: list[list[float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            'i': [i for i, r in enumerate(rows) for _ in r],
            'j': [j for r in rows for j, _ in enumerate(r)],
            'value': [v for r in rows for v in r],
        }
    )


#: Two dimensions on purpose (see the test below): a single-dimension index table is a scan
#: and cannot come out of order.
POSITIONAL_COLS_SPEC = {
    'dimensions': {'i': {'dtype': 'int'}, 'j': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['i', 'j']}},
    'variables': {'x': {'dims': ['i', 'j'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'c': {'dims': ['i', 'j'], 'expression': 'x <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(sum(x, over=j), over=i)'},
}


#: A bound parameter dense over the whole variable product — a profile per
#: node, per hour. `p`'s upper bound spans exactly `p`'s dimensions, so alignment
#: is read by position rather than by join (`AttachedSources.dense_values`).
DENSE_BOUND_SPEC = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'n': {'dtype': 'str'}},
    'parameters': {'avail': {'dims': ['t', 'n']}, 'cost': {'dims': ['n']}},
    'variables': {'p': {'dims': ['t', 'n'], 'bounds': {'lower': 0, 'upper': 'avail'}}},
    'constraints': {'cap': {'dims': ['t'], 'expression': 'sum(p, over=n) <= 100'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p * cost)'},
}


#: The same numbers the linopy lane sees, with the coordinates deliberately out of
#: order — a positional attach that skipped the sort would pair every
#: coordinate with another one's bound.
SHUFFLED_BOUND = pl.DataFrame(
    {
        't': [2, 0, 1, 2, 0, 1],
        'n': ['b', 'b', 'a', 'a', 'a', 'b'],
        'value': [6.0, 2.0, 3.0, 5.0, 1.0, 4.0],
    }
)


FLAT_COST = pl.DataFrame({'n': ['a', 'b'], 'value': [1.0, 1.0]})

#: The labels those two carry, which every build of them has to be handed.
DENSE_BOUND_LABELS = {'t': [0, 1, 2], 'n': ['a', 'b']}
FLAT_LABELS = {'n': ['a', 'b', 'c']}


def _aligned_for(spec, data, monkeypatch):
    """Which bound parameters were read by position building *spec*."""
    real = AttachedSources.dense_values
    read = set()

    def spy(self, name):
        read.add(name)
        return real(self, name)

    monkeypatch.setattr(AttachedSources, 'dense_values', spy)
    # the decision is recorded while the plan is built, before it runs
    with contextlib.suppress(SpecsolveError):
        sps.build(spec, data).close()
    bounds = {b for v in spec['variables'].values() for b in v.get('bounds', {}).values() if isinstance(b, str)}
    return {name: name in read for name in bounds}


#: One dimension, so the linopy lane can take it: the linopy loader wants a
#: `pd.Series` for a 1-D parameter and refuses a polars table for a 2-D one.
FLAT_SPEC = {
    'dimensions': {'n': {'dtype': 'str'}},
    'parameters': {'avail': {'dims': ['n']}, 'cost': {'dims': ['n']}},
    'variables': {'p': {'dims': ['n'], 'bounds': {'lower': 0, 'upper': 'avail'}}},
    'constraints': {'cap': {'dims': [], 'expression': 'sum(p, over=n) <= 100'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p * cost)'},
}


NETWORK = {
    'dimensions': {'from_bus': {'dtype': 'str'}, 'to_bus': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['from_bus', 'to_bus']}},
    'variables': {'f': {'dims': ['from_bus', 'to_bus'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(f)'},
}

#: Asymmetric, so a transposition changes the answer rather than hiding in it.
CAPS = {('n1', 'n1'): 1.0, ('n2', 'n1'): 5.0, ('n1', 'n2'): 500.0, ('n2', 'n2'): 1.0}


def _tidy_cap(names):
    """`cap` keyed by (from_bus, to_bus), read back off the normalised table by column name."""
    import pandas as pd

    wide = pd.DataFrame([(a, b, v) for (a, b), v in CAPS.items()], columns=[*names, 'value'])
    schema = Spec(**NETWORK)
    buses = {'from_bus': ['n1', 'n2'], 'to_bus': ['n1', 'n2']}
    table = tidy_sources(schema.program, {'cap': wide, **buses})['cap']
    columns = table.to_dict(as_series=False)
    return dict(zip(zip(columns['from_bus'], columns['to_bus'], strict=True), columns['value'], strict=True))


#: A dimension, a relation and a parameter, so each kind of source can come short of a column.
MAPPED = {
    'dimensions': {'g': {'dtype': 'str'}, 'b': {'dtype': 'str'}},
    'relations': {'gen_bus': {'key': 'g', 'values': 'b'}},
    'parameters': {'p_max': {'dims': ['g']}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'k': {'dims': ['b'], 'expression': 'sum(x, over=g, by=gen_bus[b]) <= 10'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}


def _share(keys: tuple[str, ...], cells: list[tuple[int, ...]], coefficients: list[float]) -> pl.DataFrame:
    """A stacked share: one row per cell, its *keys* as solver indices, beside its coefficient."""
    columns = {key: pl.Series([cell[i] for cell in cells], dtype=pl.Int64) for i, key in enumerate(keys)}
    return pl.DataFrame(columns | {InternalColumn.COEFFICIENT: pl.Series(coefficients, dtype=pl.Float64)})


def _random_share(keys: tuple[str, ...], height: int, width: int, seed: int) -> pl.DataFrame:
    """A shuffled share over few enough cells that most repeat, some to a sum of zero.

    The coefficients are whole, so no order of summing moves a bit.
    """
    rng = np.random.default_rng(seed)
    cells = [tuple(int(v) for v in rng.integers(0, width, len(keys))) for _ in range(height)]
    return _share(keys, cells, [float(v) for v in rng.integers(-3, 4, height)])


class TestContract:
    class TestWhatBindRefusesAndWhatItTakes:
        """Settled at attach, before a solver is opened, where the only inputs are the model and the shape of the data."""

        def test_a_parquet_labels_table_short_of_its_column_is_refused_by_name(self, tmp_path):
            spec = raw_of("""
        dimensions: {g: {dtype: str}}
        parameters: {p_max: {dims: [g]}}
        variables: {x: {dims: [g], bounds: {lower: 0, upper: p_max}}}
        objective: {sense: maximize, expression: sum(x)}
        """)
            given = {'g': {'gg': ['w', 's']}, 'p_max': {'g': ['w', 's'], 'value': [5.0, 5.0]}}
            paths = {key: str(tmp_path / f'{key}.parquet') for key in given}
            for key, path in paths.items():
                pl.DataFrame(given[key]).write_parquet(path)
            with pytest.raises(DataError, match="without a 'g' column"):
                tidy_sources(Spec(**spec).program, paths)

        @pytest.mark.parametrize(
            'dtype', [pytest.param(pl.Categorical, id='categorical'), pytest.param(pl.Enum(['c', 'b', 'a']), id='enum')]
        )
        def test_a_dictionary_encoded_label_the_dimension_lacks_is_refused(self, dtype):
            """A stray label is refused whatever dictionary its column arrived with."""
            cap = pl.DataFrame({'node': ['a', 'c'], 'value': [3.0, 4.0]}).with_columns(pl.col('node').cast(dtype))
            with pytest.raises(DataError, match="not labels of it: 'c'"):
                sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': cap})

        @pytest.mark.parametrize(
            'dtype',
            [
                pytest.param(pl.Categorical, id='categorical'),
                pytest.param(pl.Enum(['b', 'a']), id='enum-in-another-order'),
                pytest.param(pl.Enum(['z', 'a', 'b']), id='enum-with-a-label-the-dimension-lacks'),
            ],
        )
        def test_a_dictionary_encoded_source_column_binds_like_a_plain_one(self, dtype):
            """A dimension column with a dictionary of its own is a source encoding, re-encoded at attach into the dimension's own."""
            plain = pl.DataFrame({'node': ['a', 'b'], 'value': [3.0, 4.0]})
            encoded = plain.with_columns(pl.col('node').cast(dtype))

            with sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': encoded}) as model:
                from_encoded = model.solve().objective
            with sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': plain}) as model:
                from_plain = model.solve().objective

            assert from_encoded == pytest.approx(7.0), 'the two nodes at their caps of 3 and 4'
            assert from_encoded == pytest.approx(from_plain), 'the encoding changed the model'

        def test_missing_source_rejected(self, relational_dispatch_data):
            gens, load = relational_dispatch_data
            sources = relational_dispatch_sources(gens, load)
            del sources['cost']
            with pytest.raises(DataError, match="no data provided for parameter 'cost'"):
                tidy_sources(relational_dispatch_program(), sources)

    class TestTheConstantSideOfAConstraint:
        def test_a_constant_term_with_no_value_at_a_row_it_is_owed_is_refused(self, monkeypatch):
            """With the zero of an empty sum left unwritten, `south` has a row and no cap, which is refused rather than read as `imports <= 0`."""
            with sps.build(EMPTY_GROUP_SPEC, EMPTY_GROUP_SOURCES) as model:
                assert model.metrics().rows == 2, 'the empty sum is a zero, so `south` keeps its row'
            monkeypatch.setattr(QueryBuilder, '_empty_sums', lambda self, p: p)
            with pytest.raises(
                DataError, match="constraint 'import_limit': parameter 'capacity' covers 1 fewer coordinates"
            ):
                sps.build(EMPTY_GROUP_SPEC, EMPTY_GROUP_SOURCES)

    class TestTheIndexSpace:
        """Which rows exist, and in what order, is decided by the entry and never by the data."""

        @pytest.mark.parametrize(
            'labels',
            [
                pytest.param([2, 0, 1], id='rotated'),
                pytest.param([3, 2, 1], id='descending'),
            ],
        )
        def test_an_integer_dimension_out_of_ascending_order_keeps_each_row_on_its_label(self, labels):
            """Integer labels that are a run only once sorted are placed by their declared order, each on its own row."""
            spec = {
                'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
                'parameters': {'cap': {'dims': ['t']}},
                'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
                'constraints': {'k': {'dims': ['t'], 'expression': 'x <= cap'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(x, over=t)'},
            }
            cap = {label: 10.0 * label + 1.0 for label in labels}
            data = {'t': labels, 'cap': pl.DataFrame({'t': list(cap), 'value': list(cap.values())})}

            with sps.solve(spec, data) as result:
                x = primal_by_coordinate(result, 'x', 't')

            assert list(x) == labels, 'read-back follows label order'
            for label, bound in cap.items():
                assert x[label] == pytest.approx(bound), f'x at t={label} is bound by the cap of t={label}, no other'

        def test_two_solutions_over_different_members_concatenate(self):
            """An `Enum` column will not concatenate against other categories, and a sweep joins slices of other labels."""
            tables = []
            for members in (['a', 'b'], ['a', 'c']):
                cap = pl.DataFrame({'node': members, 'value': [1.0, 2.0]})
                with sps.build(
                    RELATIONAL_NODE_CAP_SPEC, {'node': pl.DataFrame({'node': members}), 'cap': cap}
                ) as model:
                    tables.append(model.solve().primal('x'))

            assert pl.concat(tables).height == 4

        def test_a_condition_a_missing_value_can_satisfy_keeps_the_rows_with_no_value(self):
            """Under `not` or `or` a missing value is what makes the condition true, so its join may not drop the row."""
            spec = {
                'dimensions': {'i': {'dtype': 'int'}},
                'parameters': {'a': {'dims': ['i'], 'missing': 'absent'}, 'b': {'dims': ['i'], 'missing': 'absent'}},
                'variables': {
                    'absent': {'dims': ['i'], 'where': 'not a', 'bounds': {'lower': 0, 'upper': 1}},
                    'either': {'dims': ['i'], 'where': 'a > 0 or b > 0', 'bounds': {'lower': 0, 'upper': 1}},
                    'both': {'dims': ['i'], 'where': 'a and a > 0', 'bounds': {'lower': 0, 'upper': 1}},
                    'mixed': {'dims': ['i'], 'where': 'a and not b', 'bounds': {'lower': 0, 'upper': 1}},
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(absent, over=i)'},
            }
            sources = {
                'i': [0, 1, 2, 3],
                'a': pl.DataFrame({'i': [0, 1], 'value': [5.0, -1.0]}),
                'b': pl.DataFrame({'i': [2], 'value': [7.0]}),
            }
            with sps.build(spec, sources) as model:
                surviving = {
                    name: sorted(model._built.variables[name].table.select('i').collect().to_series().to_list())
                    for name in ('absent', 'either', 'both', 'mixed')
                }
            assert surviving == {
                'absent': [2, 3],  # `a` is missing there, which is the whole condition
                'either': [0, 2],  # i=2 has no `a` at all and qualifies on `b`
                'both': [0],
                'mixed': [0, 1],  # `a` is certain, `b` is not
            }, 'which coordinates each `where` keeps when a parameter is missing'

    class TestWhatReachesTheSolverAsACoefficient:
        """One cell of the matrix is one coefficient, however many terms wrote to it."""

        def test_a_variable_appearing_twice_in_a_row_is_summed_not_duplicated(self):
            """`x + 2 * x` is two terms on one solver column, so the row holds one coefficient of 3 for it."""
            spec = override(RHS_SPEC, **{'constraints.c.expression': 'x + 2 * x >= rhs'})
            sources = {'i': [0, 1], 'rhs': pl.DataFrame({'i': [0, 1], 'value': [6.0, 9.0]})}
            with sps.build(spec, sources) as model:
                matrix = model._built.tables.matrix
                assert matrix.height == 2, 'one coefficient per row, not one per term'
                assert sorted(matrix[InternalColumn.COEFFICIENT].to_list()) == [3.0, 3.0], (
                    'one coefficient of 3 on each row'
                )
                result = model.solve()
            assert result.objective == pytest.approx(5.0), '6/3 + 9/3'

        @pytest.mark.parametrize(
            ('expression', 'height', 'coeff'),
            [
                pytest.param('x + y >= rhs', 4, 1.0, id='disjoint-variables-nothing-to-collapse'),
                pytest.param('x + 3 * x >= rhs', 2, 4.0, id='one-variable-twice-summed-onto-one-cell'),
            ],
        )
        def test_the_matrix_collapses_a_repeated_cell_and_leaves_the_rest_alone(self, expression, height, coeff):
            """Two terms over disjoint variables come out untouched, and two over one variable are summed onto its cell."""
            spec = override(
                RHS_SPEC,
                **{
                    'variables.y': {'dims': ['i'], 'bounds': {'lower': 0}},
                    'objective.expression': 'sum(x, over=i) + sum(y, over=i)',
                    'constraints.c.expression': expression,
                },
            )
            sources = {'i': [0, 1], 'rhs': pl.DataFrame({'i': [0, 1], 'value': [4.0, 6.0]})}

            with sps.build(spec, sources) as model:
                matrix = model._built.tables.matrix
                assert matrix.height == height, 'one coefficient per (row, col) cell the expression reaches'
                assert set(matrix[InternalColumn.COEFFICIENT].to_list()) == {coeff}, (
                    'every cell the expression reaches holds the summed coefficient'
                )

        def test_a_coefficient_of_zero_is_not_handed_to_the_solver(self):
            """Absence and a spelled-out zero say the same thing, so neither builds a term."""
            a = _spelled_zeros([[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 0.0, 0.0]])
            with sps.build(SPELLED_ZEROS_SPEC, SPELLED_ZEROS_LABELS | {'a': a}) as model:
                tables = model._built.tables
                assert tables.matrix.height == 3, 'the five zero coefficients reached the matrix'
                assert list(tables.matrix[InternalColumn.COEFFICIENT]) == [1.0, 2.0, 3.0], (
                    'the surviving coefficients are the nonzero ones'
                )

        def test_a_row_of_only_zeros_stays_the_infeasibility_it_is(self):
            """Zeros are pruned after termless rows are dropped, so `0 >= 10` stays a row and the model infeasible."""
            a = _spelled_zeros([[1.0, 1.0], [0.0, 0.0]])
            with sps.build(SPELLED_ZEROS_SPEC, {'i': [0, 1], 'j': [0, 1], 'a': a}) as model:
                tables = model._built.tables
                assert tables.row_count == 2, 'the all-zero row was dropped instead of kept'
                assert list(np.diff(tables.row_starts)) == [2, 0], 'the all-zero row should own no coefficients'
                assert model.solve().termination_condition == 'infeasible', 'a row asserting 0 >= 10 came back feasible'

    class TestAttachingAnIndexToADimension:
        """By name where there is one, by position otherwise."""

        def test_a_named_column_attaches_by_name_not_position(self):
            """Two dimensions over one label space let a transposed source type-check, so attaching by name shows it."""
            assert _tidy_cap(['from_bus', 'to_bus']) == CAPS
            assert _tidy_cap(['to_bus', 'from_bus']) == {(f, t): v for (t, f), v in CAPS.items()}

        @pytest.mark.parametrize(
            ('name', 'short', 'match'),
            [
                pytest.param('g', {'gg': ['w', 's']}, "without a 'g' column", id='a-labels-table'),
                pytest.param(
                    'gen_bus',
                    {'g': ['w', 's'], 'bus': ['n', 'e']},
                    r"must carry a column per column it declares, \['g', 'b'\]",
                    id='a-relation',
                ),
                pytest.param('p_max', {'gg': ['w', 's'], 'value': [5.0, 5.0]}, 'is missing columns', id='a-parameter'),
            ],
        )
        def test_a_parquet_path_short_of_a_column_is_refused_by_name(self, tmp_path, name, short, match):
            """All parquet paths are read in one pass, and a file short of a column is left to the reader that names it."""
            sources = {
                'g': pl.DataFrame({'g': ['w', 's']}),
                'b': pl.DataFrame({'b': ['n', 'e']}),
                'gen_bus': pl.DataFrame({'g': ['w', 's'], 'b': ['n', 'e']}),
                'p_max': pl.DataFrame({'g': ['w', 's'], 'value': [5.0, 5.0]}),
            }
            paths = {}
            for key, table in {**sources, name: pl.DataFrame(short)}.items():
                table.write_parquet(path := tmp_path / f'{key}.parquet')
                paths[key] = str(path)

            with pytest.raises(DataError, match=match):
                tidy_sources(Spec(**MAPPED).program, paths)


class TestRefusals:
    class TestThePositionalHandoff:
        """The sink is handed positions, not an index column, and position is the whole contract."""

        @pytest.mark.parametrize('length', [2, 5], ids=['short', 'long'])
        def test_a_solver_vector_that_does_not_span_the_model_is_refused(self, monkeypatch, length):
            """A short or a long vector is another model's answer, refused by the base's `run` for whichever sink."""

            class Crooked(Highs):
                def _solution(self, tables, *, dual, basis):
                    read = super()._solution(tables, dual=dual, basis=basis)
                    return replace(read, primal=[*read.primal, *([0.0] * length)][:length])

            monkeypatch.setitem(SOLVERS, 'highs', Crooked)
            with (
                sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model,
                pytest.raises(SpecsolveError, match=f'has {length} primal values for a model with 3'),
            ):
                model.solve()

        def test_a_table_as_tall_as_its_product_that_misses_a_coordinate_is_refused_rather_than_read(self):
            """`encoded` refuses a repeated coordinate, so only a caller of the engine can hold one; read by position, the gap would take another coordinate's bound."""
            program = sps.check(
                {
                    'dimensions': {'i': {'dtype': 'int'}},
                    'parameters': {'a': {'dims': ['i']}},
                    'variables': {'x': {'dims': ['i'], 'bounds': {'upper': 'a'}}},
                    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
                }
            )
            data = AttachedSources(
                parameters={'a': pl.LazyFrame({'i': [0, 0, 2], 'value': [1.0, 2.0, 3.0]})},
                dimensions={'i': Dimension.of('i', pl.Series('i', [0, 1, 2]))},
                relations={},
                parameter_rows={'a': 3},
                program=program,
            )
            assert data.is_dense('a'), 'a table of three rows over three labels is taken for whole'
            with pytest.raises(SpecsolveError, match="parameter 'a' is as tall as the product"):
                data.dense_values('a')

    class TestWhereTheLanesDifferByDesign:
        @pytest.mark.parametrize('expression', [
            pytest.param('sum(x * k + d, over=t) >= load', id='sum-over'),
            pytest.param('sum(sum(x * k + d, over=t, by=r_of[r]), over=r) >= load', id='sum-by'),
            pytest.param('sum(shift(x * k + d, along=t, offset=1, edge=0), over=t) >= load', id='shift'),
            pytest.param('sum(sum_back(x * k + d, along=t, window=2), over=t) >= load', id='sum-back'),
        ])  # fmt: skip
        def test_a_constant_beside_a_term_is_a_lane_gap_not_a_language_error(self, expression):
            """`check` passes and linopy builds it, so the refusal names the rewrite and is no `LanguageError` (#1137)."""
            spec = raw_of("""
        dimensions: {t: {dtype: int, ordered: true}, r: {dtype: str}}
        relations: {r_of: {key: t, values: r}}
        parameters: {k: {dims: [t]}, d: {dims: []}, load: {dims: []}}
        variables: {x: {dims: [t], where: t != 2, bounds: {lower: 0}}}
        objective: {sense: minimize, expression: 'sum(x, over=t)'}
        """) | {'constraints': {'bal': {'dims': [], 'expression': expression}}}
            sources = {'k': [1.0, 1.0, 1.0], 'load': 10.0, 't': [0, 1, 2], 'd': 1.0, 'r': ['n', 's']}
            sources |= {'r_of': pl.DataFrame({'t': [0, 1, 2], 'r': ['n', 'n', 's']})}
            sps.check(spec)
            with pytest.raises(SpecsolveError) as refusal:
                sps.solve(spec, sources)
            assert "constraint 'bal'" in str(refusal.value), 'a refusal names where in the file it happened'
            assert 'Declare the parameter over' in str(refusal.value), 'and the rewrite that reaches the same number'
            assert not isinstance(refusal.value, LanguageError), 'a lane gap is not a language error'


class TestEdgeCases:
    class TestTwoModelsRoundTrip:
        """Two whole models reach one objective built into ``highs``, into an LP file HiGHS re-reads, and by linopy."""

        def test_dispatch_roundtrip(self, relational_dispatch_data, tmp_path):
            """Solver and LP file agree with the linopy oracle, down to the dispatch."""
            gens, load = relational_dispatch_data
            oracle = dispatch_linopy_objective(gens, load)

            built = build_program(relational_dispatch_program(), relational_dispatch_sources(gens, load))

            result = solve_built(built)
            assert result.is_ok
            assert result.objective == pytest.approx(oracle, rel=RTOL), 'the solver reaches the linopy oracle'

            lp = tmp_path / 'dispatch.lp'
            WRITERS['.lp'].write(built.tables, lp)
            assert solve_written_file(lp) == pytest.approx(oracle, rel=RTOL), (
                'the LP file HiGHS re-reads reaches the linopy oracle'
            )

            primal = result.to_pandas('p')
            n_active = int((gens['p_max'] > 0).sum())
            assert len(primal) == n_active * len(load), 'a variable row the condition leaves out is absent, not zero'
            assert set(primal.columns) == {'snapshot', 'generator', 'value'}, 'primal joins back to the coordinates'
            balance = primal.groupby('snapshot')['value'].sum()
            expected = load.set_index('snapshot')['value']
            assert np.allclose(balance.sort_index(), expected.sort_index()), 'dispatch meets load in every snapshot'

        def test_transport_roundtrip(self, transport_data, tmp_path):
            """Solver and LP file agree with the linopy oracle."""
            gens, lines, load = transport_data
            oracle = transport_linopy_objective(gens, lines, load)
            assert np.isfinite(oracle), 'oracle model must be feasible'

            built = build_program(transport_program(), transport_sources(gens, lines, load))

            result = solve_built(built)
            assert result.is_ok
            assert result.objective == pytest.approx(oracle, rel=RTOL), 'the solver reaches the linopy oracle'

            lp = tmp_path / 'transport.lp'
            WRITERS['.lp'].write(built.tables, lp)
            assert solve_written_file(lp) == pytest.approx(oracle, rel=RTOL), (
                'the LP file HiGHS re-reads reaches the linopy oracle'
            )

            primal_f = result.to_pandas('f')
            caps = lines.set_index('line')['cap']
            limits = primal_f['line'].map(caps)
            assert (primal_f['value'].abs() <= limits + 1e-6).all()

    class TestWhatBindRefusesAndWhatItTakes:
        """Settled at attach, before a solver is opened, where the only inputs are the model and the shape of the data."""

        def test_an_awkward_path_is_a_value_not_syntax(self, tmp_path):
            """A quote in a directory name is as dull as one in a label, to a parquet source, the LP writer and archive."""
            odd = tmp_path / "o'brien"
            odd.mkdir()
            pl.DataFrame({'t': [0, 1], 'value': [1.0, 2.0]}).write_parquet(odd / 'load.parquet')
            pl.DataFrame({'t': [0, 1]}).write_parquet(odd / 'labels.parquet')
            spec = override(SOLVER_VECTOR_SPEC, **{'objective.expression': 'sum(x, over=t)'})
            sources = {'load': str(odd / 'load.parquet'), 't': str(odd / 'labels.parquet')}
            sps.write(spec, sources, odd / 'model.lp')
            assert sps.solve(spec, sources, archive=odd / 'solution').objective == pytest.approx(3.0), (
                'p meets each load'
            )
            assert (odd / 'solution' / 'answer' / 'primal' / 'x.parquet').exists()

    class TestTheConstantSideOfAConstraint:
        def test_a_rhs_read_again_out_of_order_is_spliced_in_row_order(self, monkeypatch):
            """An update splices a constraint's rows over the ones it owns with no sort of its own, so they are handed over in row order."""
            i = [0, 1, 2]
            constant_query = assembly.constant_query

            def backwards(*args):
                query, gaps = constant_query(*args)
                return query.sort(InternalColumn.ROW, descending=True), gaps

            with sps.build(RHS_SPEC, {'i': i, 'rhs': pl.DataFrame({'i': i, 'value': [1.0, 2.0, 3.0]})}) as model:
                monkeypatch.setattr(assembly, 'constant_query', backwards)
                model.update({'rhs': pl.DataFrame({'i': i, 'value': [5.0, 6.0, 7.0]})})
                rows = model._built.tables.rows
            assert rows.select(InternalColumn.ROW, InternalColumn.CONSTANT).rows() == [(0, 5.0), (1, 6.0), (2, 7.0)], (
                'each row beside its own new value'
            )

    class TestTheIndexSpace:
        """Which rows exist, and in what order, is decided by the entry and never by the data."""

        def test_a_condition_several_entries_share_is_read_once(self, monkeypatch):
            """A variable, a constraint and a region under one condition each read it off the data, three reads for one answer."""
            read = _conditions_read(monkeypatch)
            on = Mask(ParameterDefined('on', ('g',)))
            with sps.build(SHARED_CONDITION_SPEC, SHARED_CONDITION_SOURCES) as model:
                metrics = model.metrics()
                assert (metrics.columns, metrics.rows) == (10, 10), '`on` holds at two of three `g`, each over two `t`'
            assert [dims for where, dims in read if where == on] == [('g',)], (
                '`x`, `limit` and the region of `used` share `on`, so it is read once, over the dimension it reads'
            )

        def test_a_narrowed_variable_is_indexed_row_major_over_its_dimensions_sorted_by_name(self):
            """InternalColumn indices are contiguous over what the condition leaves, row-major over the dimensions in name order."""
            spec = {
                'dimensions': {
                    'snapshot': {'dtype': 'int', 'ordered': True},
                    'node': {'dtype': 'str'},
                    'tech': {'dtype': 'str'},
                },
                'parameters': {'cap': {'dims': ['node', 'tech']}, 'load': {'dims': ['snapshot']}},
                'variables': {
                    'p': {
                        'dims': ['snapshot', 'node', 'tech'],
                        'where': 'cap > 0',
                        'bounds': {'lower': 0, 'upper': 'cap'},
                    }
                },
                'constraints': {
                    'balance': {
                        'dims': ['snapshot', 'node'],
                        'expression': 'sum(p, over=tech) >= load',
                    }
                },
                'objective': {
                    'sense': 'minimize',
                    'expression': 'sum(sum(sum(p, over=tech), over=node), over=snapshot)',
                },
            }
            caps = [
                {
                    'node': n,
                    'tech': t,
                    'value': 0.0 if (n, t) in {('a', 'gas'), ('c', 'coal'), ('b', 'hydro')} else 10.0,
                }
                for n in ['a', 'b', 'c']
                for t in ['wind', 'gas', 'coal', 'hydro']
            ]
            sources = {
                'snapshot': list(range(5)),
                'node': ['a', 'b', 'c'],
                'tech': ['wind', 'gas', 'coal', 'hydro'],
                'cap': pl.DataFrame(caps),
                'load': pl.DataFrame({'snapshot': list(range(5)), 'value': [1.0] * 5}),
            }

            zero = {('a', 'gas'), ('c', 'coal'), ('b', 'hydro')}
            expected = [
                (s, n, t)
                for n in ['a', 'b', 'c']
                for s in range(5)
                for t in ['wind', 'gas', 'coal', 'hydro']
                if (n, t) not in zero
            ]

            with sps.build(spec, sources) as model:
                indexed = model._built.variables['p'].table.collect()

            assert indexed[InternalColumn.COL].to_list() == list(range(len(expected))), (
                'column indices must be contiguous and ascending'
            )
            assert list(indexed.select('snapshot', 'node', 'tech').iter_rows()) == expected, (
                'row-major over node, snapshot, tech, the dimensions sorted by name'
            )

        @pytest.mark.parametrize(
            'reads',
            [
                pytest.param(('a',), id='the-first'),
                pytest.param(('b',), id='the-middle'),
                pytest.param(('c',), id='the-last'),
                pytest.param(('a', 'b'), id='the-first-two'),
                pytest.param(('a', 'c'), id='the-outer-two'),
                pytest.param(('b', 'c'), id='the-last-two'),
            ],
        )
        def test_a_condition_on_any_of_the_dimensions_indexes_the_survivors_row_major_without_a_sort(
            self, reads: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
        ):
            """Wherever the dimensions a condition leaves free stand in the name order, the rows leave in index order."""
            sizes = {'a': 3, 'b': 4, 'c': 5}
            coords = list(np.ndindex(*(sizes[d] for d in reads)))
            live = {k: sum(k) % 3 != 0 for k in coords}
            spec = {
                'dimensions': {d: {'dtype': 'int'} for d in sizes},
                'parameters': {'live': {'dims': list(reads), 'dtype': 'bool', 'missing': False}},
                'variables': {'x': {'dims': ['c', 'a', 'b'], 'where': 'live', 'bounds': {'lower': 0, 'upper': 1}}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
            sources = {d: list(range(n)) for d, n in sizes.items()} | {
                'live': pl.DataFrame([dict(zip(reads, k, strict=True)) | {'value': v} for k, v in live.items()])
            }
            expected = [k for k in np.ndindex(*sizes.values()) if live[tuple(k[list(sizes).index(d)] for d in reads)]]
            emitted: list[bool] = []
            ordered = conditions.in_position_order

            def recording(materialised: pl.DataFrame, position: str) -> pl.DataFrame:
                if set(sizes) <= set(materialised.columns):
                    emitted.append(materialised.get_column(position).is_sorted())
                return ordered(materialised, position)

            monkeypatch.setattr(conditions, 'in_position_order', recording)
            with sps.build(spec, sources) as model:
                indexed = model._built.variables['x'].table.collect()

            assert sps.check(spec).variables['x'].dims == ('a', 'b', 'c'), 'the dimensions sort by name'
            assert indexed[InternalColumn.COL].to_list() == list(range(len(expected))), (
                'column indices must be contiguous and ascending'
            )
            assert list(indexed.select('a', 'b', 'c').iter_rows()) == expected, (
                'row-major over a, b, c, the survivors only'
            )
            assert emitted == [True], (
                'the rows left out of index order, so this layout pays for a sort the others do not'
            )

        @pytest.mark.parametrize(
            ('where', 'reads', 'keys', 'kept'),
            [
                pytest.param(None, (), None, None, id='no-condition'),
                pytest.param(
                    'level > 1 OR level <= 1', ('b',), None, None, id='a-condition-that-keeps-every-coordinate'
                ),
                pytest.param('level > 1', ('b',), ('b',), 2, id='a-condition-on-one-dimension'),
                pytest.param('level > 1', ('a', 'c'), ('a', 'c'), 7, id='a-condition-on-two-apart'),
                pytest.param('level > 1', ('a', 'b', 'c'), ('a', 'b', 'c'), 30, id='a-condition-on-every-dimension'),
            ],
        )
        def test_an_entry_is_present_at_what_its_condition_keeps_of_the_dimensions_it_reads(
            self, where: str | None, reads: tuple[str, ...], keys: tuple[str, ...] | None, kept: int | None
        ):
            """An index table holds its condition's survivors once per coordinate of the dimensions the condition leaves free, so its presence is the survivors alone."""
            spec, sources = _under_a_condition(where, reads)
            with sps.build(spec, sources) as model:
                for held in (model._built.variables['x'], model._built.constraints['c']):
                    if keys is None:
                        assert held.present is None, 'built at every coordinate, so nothing is left to say'
                        continue
                    assert held.present is not None, 'the condition removes coordinates'
                    assert held.present.keys == keys, 'keyed by the dimensions the condition reads, in name order'
                    survivors = held.present.table.collect()
                    assert survivors.height == kept, 'one row for each coordinate the condition keeps'
                    assert survivors.equals(held.table.select(keys).unique(maintain_order=True).collect()), (
                        'the survivors, in the order the index table holds them'
                    )

        @pytest.mark.parametrize(
            ('where', 'read', 'rows'),
            [
                pytest.param(None, {'b'}, 30, id='no-condition-of-its-own'),
                pytest.param('level > 1', {'b'}, 30, id='the-condition-its-variable-has'),
                pytest.param('share > 1', {'a', 'b'}, 20, id='a-condition-on-another-dimension'),
            ],
        )
        def test_a_constraint_its_terms_narrow_is_indexed_over_the_dimensions_they_and_its_condition_read(
            self, where: str | None, read: set[str], rows: int, monkeypatch: pytest.MonkeyPatch
        ):
            """A row whose terms are all absent is not built, and an absent `x` reads only `b`: the rows are the survivors over the dimensions read, once per coordinate of the rest, and the full product is never narrowed."""
            spec, sources = _under_a_condition('level > 1', ('b',))
            spec['parameters']['share'] = {'dims': ['a']}
            sources['share'] = pl.DataFrame({'a': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})
            spec['constraints']['c'] = {'dims': ['a', 'b', 'c'], 'expression': 'x <= 1'} | (
                {'where': where} if where else {}
            )
            narrowed: list[set[str]] = []
            real = conditions.where_present

            def recording(table: pl.LazyFrame, presences: object) -> pl.LazyFrame:
                narrowed.append({'a', 'b', 'c'} & set(table.collect_schema().names()))
                return real(table, presences)

            def index_table() -> pl.DataFrame:
                with sps.build(spec, sources) as model:
                    return model._built.constraints['c'].table.collect()

            monkeypatch.setattr(conditions, 'where_present', recording)
            built = index_table()
            assert narrowed == [read], (
                'the presence narrowed the dimensions it and the condition read, not the product of all'
            )
            assert built.height == rows, 'the survivors over the dimensions read, at each coordinate of the rest'

            monkeypatch.setattr(conditions, '_condition_dims', lambda dims, condition, presences=(): dims)
            assert built.equals(index_table()), 'the index table narrowing the full product gives'

        def test_a_constraint_its_terms_narrow_is_present_at_its_own_rows(self):
            """A row every term of which is absent is not built, which no condition says, so the presence is the rows themselves."""
            spec, sources = _under_a_condition('level > 1', ('b',))
            spec['constraints']['c'] = {'dims': ['a', 'b', 'c'], 'expression': 'x <= 1'}
            with sps.build(spec, sources) as model:
                held = model._built.constraints['c']
                assert held.present is not None, 'the rows where `x` is absent are not built'
                assert held.present.keys == ('a', 'b', 'c'), 'keyed by every dimension of the constraint'
                assert held.present.table.collect().equals(held.table.select('a', 'b', 'c').collect()), 'its own rows'

        def test_a_string_dimension_is_enum_encoded_up_to_the_read_back(self):
            """A string dimension is an ``Enum`` in label order for the whole build, and ``String`` once handed back."""
            cap = pl.DataFrame({'node': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]})
            declared = pl.Enum(['c', 'a', 'b'])

            with sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['c', 'a', 'b'], 'cap': cap}) as model:
                assert model._built.variables['x'].table.collect_schema()['node'] == declared
                primal = model.solve().primal('x')

            assert primal.schema['node'] == pl.String, 'what leaves is what a caller can join against'
            assert primal['node'].to_list() == ['c', 'a', 'b'], 'read-back follows label order, not source order'
            assert primal.join(cap, on='node').height == 3, "the caller's own table is String, and it joins"

        def test_a_condition_that_removes_nothing_indexes_exactly_like_no_condition(self, relational_dispatch_data):
            """A vacuous `where` shifts no solver index, so the two index tables are identical and not merely as long."""
            gens, load = relational_dispatch_data
            gens = gens.assign(p_max=gens['p_max'].where(gens['p_max'] > 0, 1.0))  # the condition leaves nothing absent

            indexed = []
            for where in (None, Mask(ParameterComparison('p_max', '>', 0, ('generator',)))):
                base = relational_dispatch_program()
                program = replace(base, variables={'p': replace(base.variables['p'], where=where)})
                built = build_program(program, relational_dispatch_sources(gens, load))
                indexed.append(built.variables['p'].table.collect().sort(InternalColumn.COL))
            assert indexed[0].equals(indexed[1])

        def test_every_entry_owns_a_contiguous_run_of_solver_indices(self):
            """An entry's share of a solver vector is a slice, so its indices are one contiguous run and the runs tile."""
            spec = {
                'dimensions': {'i': {'dtype': 'int'}, 'j': {'dtype': 'str'}},
                'parameters': {'cap': {'dims': ['i']}},
                'variables': {
                    'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 'cap'}},
                    'y': {'dims': ['i', 'j'], 'bounds': {'lower': 0}},
                    'z': {'dims': ['j'], 'bounds': {'lower': 0}},
                },
                'constraints': {
                    'c1': {'dims': ['i'], 'expression': 'x >= cap'},
                    'c2': {'dims': ['i', 'j'], 'expression': 'y >= 0'},
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(x, over=i)'},
            }
            listed = {'i': [0, 1, 2], 'j': ['a', 'b']}
            with sps.build(spec, listed | {'cap': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}) as model:
                built = model._built
                tables = built.tables
                for names, total, held, index in (
                    (['x', 'y', 'z'], tables.column_count, built.variables, InternalColumn.COL),
                    (['c1', 'c2'], tables.row_count, built.constraints, InternalColumn.ROW),
                ):
                    at = 0
                    for name in names:
                        start, height = held[name].start, held[name].height
                        assert start == at, f'{name} does not start where the previous entry ended'
                        numbered = held[name].table.select(index).collect().to_series()
                        assert sorted(numbered) == list(range(start, start + height)), f'{name} is not a contiguous run'
                        at += height
                    assert at == total, 'the runs do not tile the index'

        @pytest.mark.parametrize(
            ('declared', 'dtype', 'grown'),
            [
                pytest.param({'dtype': 'int'}, pl.Int64, [0, 1], id='a-declared-dtype'),
                pytest.param({}, pl.String, ['a', 'b'], id='the-default-dtype-str'),
            ],
        )
        def test_a_dimension_with_no_labels_keeps_its_declared_dtype(self, declared, dtype, grown):
            """polars infers `Null` from no labels and a `Null` key joins nothing, so an empty dimension keeps its dtype."""
            spec = {
                'dimensions': {'cut': declared},
                'parameters': {'c': {'dims': ['cut']}},
                'variables': {'x': {'dims': ['cut'], 'bounds': {'lower': 0}}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x * c)'},
            }
            empty = pl.DataFrame(schema={'cut': dtype, 'value': pl.Float64})
            with sps.build(spec, {'c': empty} | {'cut': []}) as model:
                assert model._built.tables.column_count == 0

            with sps.build(spec, {'c': pl.DataFrame({'cut': grown, 'value': [1.0, 2.0]})} | {'cut': grown}) as model:
                assert model._built.tables.column_count == 2

    class TestWhatReachesTheSolverAsACoefficient:
        """One cell of the matrix is one coefficient, however many terms wrote to it."""

        @pytest.mark.parametrize(
            ('reads', 'removes'),
            [
                pytest.param((), False, id='no-condition'),
                pytest.param(('a',), False, id='a-condition-that-keeps-every-coordinate'),
                pytest.param(('a',), True, id='a-condition-on-a'),
                pytest.param(('b',), True, id='a-condition-on-b'),
                pytest.param(('c',), True, id='a-condition-on-c'),
                pytest.param(('a', 'b'), True, id='a-condition-on-a-and-b'),
                pytest.param(('a', 'c'), True, id='a-condition-on-a-and-c'),
            ],
        )
        @pytest.mark.parametrize(
            ('dims', 'expression', 'where'),
            [
                pytest.param(['b', 'c'], 'sum(x, over=a) <= 1', None, id='summed-over-the-first'),
                pytest.param(['a', 'c'], 'sum(x, over=b) <= 1', None, id='summed-over-the-middle'),
                pytest.param(['c', 'a'], 'sum(x, over=b) <= 1', None, id='rows-in-another-order'),
                pytest.param(['a', 'b'], 'sum(x, over=c) <= 1', None, id='summed-over-the-last'),
                pytest.param(['b'], 'sum(x, over=[a, c]) <= 1', None, id='summed-over-two'),
                pytest.param(['c'], 'sum(x, over=[a, b]) <= 1', None, id='summed-over-two-next-to-each-other'),
                pytest.param([], 'sum(x) <= 1', None, id='summed-over-every-dimension'),
                pytest.param(['c', 'a', 'b'], 'x <= 1', None, id='not-summed'),
                pytest.param(['b', 'c'], '1 <= sum(x, over=a)', None, id='on-the-right'),
                pytest.param(['b', 'c'], '-sum(x, over=a) >= -1', None, id='negated'),
                pytest.param(['b', 'c'], 'sum(x, over=a) + sum(x, over=a) <= 1', None, id='twice'),
                pytest.param(['b', 'c'], 'sum(x, over=[a, b]) <= cap', None, id='a-term-over-fewer-dimensions'),
                pytest.param(['b', 'c'], 'sum(x, over=a) <= 1', 'open', id='a-condition-on-the-rows'),
                pytest.param(['b', 'c'], 'sum(2 * x, over=a) <= 1', None, id='scaled'),
            ],
        )
        def test_a_computed_constraint_has_the_matrix_joining_and_sorting_give(
            self,
            dims: list[str],
            expression: str,
            where: str | None,
            reads: tuple[str, ...],
            removes: bool,
            monkeypatch: pytest.MonkeyPatch,
        ):
            """Whatever the variable's condition reads, the coefficients computed in the constraint's row order are the ones joining and sorting give."""
            sizes = {'a': 3, 'b': 4, 'c': 5}
            constraint = {'dims': dims, 'expression': expression} | ({'where': where} if where else {})
            spec = {
                'dimensions': {d: {'dtype': 'int'} for d in sizes},
                'parameters': {
                    'open': {'dims': ['b'], 'dtype': 'bool', 'missing': False},
                    'cap': {'dims': ['b']},
                }
                | ({'live': {'dims': list(reads), 'dtype': 'bool', 'missing': False}} if reads else {}),
                'variables': {
                    'x': {'dims': ['c', 'a', 'b'], 'bounds': {'lower': 0}} | ({'where': 'live'} if reads else {})
                },
                'constraints': {'c': constraint},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
            live = [
                dict(zip(reads, k, strict=True)) | {'value': not removes or sum(k) % 3 != 0}
                for k in np.ndindex(*(sizes[d] for d in reads))
            ]
            sources = {d: list(range(n)) for d, n in sizes.items()} | {
                'open': pl.DataFrame({'b': [0, 1, 2, 3], 'value': [True, False, True, True]}),
                'cap': pl.DataFrame({'b': [0, 1, 2, 3], 'value': [1.0, 2.0, 3.0, 4.0]}),
            }
            if reads:
                sources['live'] = pl.DataFrame(live)

            def matrix() -> pl.DataFrame:
                with sps.build(spec, sources) as model:
                    return model._built.tables.matrix

            computed = matrix()
            monkeypatch.setattr(Term, 'signed_variable', property(lambda self: None))
            joined = matrix()

            assert joined.height, 'the constraint placed no coefficient, so the comparison holds nothing'
            assert computed.equals(joined), (
                f'the computed coefficients differ from the joined ones:\n{computed}\n{joined}'
            )

        @pytest.mark.parametrize(
            'reads',
            [
                pytest.param(('a',), id='a-condition-on-the-first'),
                pytest.param(('a', 'c'), id='a-condition-on-two-apart'),
                pytest.param(('a', 'b', 'c'), id='a-condition-on-every-dimension'),
            ],
        )
        def test_a_row_computed_from_its_coordinate_is_the_row_its_index_table_holds(
            self, reads: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
        ):
            """A constraint built at every coordinate computes the row of a linear or a quadratic term, and it is the row a join against the constraint's index table gives."""
            spec, sources = _under_a_condition('level > 1 OR level <= 1', reads)

            def coefficients() -> tuple[pl.DataFrame, pl.DataFrame]:
                with sps.build(spec, sources) as model:
                    assert model._built.constraints['c'].present is None, 'the condition keeps every coordinate'
                    return model._built.tables.matrix, model._built.tables.qmatrix

            computed = coefficients()
            monkeypatch.setattr(conditions.Placement, 'dense', property(lambda self: False))
            joined = coefficients()

            for part, by_coordinate, by_join in zip(('linear', 'quadratic'), computed, joined, strict=True):
                assert by_join.height, f'the constraint placed no {part} coefficient, so the comparison holds nothing'
                assert by_coordinate.equals(by_join), f'the {part} rows computed differ:\n{by_coordinate}\n{by_join}'

        @pytest.mark.parametrize(
            ('reads', 'removes', 'expected'),
            [
                pytest.param((), False, 60, id='no-condition'),
                pytest.param(('b',), False, 60, id='a-condition-on-the-rows-that-keeps-every-coordinate'),
                pytest.param(('a',), True, 40, id='a-condition-on-what-the-sum-removes'),
            ],
        )
        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('sum(x, over=a) <= 1', id='on-the-left'),
                pytest.param('1 >= sum(x, over=a)', id='on-the-right'),
                pytest.param('-sum(x, over=a) >= -1', id='negated'),
                pytest.param('sum(-x, over=a) >= -1', id='negated-under-the-sum'),
            ],
        )
        def test_a_sum_of_a_bare_variable_is_computed_not_joined_and_sorted(
            self, expression: str, reads: tuple[str, ...], removes: bool, expected: int, monkeypatch: pytest.MonkeyPatch
        ):
            """`sum(x, over=a)` on every `(b, c)`, on either side or under a minus, is computed in row order, so it skips the step that joins and sorts terms."""
            sizes = {'a': 3, 'b': 4, 'c': 5}
            spec = {
                'dimensions': {d: {'dtype': 'int'} for d in sizes},
                'parameters': {'live': {'dims': list(reads), 'dtype': 'bool', 'missing': False}} if reads else {},
                'variables': {
                    'x': {'dims': ['c', 'a', 'b'], 'bounds': {'lower': 0}} | ({'where': 'live'} if reads else {})
                },
                'constraints': {'c': {'dims': ['b', 'c'], 'expression': expression}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
            sources = {d: list(range(n)) for d, n in sizes.items()}
            if reads:
                (d,) = reads
                sources['live'] = pl.DataFrame(
                    {d: range(sizes[d]), 'value': [not removes or v != 1 for v in range(sizes[d])]}
                )
            stacked: list[int] = []
            query = Assembly._linear_query

            def recording(self: Assembly, held: conditions.Placement, linear: list) -> pl.LazyFrame | None:
                stacked.append(len(linear))
                return query(self, held, linear)

            monkeypatch.setattr(Assembly, '_linear_query', recording)
            with sps.build(spec, sources) as model:
                assert model._built.tables.matrix.height == expected, 'one coefficient for each column of x'

            assert stacked == [], 'the sum went through the step that joins and sorts terms'

        def test_a_sum_of_a_variable_with_no_column_lists_no_position(self, monkeypatch: pytest.MonkeyPatch):
            """A variable over a dimension with no label has no coefficient, and listing positions over its other dimensions first would hold their whole product in memory (#2339)."""
            spec = {
                'dimensions': {d: {'dtype': 'int'} for d in 'abc'},
                'parameters': {},
                'variables': {'x': {'dims': ['a', 'b', 'c'], 'bounds': {'lower': 0}}},
                'constraints': {'c': {'dims': ['a'], 'expression': 'sum(x, over=[b, c]) <= 1'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
            }
            listed: list[tuple[str, ...]] = []
            grid = Positions.grid

            def recording(self: Positions, order: tuple[str, ...]) -> np.ndarray:
                listed.append(order)
                return grid(self, order)

            monkeypatch.setattr(Positions, 'grid', recording)
            with sps.build(spec, {'a': [0, 1, 2], 'b': [0, 1, 2, 3], 'c': []}) as model:
                assert model._built.constraints['c'].height == 3, 'a row for each `a`, with nothing on it'
                assert model._built.tables.matrix.height == 0, 'x has no column, so no coefficient'

            assert listed == [], 'positions were listed for a variable that has no column'

        def test_an_objective_naming_a_variable_twice_sums_its_coefficients(self):
            """Same argument, one dimension down: the objective is a column vector."""
            spec = {
                'dimensions': {'i': {'dtype': 'int'}},
                'parameters': {'lb': {'dims': ['i']}},
                'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 'lb'}}},
                'constraints': {'c': {'dims': ['i'], 'expression': 'x >= lb'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(4 * x)'},
            }
            with sps.build(spec, {'i': [0], 'lb': pl.DataFrame({'i': [0], 'value': [2.0]})}) as model:
                assert model._built.tables.obj.height == 1
                assert model._built.tables.obj[InternalColumn.COEFFICIENT].to_list() == [5.0], (
                    'one coefficient of 1 + 4 on the column'
                )
                assert model.solve().objective == pytest.approx(10.0), 'x at its lower bound 2, times 5'

        @pytest.mark.parametrize(
            'ends',
            [
                pytest.param(('b0', 'b1'), id='two-lines-with-distinct-endpoints'),
                pytest.param(('b0', 'b0'), id='a-line-that-leaves-and-arrives-at-one-bus'),
            ],
        )
        def test_two_sums_of_one_variable_collide_only_where_the_coordinates_meet(self, ends):
            """`by=to` and `by=from` reach one cell only on a line to itself, where `+f - f` lands twice and collapses."""
            spec, sources = _network(ends)
            with sps.build(spec, sources) as model:
                program = Spec(**spec).program
                built = model._built
                builder = QueryBuilder(Scope(built.attached.program, built.attached, built.variables))
                terms = builder.expression(next(iter(program.constraints.values())).lhs, 'test').linear
                assert len(terms) == 2, 'one term for each sum'

                tables = model._built.tables
                cells = tables.matrix_chunk(0, tables.row_count).select(InternalColumn.ROW, InternalColumn.COL)
                assert cells.height == cells.unique().height, 'a cell reached the sinks twice'

        @pytest.mark.parametrize(
            ('expression', 'expected'),
            [
                pytest.param('sum(p * cost)', {0: 2.0, 1: 3.0}, id='one-term-one-row-per-column'),
                pytest.param('sum(p * cost) + sum(p * cost)', {0: 4.0, 1: 6.0}, id='two-terms-summed-onto-one-column'),
            ],
        )
        def test_the_objective_sums_the_coefficients_that_land_on_one_column(self, expression, expected):
            """`sum(p * cost)` is one row per column; the same twice over is two, summed."""
            base = {
                'dimensions': {'i': {'dtype': 'int'}},
                'parameters': {'cost': {'dims': ['i']}, 'lb': {'dims': ['i']}},
                'variables': {'p': {'dims': ['i'], 'bounds': {'lower': 'lb'}}},
                'constraints': {'c': {'dims': ['i'], 'expression': 'p >= lb'}},
                'objective': {'sense': 'minimize', 'expression': expression},
            }
            sources = {
                'i': pl.DataFrame({'i': [0, 1]}),
                'cost': pl.DataFrame({'i': [0, 1], 'value': [2.0, 3.0]}),
                'lb': pl.DataFrame({'i': [0, 1], 'value': [1.0, 1.0]}),
            }
            assert _objective_table(Spec(**base).program, sources) == (expected, 2), (
                'the objective table and its row count'
            )

        def test_the_objective_aggregate_survives_a_reduction_that_hides_extra_rows(self):
            """`sum(q * price)` with `q` over snapshot alone has a row a generator on one column, and `obj` sums them."""
            spec = {
                'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
                'parameters': {'price': {'dims': ['snapshot', 'generator']}, 'load': {'dims': ['snapshot']}},
                'variables': {'q': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 10}}},
                'constraints': {'floor': {'dims': ['snapshot'], 'expression': 'q >= load'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(q * price)'},
            }
            sources = {
                'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
                'generator': pl.DataFrame({'generator': ['g0', 'g1', 'g2']}),
                'price': pl.DataFrame(
                    {'snapshot': [0, 0, 0, 1, 1, 1], 'generator': ['g0', 'g1', 'g2'] * 2, 'value': [1.0, 2.0, 3.0] * 2}
                ),
                'load': pl.DataFrame({'snapshot': [0, 1], 'value': [5.0, 5.0]}),
            }
            assert _objective_table(Spec(**spec).program, sources) == ({0: 6.0, 1: 6.0}, 2), (
                'one row per column, each carrying the summed price — not three rows of one'
            )

        def test_a_quadratic_row_of_only_zeros_stays_the_infeasibility_it_is(self):
            """`0·x·y >= 10` is as infeasible as `0·x >= 10`, so a row of only zero pairs is still built."""
            spec = {
                'dimensions': {'i': {'dtype': 'int'}},
                'parameters': {'a': {'dims': ['i']}},
                'variables': {
                    'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
                    'y': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
                },
                'constraints': {'c': {'dims': ['i'], 'expression': 'a * x * y >= 10'}},
                'objective': {'sense': 'minimize', 'expression': 'x + y'},
            }
            a = pl.DataFrame({'i': [0, 1], 'value': [1.0, 0.0]})
            with sps.build(spec, {'i': [0, 1], 'a': a}) as model:
                tables = model._built.tables
                assert tables.row_count == 2, 'the all-zero quadratic row was dropped instead of kept'
                assert tables.qmatrix.height == 1, 'the zero pair reached the quadratic matrix'

        def test_a_zero_objective_coefficient_is_not_handed_to_the_solver(self):
            """A cost of zero and no cost at all are the same instruction."""
            a = _spelled_zeros([[1.0, 1.0]])
            spec = override(SPELLED_ZEROS_SPEC, objective={'sense': 'minimize', 'expression': 'sum(x * cost)'})
            spec['parameters'] = {**spec['parameters'], 'cost': {'dims': ['j'], 'missing': 0}}
            cost = pl.DataFrame({'j': [0, 1], 'value': [0.0, 5.0]})
            with sps.build(spec, {'i': [0], 'j': [0, 1], 'a': a, 'cost': cost}) as model:
                tables = model._built.tables
                assert tables.obj.height == 1, 'the zero-cost column reached the objective table'
                assert list(tables.obj[InternalColumn.COEFFICIENT]) == [5.0], (
                    'only the non-zero cost reaches the objective'
                )

    class TestThePositionalHandoff:
        """The sink is handed positions, not an index column, and position is the whole contract."""

        def test_infinite_bounds_survive_the_handoff(self, relational_dispatch_data):
            """An absent upper bound must reach HiGHS as infinity, not as a number (#2377)."""
            gens, load = relational_dispatch_data
            base = relational_dispatch_program()
            unbounded = replace(base, variables={'p': replace(base.variables['p'], upper=None)})
            built = build_program(unbounded, relational_dispatch_sources(gens, load))
            assert built.tables.cols[InternalColumn.UB].is_infinite().all()
            assert solve_built(built).is_ok

        def test_a_solution_is_read_back_in_index_order_without_sorting_for_it(self):
            """An ``arange`` for a solver vector reads back ascending, and the plan that reads it holds no sort."""
            spec = {
                'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
                'parameters': {'cap': {'dims': ['g']}, 'load': {'dims': ['t']}},
                'variables': {'p': {'dims': ['t', 'g'], 'where': 'cap > 0', 'bounds': {'lower': 0, 'upper': 'cap'}}},
                'constraints': {'meet': {'dims': ['t'], 'where': 'load > 0', 'expression': 'sum(p, over=g) >= load'}},
                'objective': {'sense': 'minimize', 'expression': 'sum(sum(p, over=g), over=t)'},
            }
            sources = {
                't': [0, 1, 2, 3],
                'g': ['a', 'b', 'c'],
                'cap': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [5.0, 0.0, 7.0]}),
                'load': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 0.0, 2.0, 3.0]}),
            }
            with sps.build(spec, sources) as model:
                primal = pl.Series('value', np.arange(model._built.tables.column_count, dtype=np.float64))
                dual = pl.Series('value', np.arange(model._built.tables.row_count, dtype=np.float64))
                primals = readback._per_entry(model._built, 'variables', primal)
                duals = readback._per_entry(model._built, 'constraints', dual)
                assert 'SORT' not in primals['p'].explain(optimized=False), (
                    'assigning the solver indices already ordered this'
                )
                assert primals['p'].collect()['value'].to_list() == list(range(len(primal))), (
                    'primal not in index order'
                )
                assert duals['meet'].collect()['value'].to_list() == list(range(len(dual))), 'dual not in index order'

        @pytest.mark.parametrize('solver_name', sorted(SOLVERS))
        def test_a_solver_hands_back_a_vector_and_not_an_index(self, solver_name):
            """A solution is positional, so a sink's answer is a `value` series spanning the model, with no index."""
            with sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model:
                assert model.solve(solver_name=solver_name).is_ok
                assert model._solver is not None, 'a solve leaves the solver holding the model'
                tables = model._built.tables
                answer = model._solver.run(tables)
                for values, count in ((answer.primal, tables.column_count), (answer.dual, tables.row_count)):
                    assert isinstance(values, pl.Series), 'a table here is an index column nothing reads'
                    assert values.name == 'value'
                    assert len(values) == count, 'the read-back slices it positionally, so it spans the model'

        def test_row_chunks_are_bounded_by_nonzeros_not_by_rows(self):
            """A chunk is sized in coefficients, which rows of 50 generators a snapshot tell apart from a size in rows."""
            n_g, n_s = 50, 4
            gens = pd.DataFrame(
                {
                    'generator': [f'g{i}' for i in range(n_g)],
                    'p_max': np.full(n_g, 10.0),
                    'cost': np.arange(1.0, n_g + 1.0),
                }
            )
            load = pd.DataFrame({'snapshot': np.arange(n_s), 'value': np.full(n_s, 100.0)})

            built = build_program(relational_dispatch_program(), relational_dispatch_sources(gens, load))
            tables = built.tables
            assert tables.matrix.height == n_g * n_s

            def widest(ranges):
                return max(int(tables.row_starts[hi] - tables.row_starts[lo]) for lo, hi in ranges)

            budget = 100
            assert widest(ranges(tables.row_count, budget, tables.matrix.height / tables.row_count)) <= budget

            assert widest(ranges(tables.row_count, budget, 1.0)) == n_g * n_s, (
                'the same budget spent as if a row cost one element puts every coefficient in one chunk'
            )

        @pytest.mark.parametrize(
            ('total', 'budget', 'width'),
            [(0, 100, 1.0), (1, 100, 1.0), (10, 3, 1.0), (10, 100, 1.0), (10, 3, 7.0), (10, 3, 0.25), (10, 1, 1e9)],
        )
        def test_chunk_ranges_are_contiguous_gapless_and_cover_everything(self, total, budget, width):
            """``addCols`` and ``addRows`` append, so the ranges are ordered, consecutive and gapless at every size."""
            got = list(ranges(total, budget, width))

            assert all(lo < hi for lo, hi in got), 'an empty range means a wasted pass'
            assert [lo for lo, _ in got] == sorted(lo for lo, _ in got), 'ranges must ascend'
            assert [i for lo, hi in got for i in range(lo, hi)] == list(range(total)), 'gap, overlap, or short'
            if total:
                widest = max(hi - lo for lo, hi in got)
                assert widest * max(1.0, width) <= max(budget, max(1.0, width)), 'a chunk exceeded the budget'

        def test_dense_columns_does_not_edit_the_model_it_projects(self):
            """Two solvers spell infinity differently, and replacing one in place would hand the second the first's."""
            with sps.build(RHS_SPEC, {'i': [0, 1], 'rhs': pl.DataFrame({'i': [0, 1], 'value': [1.0, 2.0]})}) as model:
                tables = model._built.tables
                first = tables.dense_columns(1e30).lb
                ub_after_first = tables.cols[InternalColumn.UB].to_list()

                second_ub = tables.dense_columns(1e100).ub

                assert ub_after_first == tables.cols[InternalColumn.UB].to_list(), 'the projection edited the model'
                assert all(v == float('inf') for v in tables.cols[InternalColumn.UB].to_list()), (
                    'the table lost its infinities'
                )
                assert list(second_ub) == [1e100, 1e100], "the second solver got the first solver's infinity"
                assert list(first) == [0.0, 0.0], "the first solver's lower bounds are the zeros the model holds"

        @pytest.mark.parametrize('where', [None, 'cap > 0'])
        def test_cols_is_positional_so_a_row_index_is_its_solver_column(self, where):
            """Every row of `cols` sits at its own column index, with a `where` or without, over two dimensions."""
            caps = [
                {'i': i, 'j': j, 'value': 0.0 if where and (i, j) == (1, 'b') else float(10 * i + ord(j))}
                for i in range(4)
                for j in ('a', 'b', 'c')
            ]
            spec = override(POSITIONAL_COLS_SPEC, **{'variables.x.where': where}) if where else POSITIONAL_COLS_SPEC

            with sps.build(spec, {'i': list(range(4)), 'j': ['a', 'b', 'c'], 'cap': pl.DataFrame(caps)}) as model:
                tables = model._built.tables
                assert InternalColumn.COL not in tables.cols.columns, 'cols carries an index it does not need'
                assert tables.cols.height == tables.column_count

                indexed = model._built.variables['x'].table.collect().sort(InternalColumn.COL)
                raw = pl.DataFrame(caps).with_columns(pl.col('j').cast(indexed['j'].dtype))
                expected = indexed.join(raw, on=['i', 'j'], how='left')['value'].to_list()
                assert tables.cols[InternalColumn.UB].to_list() == expected, 'a bound is attached to the wrong column'

        def test_a_bound_dense_over_the_product_is_attached_by_position_not_joined(self, monkeypatch):
            """`avail` spans `p`'s dimensions with a row a coordinate, so it is attached in index order; linopy agrees."""
            data = FLAT_LABELS | {
                'avail': pd.Series({'a': 1.0, 'b': 2.0, 'c': 3.0}),
                'cost': pd.Series({'a': 1.0, 'b': 1.0, 'c': 1.0}),
            }

            assert _aligned_for(FLAT_SPEC, data, monkeypatch) == {'avail': True}, (
                'a bound dense over the product is attached by position'
            )
            with differential(FLAT_SPEC, data, lp=True) as run:
                assert run.result.objective == pytest.approx(1 + 2 + 3, rel=RTOL), (
                    'every p at its own upper bound; the cap of 100 never binds'
                )

        def test_the_positional_attach_sorts_rather_than_trusting_the_source_order(self, monkeypatch):
            """The same numbers arriving shuffled give the same model, because the attach sorts by label position."""
            shuffled = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND, 'cost': FLAT_COST}
            assert _aligned_for(DENSE_BOUND_SPEC, shuffled, monkeypatch) == {'avail': True}, (
                'shuffled rows are sorted, then attached by position'
            )

            with sps.solve(DENSE_BOUND_SPEC, shuffled) as result:
                assert result.objective == pytest.approx(1 + 2 + 3 + 4 + 5 + 6, rel=RTOL), (
                    'every p at its own upper bound'
                )
                got = result.primal('p').sort('t', 'n')['value'].to_list()
                assert got == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 'each coordinate got its own bound'

        def test_a_condition_or_a_sparse_bound_keeps_the_join(self, monkeypatch):
            """A `where` or a missing row leaves the two sides no longer row for row, so the density check declines."""
            masked = override(DENSE_BOUND_SPEC, **{'variables.p.where': 't > 0'})
            shuffled = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND, 'cost': FLAT_COST}
            assert _aligned_for(masked, shuffled, monkeypatch) == {'avail': False}, 'a `where` keeps the join'

            holey = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND.head(5), 'cost': FLAT_COST}
            sparse = override(DENSE_BOUND_SPEC, **{'parameters.avail.missing': 'absent'})
            assert _aligned_for(sparse, holey, monkeypatch) == {'avail': False}, 'a missing row keeps the join'

        def test_a_scalar_bound_is_read_by_position(self, monkeypatch):
            """A variable over no dimensions has one row, and a parameter over none one value, so the two line up."""
            spec = {
                'parameters': {'cap': {'dims': []}},
                'variables': {'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 'cap'}}},
                'objective': {'sense': 'maximize', 'expression': 'x'},
            }
            assert _aligned_for(spec, {'cap': 7.5}, monkeypatch) == {'cap': True}, (
                'the scalar bound is read by position'
            )
            with sps.solve(spec, {'cap': 7.5}) as result:
                assert result.objective == pytest.approx(7.5, rel=RTOL), 'x sits at its bound'

    class TestAttachingAnIndexToADimension:
        """By name where there is one, by position otherwise."""

        @pytest.mark.parametrize(
            'largest',
            [
                pytest.param(2**20, id='the keys fit one integer'),
                pytest.param(2**31 - 1, id='three keys overflow one integer'),
            ],
        )
        def test_a_share_sorts_into_key_order_whether_or_not_its_keys_fit_one_integer(self, largest: int) -> None:
            """Three solver indices near 2^31 have no common base under 2^63, so that share sorts on its columns."""
            rng = np.random.default_rng(0)
            share = pl.DataFrame(
                {
                    key: rng.integers(0, largest, 1_000)
                    for key in (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
                }
                | {InternalColumn.COEFFICIENT: rng.random(1_000)}
            )
            keys = (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL)
            ordered = _sorted_query(share.lazy(), keys, tuple(share.get_column(k).max() + 1 for k in keys)).collect()
            assert ordered.equals(share.sort(*keys)), 'the share comes back in (row, col_l, col_r) order'

    class TestCollapsingAShare:
        @pytest.mark.parametrize(
            ('stacked', 'keys'),
            [
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(0, 1), (0, 2), (1, 0)], [1.0, 2.0, 3.0]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='in order',
                ),
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(1, 0), (0, 2), (0, 1)], [3.0, 2.0, 1.0]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='out of order',
                ),
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(0, 1), (0, 1), (1, 0)], [1.0, 2.0, 3.0]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='a repeat in order',
                ),
                pytest.param(
                    _share(
                        (InternalColumn.ROW, InternalColumn.COL),
                        [(1, 0), (0, 1), (1, 0), (0, 1), (1, 0)],
                        [1.0, 2.0, 4.0, 8.0, 16.0],
                    ),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='repeats out of order, one three times',
                ),
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(0, 1), (2, 0), (0, 1)], [1.5, 2.0, -1.5]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='a pair that cancels',
                ),
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(2, 0), (0, 1), (1, 1)], [1.0, 0.0, 2.0]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='a zero before any sum',
                ),
                pytest.param(
                    _share((InternalColumn.ROW, InternalColumn.COL), [(0, 0), (0, 0)], [1.0, -1.0]),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='every cell cancels',
                ),
                pytest.param(
                    _random_share((InternalColumn.ROW, InternalColumn.COL), 2_000, 30, seed=0),
                    (InternalColumn.ROW, InternalColumn.COL),
                    id='a shuffled stack of repeats',
                ),
                pytest.param(
                    _random_share(
                        (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL), 2_000, 10, seed=1
                    ),
                    (InternalColumn.ROW, InternalColumn.SMALLER_COL, InternalColumn.LARGER_COL),
                    id='a shuffled quadratic stack of repeats',
                ),
            ],
        )
        def test_a_share_collapses_to_what_a_sort_and_a_group_by_give(
            self, stacked: pl.DataFrame, keys: tuple[str, ...]
        ) -> None:
            """The share's query sorts it and the collapse sums the runs that order lays side by side, so together they match a group-by.

            The magnitude range is read off the facts unless a sum made new coefficients, and either way it is the collapsed share's (#2369).
            """
            nonzero = pl.col(InternalColumn.COEFFICIENT) != 0
            summed = stacked.filter(nonzero).group_by(*keys).agg(pl.col(InternalColumn.COEFFICIENT).sum()).sort(*keys)
            expected = summed.filter(nonzero)

            sizes = tuple(stacked.get_column(k).max() + 1 for k in keys)
            ordered = _sorted_query(stacked.lazy(), keys, sizes).collect()
            collapsed = _collapsed(ordered, _share_facts(ordered, keys).collect(), keys, (), 'a share')

            assert collapsed.table.equals(expected), (
                'each cell once, in key order, at the sum of its coefficients, and no zero'
            )
            assert collapsed.magnitude_range == _magnitude_range(expected, InternalColumn.COEFFICIENT), (
                'the range the facts or the sum give is the range of the collapsed share'
            )

        def test_objective_terms_that_cancel_on_a_column_leave_no_coefficient(self):
            """`a` and `b` are equal at two coordinates, so `x` sums to zero there and holds no row of the objective."""
            i = [0, 1, 2]
            spec = {
                'dimensions': {'i': {'dtype': 'int'}},
                'parameters': {'a': {'dims': ['i']}, 'b': {'dims': ['i']}},
                'variables': {
                    'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}},
                    'y': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}},
                },
                'objective': {'sense': 'minimize', 'expression': 'sum(a * x) - sum(b * x) + sum(y)'},
            }
            sources = {
                'i': i,
                'a': pl.DataFrame({'i': i, 'value': [2.0, 3.0, 4.0]}),
                'b': pl.DataFrame({'i': i, 'value': [2.0, 3.0, 1.0]}),
            }
            with sps.build(spec, sources) as model:
                objective = model._built.tables.obj
            assert sorted(objective.rows()) == [(2, 3.0), (3, 1.0), (4, 1.0), (5, 1.0)], (
                '`x` at i=2 costs 4 - 1 and each `y` costs 1; `x` at i=0 and i=1 has no row'
            )
