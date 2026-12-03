"""The relational lane as such: matrix assembly, solver indices and the solver handoff, read off what a build holds.

What attaching refuses and takes, and where the lanes differ by design, are in ``frozen/relational.yaml``.
"""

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
    Dimension,
    Expression,
    Join,
    JoinColumns,
    Mask,
    Multiply,
    Negate,
    Objective,
    Parameter,
    ParameterComparison,
    ParameterReference,
    Program,
    Relation,
    Sum,
    Variable,
    VariableReference,
)
from mathspec.spec import Spec

import specsolve as sps
from specsolve._engine import readback
from specsolve._engine.assembly import _sorted
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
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
    solve_built,
    solve_written_file,
)
from tests.differential import RTOL, differential
from tests.oracle import linopy, pd, transport_linopy_objective, xr

# ---------------------------------------------------------------------------
# model 1: dispatch (the spec example)
# ---------------------------------------------------------------------------


@pytest.fixture
def dispatch_data():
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


def dispatch_program() -> Program:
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
        objective=Objective('minimize', _total_cost()),
        dimensions={'snapshot': Dimension(dtype='int', ordered=True), 'generator': Dimension()},
    )


def dispatch_sources(gens: pd.DataFrame, load: pd.DataFrame) -> dict:
    return {
        'p_max': gens[['generator', 'p_max']].rename(columns={'p_max': 'value'}),
        'cost': gens[['generator', 'cost']].rename(columns={'cost': 'value'}),
        'load': load,
        'snapshot': load[['snapshot']],
        'generator': gens[['generator']],
    }


#: The smallest model with a parameter on the constant side: `x >= rhs` over
#: two coordinates, `x` minimized and unbounded above.
RHS_SPEC = {
    'dimensions': {'i': {'dtype': 'int'}},
    'parameters': {'rhs': {'dims': ['i']}},
    'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0}}},  # no upper: +inf
    'constraints': {'c': {'dims': ['i'], 'expression': 'x >= rhs'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=i)'},
}


#: The smallest string-dimension model: `x` bounded by `cap` over `node`, forced to it by `k`, minimized.
NODE_CAP_SPEC = {
    'dimensions': {'node': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['node']}},
    'variables': {'x': {'dims': ['node'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'k': {'dims': ['node'], 'expression': 'x >= cap'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=node)'},
}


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


def _total_cost() -> Sum:
    """``sum(p * cost, over=[generator, snapshot])``, the objective both programs here minimize."""
    p = VariableReference('p', dims=('generator', 'snapshot'))
    product = Multiply(p, ParameterReference('cost', dims=('generator',)), dims=p.dims)
    return Sum(product, over=(Axis('generator'), Axis('snapshot')), dims=())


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
        objective=Objective('minimize', _total_cost()),
        dimensions={
            'snapshot': Dimension(dtype='int', ordered=True),
            'bus': Dimension(),
            'generator': Dimension(),
            'line': Dimension(),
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


class TestTwoModelsRoundTrip:
    """Two whole models reach one objective built into ``highs``, into an LP file HiGHS re-reads, and by linopy."""

    def test_dispatch_roundtrip(self, dispatch_data, tmp_path):
        """Solver and LP file agree with the linopy oracle, down to the dispatch."""
        gens, load = dispatch_data
        oracle = dispatch_linopy_objective(gens, load)

        built = build_program(dispatch_program(), dispatch_sources(gens, load))

        result = solve_built(built)
        assert result.is_ok
        assert result.objective == pytest.approx(oracle, rel=RTOL)

        lp = tmp_path / 'dispatch.lp'
        WRITERS['.lp'].write(built.tables, lp)
        assert solve_written_file(lp) == pytest.approx(oracle, rel=RTOL)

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
        assert result.objective == pytest.approx(oracle, rel=RTOL)

        lp = tmp_path / 'transport.lp'
        WRITERS['.lp'].write(built.tables, lp)
        assert solve_written_file(lp) == pytest.approx(oracle, rel=RTOL)

        primal_f = result.to_pandas('f')
        caps = lines.set_index('line')['cap']
        limits = primal_f['line'].map(caps)
        assert (primal_f['value'].abs() <= limits + 1e-6).all()


class TestWhatBindRefusesAndWhatItTakes:
    """Settled at attach, before a solver is opened, where the only inputs are the model and the shape of the data."""

    def test_missing_source_rejected(self, dispatch_data):
        gens, load = dispatch_data
        sources = dispatch_sources(gens, load)
        del sources['cost']
        with pytest.raises(DataError, match="no data provided for parameter 'cost'"):
            tidy_sources(dispatch_program(), sources)

    def test_an_awkward_path_is_a_value_not_syntax(self, tmp_path):
        """A quote in a directory name is as dull as one in a label, to a parquet source, the LP writer and archive."""
        odd = tmp_path / "o'brien"
        odd.mkdir()
        pl.DataFrame({'snapshot': [0, 1], 'value': [1.0, 2.0]}).write_parquet(odd / 'load.parquet')
        pl.DataFrame({'snapshot': [0, 1]}).write_parquet(odd / 'labels.parquet')

        spec = {
            'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
            'parameters': {'load': {'dims': ['snapshot']}},
            'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
            'constraints': {'meet': {'dims': ['snapshot'], 'expression': 'p >= load'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p, over=snapshot)'},
        }
        sources = {'load': str(odd / 'load.parquet'), 'snapshot': str(odd / 'labels.parquet')}

        sps.write(spec, sources, odd / 'model.lp')
        result = sps.solve(spec, sources, archive=odd / 'solution')
        assert result.objective == pytest.approx(3.0)
        assert (odd / 'solution' / 'answer' / 'primal' / 'p.parquet').exists()

    def test_a_dictionary_encoded_source_column_binds_like_a_plain_one(self):
        """A `Categorical` dimension column is a source encoding, re-encoded at attach into the dimension's own."""
        encoded = pl.DataFrame({'node': ['a', 'b'], 'value': [3.0, 4.0]}).with_columns(
            pl.col('node').cast(pl.Categorical)
        )
        plain = pl.DataFrame({'node': ['a', 'b'], 'value': [3.0, 4.0]})

        with sps.build(NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': encoded}) as model:
            from_encoded = model.solve().objective
        with sps.build(NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': plain}) as model:
            from_plain = model.solve().objective

        assert from_encoded == pytest.approx(7.0)
        assert from_encoded == pytest.approx(from_plain), 'the encoding changed the model'


class TestTheIndexSpace:
    """Which rows exist, and in what order, is decided by the entry and never by the data."""

    def test_a_narrowed_variable_is_indexed_row_major_over_its_dimensions_sorted_by_name(self):
        """Column indices are contiguous over what the condition leaves, row-major over the dimensions in name order."""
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
            {'node': n, 'tech': t, 'value': 0.0 if (n, t) in {('a', 'gas'), ('c', 'coal'), ('b', 'hydro')} else 10.0}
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

        assert indexed[COL].to_list() == list(range(len(expected))), 'column indices must be contiguous and ascending'
        assert list(indexed.select('snapshot', 'node', 'tech').iter_rows()) == expected, (
            'row-major over node, snapshot, tech, the dimensions sorted by name'
        )

    def test_a_string_dimension_is_enum_encoded_up_to_the_read_back(self):
        """A string dimension is an ``Enum`` in label order for the whole build, and ``String`` once handed back."""
        cap = pl.DataFrame({'node': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]})
        declared = pl.Enum(['c', 'a', 'b'])

        with sps.build(NODE_CAP_SPEC, {'node': ['c', 'a', 'b'], 'cap': cap}) as model:
            assert model._built.variables['x'].table.collect_schema()['node'] == declared
            primal = model.solve().primal('x')

        assert primal.schema['node'] == pl.String, 'what leaves is what a caller can join against'
        assert primal['node'].to_list() == ['c', 'a', 'b'], 'read-back follows label order, not source order'
        assert primal.join(cap, on='node').height == 3, "the caller's own table is String, and it joins"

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
            assert x[label] == pytest.approx(bound), f'x at t={label} is held by the cap of t={label}, no other'

    def test_a_condition_that_removes_nothing_indexes_exactly_like_no_condition(self, dispatch_data):
        """A vacuous `where` shifts no solver index, so the two index tables are identical and not merely as long."""
        gens, load = dispatch_data
        gens = gens.assign(p_max=gens['p_max'].where(gens['p_max'] > 0, 1.0))  # the condition leaves nothing absent

        indexed = []
        for where in (None, Mask(ParameterComparison('p_max', '>', 0, ('generator',)))):
            base = dispatch_program()
            program = replace(base, variables={'p': replace(base.variables['p'], where=where)})
            built = build_program(program, dispatch_sources(gens, load))
            indexed.append(built.variables['p'].table.collect().sort(COL))
        assert indexed[0].equals(indexed[1])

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
        }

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
                (['x', 'y', 'z'], tables.column_count, built.variables, COL),
                (['c1', 'c2'], tables.row_count, built.constraints, ROW),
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

    def test_two_solutions_over_different_members_concatenate(self):
        """An `Enum` column will not concatenate against other categories, and a sweep joins slices of other labels."""
        tables = []
        for members in (['a', 'b'], ['a', 'c']):
            cap = pl.DataFrame({'node': members, 'value': [1.0, 2.0]})
            with sps.build(NODE_CAP_SPEC, {'node': pl.DataFrame({'node': members}), 'cap': cap}) as model:
                tables.append(model.solve().primal('x'))

        assert pl.concat(tables).height == 4


def _objective_table(program, sources):
    """`obj` as `{col: coeff}`, plus whether the aggregate was skipped."""
    built = build_program(program, sources)
    obj = built.tables.obj
    return dict(zip(obj[COL].to_list(), obj[COEFF].to_list(), strict=True)), obj.height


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


class TestWhatReachesTheSolverAsACoefficient:
    """One cell of the matrix is one coefficient, however many terms wrote to it."""

    def test_a_variable_appearing_twice_in_a_row_is_summed_not_duplicated(self):
        """`x + 2 * x` is two terms on one solver column, so the row holds one coefficient of 3 for it."""
        spec = override(RHS_SPEC, **{'constraints.c.expression': 'x + 2 * x >= rhs'})
        sources = {'i': [0, 1], 'rhs': pl.DataFrame({'i': [0, 1], 'value': [6.0, 9.0]})}
        with sps.build(spec, sources) as model:
            matrix = model._built.tables.matrix
            assert matrix.height == 2, 'one coefficient per row, not one per term'
            assert sorted(matrix[COEFF].to_list()) == [3.0, 3.0]
            result = model.solve()
        assert result.objective == pytest.approx(5.0), '6/3 + 9/3'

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
            assert model._built.tables.obj[COEFF].to_list() == [5.0]
            assert model.solve().objective == pytest.approx(10.0)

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
            assert set(matrix[COEFF].to_list()) == {coeff}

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
            builder = QueryBuilder(Scope(built.program, built.attached, built.variables))
            terms = builder.expression(next(iter(program.constraints.values())).lhs, 'test').linear
            assert len(terms) == 2

            tables = model._built.tables
            cells = tables.matrix_chunk(0, tables.row_count).select(ROW, COL)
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
        assert _objective_table(Spec(**base).program, sources) == (expected, 2)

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

    def test_a_coefficient_of_zero_is_not_handed_to_the_solver(self):
        """Absence and a spelled-out zero say the same thing, so neither builds a term."""
        a = _spelled_zeros([[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 0.0, 0.0]])
        with sps.build(SPELLED_ZEROS_SPEC, SPELLED_ZEROS_LABELS | {'a': a}) as model:
            tables = model._built.tables
            assert tables.matrix.height == 3, 'the five zero coefficients reached the matrix'
            assert list(tables.matrix[COEFF]) == [1.0, 2.0, 3.0], 'the surviving coefficients are the nonzero ones'

    def test_a_row_of_only_zeros_stays_the_infeasibility_it_is(self):
        """Zeros are pruned after termless rows are dropped, so `0 >= 10` stays a row and the model infeasible."""
        a = _spelled_zeros([[1.0, 1.0], [0.0, 0.0]])
        with sps.build(SPELLED_ZEROS_SPEC, {'i': [0, 1], 'j': [0, 1], 'a': a}) as model:
            tables = model._built.tables
            assert tables.row_count == 2, 'the all-zero row was dropped instead of kept'
            assert list(np.diff(tables.row_starts)) == [2, 0], 'the all-zero row should own no coefficients'
            assert model.solve().termination_condition == 'infeasible', 'a row asserting 0 >= 10 came back feasible'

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
            assert list(tables.obj[COEFF]) == [5.0]

    def test_infinite_bounds_survive_the_handoff(self, dispatch_data):
        """An absent upper bound must reach HiGHS as infinity, not as a number."""
        gens, load = dispatch_data
        base = dispatch_program()
        unbounded = replace(base, variables={'p': replace(base.variables['p'], upper=None)})
        built = build_program(unbounded, dispatch_sources(gens, load))
        assert built.tables.cols['ub'].is_infinite().all()
        assert solve_built(built).is_ok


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
#: is positional rather than a join (`QueryBuilder._aligned_bound`).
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
    """Which bound parameters took the positional path building *spec*."""
    from specsolve._engine import queries as queries_module

    real = queries_module.QueryBuilder._aligned_bound
    seen = {}

    def spy(self, table, param, v, alias):
        out = real(self, table, param, v, alias)
        seen[param] = out is not None
        return out

    monkeypatch.setattr(queries_module.QueryBuilder, '_aligned_bound', spy)
    # the decision is recorded while the plan is built, before it runs
    with contextlib.suppress(SpecsolveError):
        sps.build(spec, data).close()
    return seen


#: One dimension, so the linopy lane can take it: the linopy loader wants a
#: `pd.Series` for a 1-D parameter and refuses a polars table for a 2-D one.
FLAT_SPEC = {
    'dimensions': {'n': {'dtype': 'str'}},
    'parameters': {'avail': {'dims': ['n']}, 'cost': {'dims': ['n']}},
    'variables': {'p': {'dims': ['n'], 'bounds': {'lower': 0, 'upper': 'avail'}}},
    'constraints': {'cap': {'dims': [], 'expression': 'sum(p, over=n) <= 100'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p * cost)'},
}


class TestThePositionalHandoff:
    """The sink is handed positions, not an index column, and position is the whole contract."""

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
            primals, duals, _ = readback.read_back(model._built, primal, dual, None)
            assert 'SORT' not in primals['p'].explain(optimized=False), (
                'assigning the solver indices already ordered this'
            )
            assert primals['p'].collect()['value'].to_list() == list(range(len(primal))), 'primal not in index order'
            assert duals['meet'].collect()['value'].to_list() == list(range(len(dual))), 'dual not in index order'

    @pytest.mark.parametrize('length', [2, 5], ids=['short', 'long'])
    def test_a_solver_vector_that_does_not_span_the_model_is_refused(self, monkeypatch, length):
        """A short or a long vector is another model's answer, refused by the base's `run` for whichever sink."""

        class Crooked(Highs):
            def _primal(self):
                return pl.Series('value', [*super()._primal(), *([0.0] * length)]).head(length)

        monkeypatch.setitem(SOLVERS, 'highs', Crooked)
        with (
            sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model,
            pytest.raises(SpecsolveError, match=f'returned {length} primal values for a model with 3'),
        ):
            model.solve()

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

        built = build_program(dispatch_program(), dispatch_sources(gens, load))
        tables = built.tables
        assert tables.matrix.height == n_g * n_s

        def widest(ranges):
            return max(int(tables.row_starts[hi] - tables.row_starts[lo]) for lo, hi in ranges)

        budget = 100
        assert widest(tables._spans(budget)) <= budget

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
            ub_after_first = tables.cols['ub'].to_list()

            second_ub = tables.dense_columns(1e100).ub

            assert ub_after_first == tables.cols['ub'].to_list(), 'the projection edited the model'
            assert all(v == float('inf') for v in tables.cols['ub'].to_list()), 'the table lost its infinities'
            assert list(second_ub) == [1e100, 1e100], "the second solver got the first solver's infinity"
            assert list(first) == [0.0, 0.0]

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
            assert COL not in tables.cols.columns, 'cols carries an index it does not need'
            assert tables.cols.height == tables.column_count

            indexed = model._built.variables['x'].table.collect().sort(COL)
            raw = pl.DataFrame(caps).with_columns(pl.col('j').cast(indexed['j'].dtype))
            expected = indexed.join(raw, on=['i', 'j'], how='left')['value'].to_list()
            assert tables.cols['ub'].to_list() == expected, 'a bound is attached to the wrong column'

    def test_a_bound_dense_over_the_product_is_attached_by_position_not_joined(self, monkeypatch):
        """`avail` spans `p`'s dimensions with a row a coordinate, so it is attached in index order; linopy agrees."""
        data = FLAT_LABELS | {
            'avail': pd.Series({'a': 1.0, 'b': 2.0, 'c': 3.0}),
            'cost': pd.Series({'a': 1.0, 'b': 1.0, 'c': 1.0}),
        }

        assert _aligned_for(FLAT_SPEC, data, monkeypatch) == {'avail': True}
        with differential(FLAT_SPEC, data, lp=True) as run:
            assert run.result.objective == pytest.approx(1 + 2 + 3, rel=RTOL), (
                'every p at its own upper bound; the cap of 100 never binds'
            )

    def test_the_positional_attach_sorts_rather_than_trusting_the_source_order(self, monkeypatch):
        """The same numbers arriving shuffled give the same model, because the attach sorts by label position."""
        shuffled = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND, 'cost': FLAT_COST}
        assert _aligned_for(DENSE_BOUND_SPEC, shuffled, monkeypatch) == {'avail': True}

        with sps.solve(DENSE_BOUND_SPEC, shuffled) as result:
            assert result.objective == pytest.approx(1 + 2 + 3 + 4 + 5 + 6, rel=RTOL)
            got = result.primal('p').sort('t', 'n')['value'].to_list()
            assert got == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 'each coordinate got its own bound'

    def test_a_condition_or_a_sparse_bound_keeps_the_join(self, monkeypatch):
        """A `where` or a missing row leaves the two sides no longer row for row, so the density check declines."""
        masked = override(DENSE_BOUND_SPEC, **{'variables.p.where': 't > 0'})
        shuffled = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND, 'cost': FLAT_COST}
        assert _aligned_for(masked, shuffled, monkeypatch) == {'avail': False}

        holey = DENSE_BOUND_LABELS | {'avail': SHUFFLED_BOUND.head(5), 'cost': FLAT_COST}
        sparse = override(DENSE_BOUND_SPEC, **{'parameters.avail.missing': 'absent'})
        assert _aligned_for(sparse, holey, monkeypatch) == {'avail': False}


#: A constant term beside a linear one, under each operator that acts along a dimension the
#: constant does not carry. `check` accepts every one, compiling passes it,
#: and the linopy lane builds and solves it — so the file is in the language and only this
#: lane is short (#1137).
CONSTANT_BESIDE_A_TERM = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'k': {'dims': ['t']}, 'd': {'dims': []}, 'load': {'dims': []}},
    'variables': {'x': {'dims': ['t'], 'where': 't != 2', 'bounds': {'lower': 0}}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=t)'},
}

#: Every operator that acts along a dimension the constant does not carry.
REFUSAL_CASES = [
    pytest.param('sum(x * k + d, over=t) >= load', id='sum-over'),
    pytest.param('sum(sum(x * k + d, over=t, by=r_of[r]), over=r) >= load', id='sum-by'),
    pytest.param('sum(shift(x * k + d, along=t, offset=1, edge=0), over=t) >= load', id='shift'),
    pytest.param('sum(sum_back(x * k + d, along=t, window=2), over=t) >= load', id='sum-back'),
]


def _constant_beside_a_term(expression: str) -> dict:
    """The model above with *expression* its one row, and `r` with its relation only where the row groups into it."""
    spec = {**CONSTANT_BESIDE_A_TERM, 'constraints': {'bal': {'dims': [], 'expression': expression}}}
    if 'r_of' in expression:
        spec['dimensions'] = {**spec['dimensions'], 'r': {'dtype': 'str'}}
        spec['relations'] = {'r_of': {'key': 't', 'values': 'r'}}
    return spec


def _constant_beside_a_term_sources(expression: str) -> dict:
    """Data for that model, carrying only what it declares; the variable is absent at ``t = 2``."""
    sources: dict = {'k': [1.0, 1.0, 1.0], 'load': 10.0, 't': pl.DataFrame({'t': [0, 1, 2]}), 'd': 1.0}
    if 'r_of' in expression:
        sources |= {'r': ['n', 's'], 'r_of': pl.DataFrame({'t': [0, 1, 2], 'r': ['n', 'n', 's']})}
    return sources


class TestWhereTheLanesDifferByDesign:
    """The linopy lane builds what this one refuses by name, and the refusal carries its own rewrite (#1137)."""

    @pytest.mark.parametrize('expression', REFUSAL_CASES)
    def test_a_constant_beside_a_term_is_a_lane_gap_not_a_language_error(self, expression):
        """`check` passes and linopy builds it, so the refusal names the rewrite and is no `LanguageError` (#1137)."""
        spec = _constant_beside_a_term(expression)
        sps.check(spec)

        with pytest.raises(SpecsolveError) as refusal:
            sps.solve(spec, _constant_beside_a_term_sources(expression))
        text = str(refusal.value)
        assert "constraint 'bal'" in text, 'a refusal names where in the file it happened'
        assert 'Declare the parameter over' in text, 'and the rewrite that reaches the same number'
        assert not isinstance(refusal.value, LanguageError), (
            'a lane gap is not a language error — the file is in the language and the linopy lane builds it'
        )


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
            {key: rng.integers(0, largest, 1_000) for key in (ROW, COL_L, COL_R)} | {COEFF: rng.random(1_000)}
        )
        assert _sorted(share, (ROW, COL_L, COL_R)).equals(share.sort(ROW, COL_L, COL_R)), (
            'the share comes back in (row, col_l, col_r) order'
        )
