"""The relational lane as such: matrix assembly, solver indices and the solver handoff, read off what a build holds.

What attaching refuses and takes, and where the lanes differ by design, are in ``frozen/relational.yaml``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from mathspec.program import (
    Add,
    Constant,
    Constraint,
    Dimension,
    Expression,
    Join,
    JoinColumns,
    Negate,
    Objective,
    Parameter,
    ParameterReference,
    Program,
    Relation,
    Sum,
    Variable,
    VariableReference,
)

import specsolve as sps
from specsolve._sinks import WRITERS
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import (
    build_program,
    primal_by_coordinate,
    solve_built,
    solve_written_file,
)
from tests.differential import RTOL
from tests.models import (
    RELATIONAL_NODE_CAP_SPEC,
    relational_dispatch_program,
    relational_dispatch_sources,
    relational_total_cost,
)
from tests.oracle import linopy, pd, transport_linopy_objective, xr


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

    def test_dispatch_roundtrip(self, relational_dispatch_data, tmp_path):
        """Solver and LP file agree with the linopy oracle, down to the dispatch."""
        gens, load = relational_dispatch_data
        oracle = dispatch_linopy_objective(gens, load)

        built = build_program(relational_dispatch_program(), relational_dispatch_sources(gens, load))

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

        assert from_encoded == pytest.approx(7.0)
        assert from_encoded == pytest.approx(from_plain), 'the encoding changed the model'

    @pytest.mark.parametrize(
        'dtype',
        [
            pytest.param(pl.Categorical, id='categorical'),
            pytest.param(pl.Enum(['c', 'b', 'a']), id='enum'),
        ],
    )
    def test_a_dictionary_encoded_label_the_dimension_lacks_is_refused(self, dtype):
        """A stray label is refused whatever dictionary its column arrived with."""
        cap = pl.DataFrame({'node': ['a', 'c'], 'value': [3.0, 4.0]}).with_columns(pl.col('node').cast(dtype))

        with pytest.raises(DataError, match="not labels of it: 'c'"):
            sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': cap})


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
            with sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': pl.DataFrame({'node': members}), 'cap': cap}) as model:
                tables.append(model.solve().primal('x'))

        assert pl.concat(tables).height == 4


class TestWhatReachesTheSolverAsACoefficient:
    """One cell of the matrix is one coefficient, however many terms wrote to it."""

    def test_infinite_bounds_survive_the_handoff(self, relational_dispatch_data):
        """An absent upper bound must reach HiGHS as infinity, not as a number."""
        gens, load = relational_dispatch_data
        base = relational_dispatch_program()
        unbounded = replace(base, variables={'p': replace(base.variables['p'], upper=None)})
        built = build_program(unbounded, relational_dispatch_sources(gens, load))
        assert built.tables.cols['ub'].is_infinite().all()
        assert solve_built(built).is_ok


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
