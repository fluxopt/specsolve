"""`cases:` on both lanes, where a test reads a row's activity, a lane on its own, or what a build skipped.

A region's value at the coordinates it claims, its data and its divisors are in ``frozen/cases.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml
from mathspec.errors import SchemaError

import specsolve as sps
from tests.differential import RTOL, differential
from tests.oracle import specsolve_linopy

MODELS = Path(__file__).parent / 'frozen' / 'models'
CAPPED_BY_REGION = yaml.safe_load((MODELS / 'cases_capped_by_region.yaml').read_text())
CARRIED_IN = yaml.safe_load((MODELS / 'cases_carried_in.yaml').read_text())


def _tables(sources):
    """A dimension's labels as a Series and every parameter as a table, the shape both lanes take."""
    built = {}
    for name, value in sources.items():
        if not isinstance(value, list):
            built[name] = pl.DataFrame(value)
            continue
        dtype = pl.Int64 if isinstance(value[0], int) else pl.String
        built[name] = pl.Series(name, value, dtype=dtype)
    return built


def _carried_sources(switchable, before):
    return _tables(
        {
            't': [0, 1, 2, 3],
            'g': ['base', 'peak'],
            'switchable': {'g': ['base', 'peak'], 'value': switchable},
            'before': {'g': ['base', 'peak'], 'value': before},
            'cap': {'g': ['base', 'peak'], 'value': [80.0, 60.0]},
            'step': {'g': ['base', 'peak'], 'value': [40.0, 35.0]},
            'first_step': {'g': ['base', 'peak'], 'value': [70.0, 55.0]},
            'cost': {'g': ['base', 'peak'], 'value': [12.0, 45.0]},
            'load': {'t': [0, 1, 2, 3], 'value': [90.0, 60.0, 60.0, 60.0]},
        }
    )


class TestWhatARegionClaimsAndReads:
    """A region is asked for data only at the coordinates it claims."""

    def test_each_region_carries_the_coordinates_it_claims(self):
        sources = _tables(
            {
                't': [0, 1, 2, 3],
                'flag': {'t': [0, 1, 2, 3], 'value': [True, False, True, False]},
                'hi': {'t': [0, 2], 'value': [40.0, 60.0]},
                'cost': {'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]},
            }
        )
        with differential(CAPPED_BY_REGION, sources, lp=True, outputs=frozenset({'activity'})) as run:
            assert run.oracle == pytest.approx(110.0, rel=RTOL), 'the flagged steps cap at 40 and 60, the rest at 5'
            caps = run.result.activity('under_cap').sort('t')
            assert list(caps.get_column('value')) == [40.0, 5.0, 60.0, 5.0], (
                'a region reaches its own coordinates and the otherwise carries the rest, in t order'
            )

    def test_a_region_that_claims_no_coordinate_does_not_unmake_the_row(self):
        """The `otherwise` shifts with no `edge=`, so it is empty at t == 0, where the other regions carry each unit."""
        with differential(
            CARRIED_IN, _carried_sources([False, True], [1.0, 0.0]), outputs=frozenset({'activity'})
        ) as run:
            rows = run.result.activity('ramp')
            assert rows.height == 8, 'every (t, g) coordinate has a ramp row, the first position included'
            assert sorted(set(rows.get_column('t'))) == [0, 1, 2, 3], 't == 0 is built like any other position'
            assert int((run.model.constraints['ramp'].labels == -1).sum()) == 0, (
                'the linopy lane leaves no ramp row absent either'
            )

    def test_a_region_binding_tighter_makes_the_model_infeasible_on_both_lanes(self):
        """`boundary` holds a unit that was already on to `step`, so neither lane, asked alone, can meet the load."""
        sources = _carried_sources([False, True], [1.0, 1.0])
        path = MODELS / 'cases_carried_in.yaml'

        relational = sps.solve(path, sources, solver_name='highs').objective
        linopy_lane = specsolve_linopy.build(path, dict(sources))
        linopy_lane.solve(solver_name='highs', output_flag=False)

        assert relational != relational, 'the relational lane reports no objective — peak is held to step 35'
        assert linopy_lane.objective.value != linopy_lane.objective.value, (
            'and the linopy lane reaches the same infeasibility'
        )

    def test_a_region_that_claims_nothing_does_not_unmake_the_row(self):
        """Under a true scalar condition the `otherwise` claims nothing, so its bare `shift` may restrict nothing."""
        spec = CARRIED_IN | {
            'parameters': CARRIED_IN['parameters'] | {'everywhere': {'dims': [], 'dtype': 'bool'}},
            'expressions': {
                'carried': {
                    'dims': ['t', 'g'],
                    'cases': {'always': {'when': 'everywhere', 'expression': 1}},
                    'otherwise': 'shift(on, along=t, offset=1)',
                }
            },
        }
        sources = _carried_sources([False, True], [1.0, 0.0]) | _tables({'everywhere': {'value': [True]}})
        sources['load'] = _tables({'load': {'t': [0, 1, 2, 3], 'value': [70.0, 60.0, 60.0, 60.0]}})['load']
        with differential(spec, sources, outputs=frozenset({'activity'})) as run:
            rows = run.result.activity('ramp')
            assert rows.height == 8, 'every (t, g) coordinate has a ramp row, the first position included'
            assert int((run.model.constraints['ramp'].labels == -1).sum()) == 0, (
                'the linopy lane leaves no ramp row absent either'
            )
            assert run.oracle == pytest.approx(3990.0, rel=RTOL), (
                'carried is 1 everywhere, so the first position is held to step rather than first_step'
            )


class TestADivisorInsideARegion:
    def test_a_read_through_a_cased_divisor_whose_otherwise_is_missing_zero_is_refused_at_load(self):
        """`b` answers where `a` is not positive and is `missing: 0`, so a read of `v / e` is refused at load."""
        spec = {
            'dimensions': {'h': {'dtype': 'int'}},
            'parameters': {'a': {'dims': ['h']}, 'b': {'dims': ['h'], 'missing': 0}},
            'variables': {'v': {'dims': ['h'], 'bounds': {'lower': 0, 'upper': 1}}},
            'expressions': {
                'e': {'dims': ['h'], 'cases': {'flagged': {'when': 'a > 0', 'expression': 'a'}}, 'otherwise': 'b'}
            },
            'objective': {'sense': 'maximize', 'expression': 'sum(v)'},
        }
        sources = _tables(
            {'h': [1, 2, 3], 'a': {'h': [1, 2, 3], 'value': [2.0, -1.0, -1.0]}, 'b': {'h': [2], 'value': [4.0]}}
        )
        with (
            sps.solve(spec, sources) as result,
            pytest.raises(SchemaError, match="the divisor contains 'b', which is declared missing: 0"),
        ):
            result.evaluate('v / e')


#: `delayed` claims a unit only where its `delay` is positive, as PyPSA's links
#: read a port's flow an earlier snapshot only where the port has a delay.
DELAYED = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {}},
    'parameters': {'delay': {'dims': ['g'], 'dtype': 'int'}},
    'variables': {'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'expressions': {
        'arrival': {
            'dims': ['t', 'g'],
            'cases': {'delayed': {'when': 'delay > 0', 'expression': 'shift(p, along=t, offset=1, edge=0)'}},
            'otherwise': 'p',
        }
    },
    'constraints': {'held': {'dims': ['t', 'g'], 'expression': 'arrival <= 0.5'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
}


def _delayed_sources(delay):
    return _tables({'t': [0, 1, 2, 3], 'g': ['a', 'b'], 'delay': {'g': ['a', 'b'], 'value': delay}})


class TestWhatABuildSkips:
    """A region that claims no coordinate builds no term, and one the data settles is not read."""

    @pytest.mark.parametrize(
        ('delay', 'terms', 'objective', 'reads'),
        [
            pytest.param([0, 0], 1, 4.0, 'every p is held to 0.5', id='a-region-that-claims-no-unit-builds-no-term'),
            pytest.param(
                [1, 0],
                2,
                4.5,
                'a reads p one step late, so its last p is free up to 1',
                id='a-region-that-claims-a-unit-builds-its-term',
            ),
        ],
    )
    def test_a_region_builds_a_term_only_where_it_claims_a_coordinate(
        self, monkeypatch, delay, terms, objective, reads
    ):
        """A region claiming nothing read the full product of its dimensions to cut it away, as most PyPSA links do."""
        from specsolve._engine import queries as queries_module

        built = []
        expression = queries_module.QueryBuilder.expression

        def spied(self, e, what, **kwargs):
            terms = expression(self, e, what, **kwargs)
            if what == "constraint 'held' lhs":
                built.append(len(terms.linear))
            return terms

        monkeypatch.setattr(queries_module.QueryBuilder, 'expression', spied)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), reads
        assert built == [terms], f'`held` builds {terms} term(s): one per region that claims a unit'

    @pytest.mark.parametrize(
        'solved',
        [
            pytest.param(True, id='an-expression-read-from-a-solve'),
            pytest.param(False, id='a-calculation-evaluated-without-a-solve'),
        ],
    )
    def test_a_read_keeps_the_dimension_only_a_region_that_claims_nothing_spans(self, solved):
        """`flat` claims every step, so `otherwise`, the one region over `g`, claims none, and a read still has `g`."""
        spec = {
            'dimensions': {'g': {}, 'h': {'dtype': 'int', 'ordered': True}},
            'parameters': {'on': {'dims': ['h'], 'dtype': 'bool'}, 'w': {'dims': ['h', 'g']}},
            'expressions': {
                'e': {
                    'dims': ['g', 'h'],
                    'cases': {'flat': {'when': 'on', 'expression': '0.5'}},
                    'otherwise': 'v' if solved else 'w',
                }
            },
        }
        if solved:
            spec['variables'] = {'v': {'dims': ['h', 'g'], 'bounds': {'lower': 0, 'upper': 5}}}
            spec['objective'] = {'sense': 'maximize', 'expression': 'sum(v)'}
        sources = _tables(
            {
                'g': ['a', 'b'],
                'h': [7],
                'on': {'h': [7], 'value': [True]},
                'w': {'h': [7, 7], 'g': ['a', 'b'], 'value': [1.0, 2.0]},
            }
        )
        read = sps.solve(spec, sources).evaluate('e') if solved else sps.evaluate(spec, sources, 'e')
        assert read.columns == ['g', 'h', 'value'], (
            '`e` is declared over `g` and `h`, whichever region claims a coordinate'
        )
        assert read.sort('g').get_column('value').to_list() == [0.5, 0.5], (
            '`flat` is worth 0.5 at each of the two units'
        )

    @pytest.mark.parametrize(
        ('delay', 'objective', 'reads'),
        [
            pytest.param([0, 0], 4.0, 'no unit is delayed, so every p is held to 0.5', id='settled-false'),
            pytest.param(
                [1, 1], 5.0, 'every unit reads p one step late, so each last p is free up to 1', id='settled-true'
            ),
        ],
    )
    def test_a_region_the_data_settles_is_built_without_reading_its_condition(
        self, monkeypatch, delay, objective, reads
    ):
        """`delay > 0` holds at no unit, or at every unit, and either is read once for the build, not once a region."""
        from specsolve._engine import queries as queries_module

        read, real = [], queries_module.narrowed

        def spied(scope, dims, where):
            read.append(tuple(dims))
            return real(scope, dims, where)

        monkeypatch.setattr(queries_module, 'narrowed', spied)
        with differential(DELAYED, _delayed_sources(delay)) as run:
            assert run.oracle == pytest.approx(objective, rel=RTOL), reads
        assert not read, f'a region whose condition the data settles was read over {read}'

    @pytest.mark.parametrize(
        'delay', [pytest.param([0, 0], id='settled-false'), pytest.param([1, 1], id='settled-true')]
    )
    def test_a_region_the_data_settles_is_written_out_of_the_program_a_build_reads(self, monkeypatch, delay):
        """One region of `arrival` settles false and the other true, so `specialized` leaves no `cases:` to build."""
        from mathspec import program

        from specsolve._engine import assembly as assembly_module

        programs, real = [], assembly_module.Assembly.__init__

        def spied(self, compiled, *args):
            programs.append(compiled)
            real(self, compiled, *args)

        monkeypatch.setattr(assembly_module.Assembly, '__init__', spied)
        sps.build(DELAYED, _delayed_sources(delay)).close()
        held = programs[0].constraints['held']
        left = [e for e in program.walk(held.lhs, held.rhs) if isinstance(e, program.Cases)]
        assert not left, f'the build reads {left}, where the data settled every region of it'
