"""What a source may hold, and in which shape, dtype and encoding, with each verdict reached alike on both lanes (#351).

The refusals and dtypes that plain tables reach are in ``frozen/data_parity.yaml``, ``frozen/dimension_dtypes.yaml``,
``frozen/label_types.yaml`` and ``frozen/missing.yaml``.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve._answer.outputs import OUTPUTS
from specsolve.errors import DataError
from tests.conftest import override, raw_of
from tests.differential import RTOL, both_lanes_refuse, differential
from tests.models import (
    DATA_PARITY_MAP,
    DATA_PARITY_P_MAX,
    DATA_PARITY_RELATION_SPEC,
    DENSE_SOURCES_SPEC,
    data_parity_tidy,
    data_parity_written,
    dense_sources_dense,
    dense_sources_sources,
)
from tests.oracle import pd, specsolve_linopy

#: One dimension, one variable, a coefficient and a bound.
SPEC = {
    'dimensions': {'f': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['f'], 'missing': 0}, 'cap': {'dims': ['f']}},
    'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'k': {'dims': ['f'], 'expression': 'x <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * cost)'},
}
COST = [('a', 1.0), ('b', 2.0)]
CAP = [('a', 5.0), ('b', 5.0)]


@pytest.fixture(scope='module')
def spec_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The linopy lane only takes a path, so the model has to hit disk once."""
    path = tmp_path_factory.mktemp('data-parity') / 'm.yaml'
    path.write_text(pyyaml.safe_dump(SPEC))
    return path


class TestBothLanesReachTheVerdictTheTableNames:
    @pytest.mark.parametrize(
        ('cost', 'cap', 'labels', 'refusal'),
        [
            pytest.param(COST, CAP, ['a', 'b'], None, id='valid'),
            pytest.param(COST, None, ['a', 'b'], "no data provided for parameter 'cap'", id='a-parameter-missing'),
            pytest.param(COST, [('a', 5.0)], ['a', 'b'], "parameter 'cap' has no row at f=b", id='a-sparse-bound'),
            pytest.param([('a', 1.0)], CAP, ['a', 'b'], None, id='a-sparse-coefficient-is-a-zero'),
            pytest.param(
                [('a', 1.0), ('a', 9.0), ('b', 2.0)],
                CAP,
                ['a', 'b'],
                'more than one row for a coordinate: f=a',
                id='a-row-twice',
            ),
            pytest.param(
                [('a', 1.0), ('zz', 2.0)], CAP, ['a', 'b'], "not labels of it: 'zz'", id='a-typo-not-sparsity-350'
            ),
            pytest.param(
                [('a', 1.0), ('b', None)], CAP, ['a', 'b'], "'cost' carries 1 row.* no value .*f=b", id='a-null'
            ),
            pytest.param([('a', 1.0), ('b', float('nan'))], CAP, ['a', 'b'], "'cost' carries 1 row", id='a-nan'),
            pytest.param(COST, CAP, ['a', 'b', 'a'], 'label.s. more than once', id='labels-holding-a-label-twice'),
            pytest.param(COST, [('a', 5.0), ('b', None)], ['a', 'b'], "'cap' carries 1 row", id='a-gap-in-a-bound'),
        ],
    )
    def test_both_lanes_reach_the_verdict_in_their_own_shape(self, spec_path, cost, cap, labels, refusal):
        """Tidy tables on one lane, pandas Series on the other: one verdict, and a refusal is one sentence naming the gap."""
        given = {'cost': cost} | ({'cap': cap} if cap else {})
        columns = {name: [list(column) for column in zip(*rows, strict=True)] for name, rows in given.items()}
        relational = {'f': labels} | {name: data_parity_tidy(f=f, value=v) for name, (f, v) in columns.items()}
        linopy_lane = {'f': labels} | {name: pd.Series(v, index=f) for name, (f, v) in columns.items()}
        if refusal is None:
            sps.solve(spec_path, relational).close()
            specsolve_linopy.build(spec_path, linopy_lane).solve(solver_name='highs', output_flag=False)
            return
        with pytest.raises(DataError, match=refusal) as relational_error:
            sps.solve(spec_path, relational)
        with pytest.raises(DataError, match=refusal) as linopy_error:
            specsolve_linopy.build(spec_path, linopy_lane).solve(solver_name='highs', output_flag=False)
        assert str(relational_error.value) == str(linopy_error.value), 'one defect, one sentence'
        assert 'divisor' not in str(relational_error.value), 'a gap is named as a gap, not as a divisor the model lacks'

    @pytest.mark.parametrize(
        'holed',
        [
            pytest.param(float('nan'), id='a-scalar'),
            pytest.param([1.0, float('nan')], id='a-sequence'),
            pytest.param({'a': 1.0, 'b': None}, id='a-dict'),
            pytest.param(data_parity_tidy(f=['a', 'b'], value=[1.0, None]), id='a-tidy-table'),
        ],
    )
    def test_a_hole_is_refused_in_every_shape_a_source_arrives_in(self, spec_path: Path, holed: Any):
        """One source object, both lanes: the linopy lane asks at a different site per shape."""
        sources = {'f': ['a', 'b'], 'cost': holed, 'cap': data_parity_tidy(f=['a', 'b'], value=[5.0, 5.0])}
        both_lanes_refuse(spec_path, sources, match='no value')

    @pytest.mark.parametrize(
        ('cap', 'refusal'),
        [
            pytest.param(dense_sources_dense(), None, id='one-row-per-coordinate'),
            pytest.param(
                pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]),
                'more than one row for a coordinate',
                id='a-row-twice',
            ),
            pytest.param(
                dense_sources_dense().with_columns(
                    g=pl.when(pl.int_range(pl.len()) == 7).then(pl.lit('gx')).otherwise('g')
                ),
                "dimension 'g' that are not labels of it: 'gx'",
                id='a-label-outside-its-dimension',
            ),
            pytest.param(
                dense_sources_dense().with_columns(t=pl.when(pl.int_range(pl.len()) == 7).then(999).otherwise('t')),
                "dimension 't' that are not labels of it: 999",
                id='a-label-outside-an-integer-dimension',
            ),
            pytest.param(
                pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]).with_columns(
                    pl.col('t').cast(pl.Int32)
                ),
                'more than one row for a coordinate',
                id='a-row-twice-under-a-column-of-another-dtype',
            ),
        ],
    )
    def test_a_dense_table_of_sixty_thousand_rows_is_judged_as_a_small_one_is(self, cap, refusal):
        """PyPSA hands its spec millions of dense rows, checked by position in the product of their labels."""
        if refusal is None:
            with sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(cap)) as model:
                assert model.metrics().columns == 60_000, 'one column per row of `cap`'
            return
        with pytest.raises(DataError, match=refusal):
            sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(cap))

    def test_a_dimensionless_parameter_with_no_row_is_refused_unless_missing_says_what_it_is(self):
        """With no `missing:` the one coordinate needs its row; under `missing: 0` `z`, which needs it, is not built."""
        spec = {
            'dimensions': {'f': {'dtype': 'str'}},
            'parameters': {'omega': {'dims': [], 'missing': 0}},
            'variables': {
                'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 10}},
                'z': {'dims': [], 'where': 'omega', 'bounds': {'lower': 0, 'upper': 5}},
            },
            'constraints': {'c': {'dims': [], 'expression': 'sum(x, over=f) <= 4'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        sources = {'f': ['a', 'b'], 'omega': pl.DataFrame({'value': []}, schema={'value': pl.Float64})}
        refused = override(spec, **{'parameters.omega': {'dims': []}})
        both_lanes_refuse(refused, sources, match="parameter 'omega' is declared with no dimensions")
        with differential(spec, sources) as run:
            assert run.oracle == pytest.approx(4.0, rel=RTOL), 'the x sum to their cap of 4'
            assert run.relational.metrics().columns == 2, 'the two x and no z'


class TestTheShapeOfASource:
    @pytest.mark.parametrize(
        ('spec', 'sources', 'refusal', 'named'),
        [
            pytest.param(
                DATA_PARITY_RELATION_SPEC,
                {
                    **DATA_PARITY_P_MAX,
                    **DATA_PARITY_MAP,
                    'g': data_parity_tidy(g=['w', 's']),
                    'b': data_parity_tidy(b=['n', 'e']),
                },
                None,
                None,
                id='labels-as-a-table-under-the-dimensions-own-key',
            ),
            pytest.param(
                DATA_PARITY_RELATION_SPEC,
                {
                    'p_max': pd.Series(
                        [5.0, 5.0], index=pd.MultiIndex.from_tuples([('w', 0), ('s', 0)], names=['g', 'k'])
                    ),
                    **DATA_PARITY_MAP,
                    'g': data_parity_tidy(g=['w', 's']),
                    'b': data_parity_tidy(b=['n', 'e']),
                },
                'MultiIndex is not a source',
                "['g', 'value']",
                id='a-multi-indexed-series-restates-and-can-contradict-the-dimensions',
            ),
            pytest.param(
                {
                    'dimensions': {'g': {'dtype': 'str'}, 'b': {'dtype': 'str'}},
                    'parameters': {'p_max': {'dims': ['g', 'b']}},
                    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
                    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
                },
                {'p_max': pd.Series([5.0, 5.0], index=pd.Index(['w', 's']))},
                'runs along one dimension',
                "['b', 'g', 'value']",
                id='a-series-shallower-than-the-declared-dimensions',
            ),
        ],
    )
    def test_a_source_is_refused_on_both_lanes_unless_it_is_tidy(self, tmp_path, spec, sources, refusal, named):
        """A refusal names the tidy table the caller should pass, its columns sorted by name."""
        path = data_parity_written(tmp_path, spec)
        if refusal is None:
            with sps.solve(path, sources) as relational:
                assert relational.is_ok
            built = specsolve_linopy.build(path, sources)
            assert set(built.variables['x'].coords['g'].to_numpy()) == {'w', 's'}, (
                'the linopy lane read the same labels'
            )
            return
        assert named in both_lanes_refuse(path, sources, match=refusal), 'the refusal names the table to pass'


#: A relation whose target is a temporal dimension.
TEMPORAL_RELATION_SPEC = {
    'dimensions': {'g': {}, 'd': {'dtype': 'datetime', 'ordered': True}},
    'relations': {'day_of': {'key': 'g', 'values': 'd'}},
    'parameters': {'p_max': {'dims': ['g']}, 'cap': {'dims': ['d']}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'k': {'dims': ['d'], 'expression': 'sum(x, over=g, by=day_of[d]) <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x, over=g)'},
}
SPELLINGS = ['pandas-date', 'pandas-datetime64', 'polars-date', 'polars-datetime-ns', 'parquet-datetime-ns']


def _spelled(spelling: str, columns: dict[str, list[Any]], path: Path) -> Any:
    """*columns*, their ``d`` column of dates in *spelling*: the table a caller holds for the same instants."""
    if spelling.startswith('pandas'):
        return pd.DataFrame(columns | ({'d': pd.to_datetime(columns['d'])} if spelling == 'pandas-datetime64' else {}))
    table = pl.DataFrame(columns)
    if spelling == 'polars-date':
        return table
    table = table.with_columns(pl.col('d').cast(pl.Datetime('ns')))
    if spelling == 'polars-datetime-ns':
        return table
    table.write_parquet(path)
    return str(path)


def _instants(unit: str, time_zone: str | None = None, *, nanoseconds: int = 0) -> pl.Series:
    """Two instants a day apart, stored in *unit*, the first *nanoseconds* past midnight."""
    midnight = pl.Series([dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]).cast(pl.Datetime('ns'))
    instants = midnight + pl.Series([nanoseconds, 0]).cast(pl.Duration('ns'))
    return instants.dt.replace_time_zone(time_zone).dt.cast_time_unit(unit)


def _temporal_sources(*, labels: pl.Series, cap: pl.Series, day_of: pl.Series) -> dict[str, Any]:
    return {
        **DATA_PARITY_P_MAX,
        'cap': pl.DataFrame({'d': cap, 'value': [3.0, 7.0]}),
        'd': pl.DataFrame({'d': labels}),
        'g': ['w', 's'],
        'day_of': pl.DataFrame({'g': ['w', 's'], 'd': day_of}),
    }


FINE = _instants('ns', nanoseconds=1)
EVEN = _instants('ns')
UTC = _instants('us', 'UTC')


class TestADatetimeLabel:
    @pytest.mark.parametrize('column', SPELLINGS, ids=[f'column-{s}' for s in SPELLINGS])
    @pytest.mark.parametrize('labels', SPELLINGS, ids=[f'labels-{s}' for s in SPELLINGS])
    def test_a_relation_into_a_temporal_dimension_is_one_instant_on_both_lanes(self, tmp_path, labels, column):
        """A date and a midnight datetime are one instant, whichever spells the labels or the columns (#1630)."""
        days = [dt.date(2030, 1, 1), dt.date(2030, 1, 2)]
        sources = {
            **DATA_PARITY_P_MAX,
            'd': _spelled(labels, {'d': days}, tmp_path / 'd.parquet'),
            'g': ['w', 's'],
            'cap': _spelled(column, {'d': days, 'value': [3.0, 7.0]}, tmp_path / 'cap.parquet'),
            'day_of': _spelled(column, {'g': ['w', 's'], 'd': [days[0], days[0]]}, tmp_path / 'day_of.parquet'),
        }
        with differential(data_parity_written(tmp_path, TEMPORAL_RELATION_SPEC), sources) as run:
            assert run.oracle == pytest.approx(3.0), 'one day, one cap, both generators under it, on both lanes'

    @pytest.mark.parametrize(
        ('labels', 'column', 'zone'),
        [
            pytest.param('ns', 'ns', None, id='nanoseconds-both'),
            pytest.param('ms', 'ms', None, id='milliseconds-both'),
            pytest.param('ns', 'us', None, id='nanosecond-labels-microsecond-column'),
            pytest.param('us', 'ns', None, id='microsecond-labels-nanosecond-column'),
            pytest.param('ns', 'ms', 'Europe/Berlin', id='zone-aware-both'),
        ],
    )
    def test_datetime_labels_in_any_unit_bound_a_variable_on_both_lanes(self, tmp_path, labels, column, zone):
        """Labels in nanoseconds, pandas' default, crashed the bound attach: the labels it met were microseconds."""
        spec = {
            'dimensions': {'t': {'dtype': 'datetime', 'ordered': True}},
            'parameters': {'cap': {'dims': ['t']}},
            'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        sources = {
            't': pl.DataFrame({'t': _instants(labels, zone)}),
            'cap': pl.DataFrame({'t': _instants(column, zone), 'value': [3.0, 4.0]}),
        }
        with differential(data_parity_written(tmp_path, spec), sources) as run:
            assert run.oracle == pytest.approx(7.0), 'each instant takes its own cap, on both lanes'

    @pytest.mark.parametrize(
        ('sources', 'owner', 'match'),
        [
            pytest.param(
                _temporal_sources(labels=FINE, cap=FINE, day_of=FINE),
                "the labels table of dimension 'd'",
                'finer',
                id='labels-finer',
            ),
            pytest.param(
                _temporal_sources(labels=EVEN, cap=FINE, day_of=EVEN), "parameter 'cap'", 'finer', id='parameter-finer'
            ),
            pytest.param(
                _temporal_sources(labels=EVEN, cap=EVEN, day_of=FINE), "relation 'day_of'", 'finer', id='relation-finer'
            ),
            pytest.param(
                _temporal_sources(
                    labels=EVEN.cast(pl.Date),
                    cap=EVEN.cast(pl.Date),
                    day_of=_instants('ns', nanoseconds=3_600_000_000_000),
                ),
                "relation 'day_of'",
                "not 'd' labels",
                id='relation-past-midnight-of-a-date',
            ),
            pytest.param(
                _temporal_sources(labels=UTC, cap=EVEN, day_of=UTC),
                "parameter 'cap'",
                'convert_time_zone',
                id='parameter-zone',
            ),
            pytest.param(
                _temporal_sources(
                    labels=_instants('us', 'Europe/Berlin'), cap=_instants('us', 'Europe/Berlin'), day_of=UTC
                ),
                "relation 'day_of'",
                'convert_time_zone',
                id='relation-other-zone',
            ),
        ],
    )
    def test_a_datetime_label_the_dimension_cannot_hold_is_refused_on_both_lanes(self, tmp_path, sources, owner, match):
        """A cast that drops a nanosecond, or a compare across two clocks, is refused rather than made."""
        sentence = both_lanes_refuse(data_parity_written(tmp_path, TEMPORAL_RELATION_SPEC), sources, match=match)
        assert sentence.startswith(owner), 'the refusal names what carried the label'


def _spec(dtype: str | None) -> dict[str, Any]:
    return {
        'dimensions': {'d': {} if dtype is None else {'dtype': dtype}},
        'parameters': {'cap': {'dims': ['d']}},
        'variables': {'x': {'dims': ['d'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
    }


MICROSECONDS = pl.Datetime('us')
ENUM = pl.Enum(['a', 'b'])


class TestWhatADeclaredDtypeTakes:
    @pytest.mark.parametrize(
        ('dtype', 'labels', 'held', 'column'),
        [
            pytest.param(
                'datetime',
                pl.Series([dt.date(2030, 1, 1), dt.date(2030, 1, 2)]),
                MICROSECONDS,
                MICROSECONDS,
                id='dates',
            ),
            pytest.param(
                'datetime',
                pl.Series([dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]).dt.cast_time_unit('ns'),
                MICROSECONDS,
                MICROSECONDS,
                id='datetimes-in-nanoseconds',
            ),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int32), pl.Int32, pl.Int32, id='an-int32'),
            pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), pl.Int8, pl.Int8, id='an-int8'),
            pytest.param('float', pl.Series([0.5, 1.5], dtype=pl.Float32), pl.Float32, pl.Float32, id='a-float32'),
            pytest.param(
                'str', pl.Series(['a', 'b'], dtype=pl.Categorical), pl.String, pl.Categorical, id='str-categorical'
            ),
            pytest.param('str', pl.Series(['a', 'b'], dtype=ENUM), pl.String, ENUM, id='str-enum'),
            pytest.param(
                None, pl.Series(['a', 'b'], dtype=pl.Categorical), pl.String, pl.Categorical, id='categorical'
            ),
            pytest.param(None, pl.Series(['a', 'b'], dtype=ENUM), pl.String, ENUM, id='enum'),
        ],
    )
    def test_any_width_encoding_or_unit_builds_and_the_tidy_keeps_it_but_for_str(self, dtype, labels, held, column):
        """A `str` dimension's labels are `String`; a parameter's column, and labels of another dtype, stay as given."""
        sources = {'d': pl.DataFrame({'d': labels}), 'cap': pl.DataFrame({'d': labels, 'value': [1.0, 2.0]})}
        with sps.build(_spec(dtype), sources) as model:
            assert model.metrics().columns == 2, 'one column per label'
        tables = sps.tidy(_spec(dtype), sources)
        assert tables['d'].schema['d'] == held, f'the labels of a `{dtype or "str"}` dimension'
        assert tables['cap'].schema['d'] == column, 'the column of a parameter over it'

    def test_an_empty_labels_table_takes_the_declared_dtype(self):
        """No label is given, so an empty table, even one polars typed `Null`, reads as the declared type."""
        spec = _spec('int') | {'parameters': {'cap': {'dims': ['d'], 'missing': 'absent'}}}
        sources = {'d': pl.DataFrame({'d': []}), 'cap': pl.DataFrame(schema={'d': pl.Int64, 'value': pl.Float64})}
        assert sps.tidy(spec, sources)['d'].schema['d'] == pl.Int64, 'the empty labels are read as the declared int'

    @pytest.mark.parametrize(
        'delay',
        [
            pytest.param(
                pl.DataFrame(schema={'unit': pl.String, 'port': pl.Int64, 'value': pl.Float64}), id='empty-int64'
            ),
            pytest.param(
                pl.DataFrame(schema={'unit': pl.String, 'port': pl.String, 'value': pl.Float64}), id='empty-str'
            ),
            pytest.param(
                pl.DataFrame(schema={'unit': pl.String, 'port': pl.Null, 'value': pl.Float64}), id='empty-null'
            ),
            pytest.param(
                pl.DataFrame({'unit': ['a'], 'port': pl.Series([1], dtype=pl.Int32), 'value': [1.0]}), id='an-int32-row'
            ),
        ],
    )
    def test_an_empty_table_or_a_narrower_integer_is_read_in_its_labels_type(self, delay):
        """An empty table holds no label to misread, and Int32 beside Int64 labels is the same kind of label (#2220)."""
        sources = {
            'unit': ['a', 'b'],
            'port': [0, 1],
            'home': pl.DataFrame({'unit': ['a', 'b'], 'port': [0, 1]}),
            'eff': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'port': [0, 1, 0, 1], 'value': 1.0}),
            'delay': delay,
        }
        with sps.build(raw_of(Path(__file__).parent / 'frozen/models/label_types_ports.yaml'), sources) as model:
            built = model.metrics()
        assert (built.columns, built.rows, built.nonzeros) == (4, delay.height, delay.height), (
            'a column per (unit, port), and a row only where `delay` has one'
        )


class TestAStrLabelLeavesAsAString:
    @pytest.mark.parametrize(
        'encoding',
        [
            pytest.param(pl.Categorical, id='a-categorical'),
            pytest.param(ENUM, id='an-enum'),
            pytest.param(pl.Enum(['b', 'a']), id='an-enum-in-the-other-order'),
            pytest.param(pl.Enum(['a', 'b', 'c']), id='an-enum-with-a-category-to-spare'),
        ],
    )
    def test_every_table_a_result_and_an_archive_return_names_a_str_label_as_a_string(self, tmp_path, encoding):
        """The labels are the strings, in row order, never in the encoding a source arrived in or a build holds (#2255)."""
        labels = pl.Series('d', ['b', 'a'], dtype=encoding)
        spec = _spec(None) | {
            'constraints': {'c': {'dims': ['d'], 'expression': 'x <= cap'}},
            'expressions': {'doubled': {'dims': ['d'], 'expression': '2 * x'}},
        }
        sources = {'d': labels, 'cap': pl.DataFrame({'d': ['a', 'b'], 'value': [1.0, 2.0]})}
        with sps.solve(spec, sources, outputs=OUTPUTS) as result:
            assert result.primal('x').rows() == [('b', 2.0), ('a', 1.0)], (
                'each label in the order of its row, at its cap'
            )
            read = {
                'primal': result.primal('x'),
                'dual': result.dual('c'),
                'reduced_cost': result.reduced_cost('x'),
                'activity': result.activity('c'),
                'slack': result.slack('c'),
                'variable_basis': result.variable_basis('x'),
                'constraint_basis': result.constraint_basis('c'),
                'a named expression': result.evaluate('doubled'),
                'an expression the spec does not name': result.evaluate('3 * x'),
            }
        for reader, table in read.items():
            assert table.schema['d'] == pl.String, f'{reader} names a `str` label as a `String`'
        sps.solve(spec, sources, archive=tmp_path / 'a').close()
        with sps.read_archive(tmp_path / 'a') as archived:
            assert archived.primal('x').schema['d'] == pl.String, 'the archived answer'
        assert sps.read_inputs(tmp_path / 'a').sources['d'].collect_schema()['d'] == pl.String, 'the archived labels'

        narrowed = _spec('str') | {
            'parameters': {'cap': {'dims': ['d']}, 'on': {'dims': ['d'], 'dtype': 'bool'}},
            'variables': {'x': {'dims': ['d'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 'cap'}}},
        }
        objectives = [
            sps.solve(
                narrowed, {**sources, 'd': held, 'on': pl.DataFrame({'d': held, 'value': [False, True]})}
            ).objective
            for held in (labels, labels.cast(pl.String))
        ]
        assert objectives == [1.0, 1.0], 'only `a` is on under a `where`, in either encoding, and its cap is 1'
