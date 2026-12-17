"""What a source may hold, in which dtype, unit and encoding, with each verdict reached alike on both lanes (#351).

The refusals and dtypes that plain tables reach are in ``frozen/data_parity.yaml``, ``frozen/dimension_dtypes.yaml``,
``frozen/label_types.yaml`` and ``frozen/missing.yaml``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml as pyyaml

import specsolve as sps
from specsolve._answer import OUTPUTS
from specsolve.errors import DataError
from tests.conftest import override, raw_of
from tests.differential import both_lanes_refuse, differential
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

ACCEPTED = 'accepted'


@dataclass(frozen=True)
class Case:
    """One malformed (or valid) attachment, in both representations."""

    label: str
    relational: dict[str, Any]
    linopy_lane: dict[str, Any]
    #: `DataError` for a refusal both lanes owe the caller, or `ACCEPTED`.
    verdict: type[Exception] | str


def _cases() -> list[Case]:
    labels = {'f': ['a', 'b']}
    good_r = {
        **labels,
        'cost': data_parity_tidy(f=['a', 'b'], value=[1.0, 2.0]),
        'cap': data_parity_tidy(f=['a', 'b'], value=[5.0, 5.0]),
    }
    good_e = {**labels, 'cost': pd.Series({'a': 1.0, 'b': 2.0}), 'cap': pd.Series({'a': 5.0, 'b': 5.0})}
    return [
        Case('valid', good_r, good_e, ACCEPTED),
        Case(
            'parameter missing entirely',
            {**labels, 'cost': good_r['cost']},
            {**labels, 'cost': good_e['cost']},
            DataError,
        ),
        Case(
            'bound parameter sparse',
            {**good_r, 'cap': data_parity_tidy(f=['a'], value=[5.0])},
            {**good_e, 'cap': pd.Series({'a': 5.0})},
            DataError,  # a missing bound has no reading, so law 8 refuses rather than guessing
        ),
        Case(
            'coefficient sparse',
            {**good_r, 'cost': data_parity_tidy(f=['a'], value=[1.0])},
            {**good_e, 'cost': pd.Series({'a': 1.0})},
            # The ordinary case: a missing row is a zero coefficient (the data-attachment rules).
            ACCEPTED,
        ),
        Case(
            'duplicated coordinate row',
            {**good_r, 'cost': data_parity_tidy(f=['a', 'a', 'b'], value=[1.0, 9.0, 2.0])},
            {**good_e, 'cost': pd.Series([1.0, 9.0, 2.0], index=pd.Index(['a', 'a', 'b'], name='f'))},
            # Which value applies is undefined, so neither lane may pick one.
            DataError,
        ),
        Case(
            'label the dimension does not have',
            {**good_r, 'cost': data_parity_tidy(f=['a', 'zz'], value=[1.0, 2.0])},
            {**good_e, 'cost': pd.Series({'a': 1.0, 'zz': 2.0})},
            # Present and unaddressable is a typo, not sparsity (#350).
            DataError,
        ),
        Case(
            'a null value',
            {**good_r, 'cost': data_parity_tidy(f=['a', 'b'], value=[1.0, None])},
            {**good_e, 'cost': pd.Series({'a': 1.0, 'b': None})},
            # A row claiming the coordinate while its value denies it says both at once.
            DataError,
        ),
        Case(
            'a NaN value',
            {**good_r, 'cost': data_parity_tidy(f=['a', 'b'], value=[1.0, float('nan')])},
            {**good_e, 'cost': pd.Series({'a': 1.0, 'b': float('nan')})},
            # The same gap, in the only spelling pandas has for one.
            DataError,
        ),
        Case(
            'labels holding a label twice',
            {**good_r, 'f': ['a', 'b', 'a']},
            {**good_e, 'f': ['a', 'b', 'a']},
            # A label's row is its position, so a second row gives it two.
            DataError,
        ),
        Case(
            'a gap in a bound',
            {**good_r, 'cap': data_parity_tidy(f=['a', 'b'], value=[5.0, None])},
            {**good_e, 'cap': pd.Series({'a': 5.0, 'b': None})},
            DataError,
        ),
    ]


CASES = _cases()


@pytest.fixture(scope='module')
def spec_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The linopy lane only takes a path, so the model has to hit disk once."""
    path = tmp_path_factory.mktemp('data-parity') / 'm.yaml'
    path.write_text(pyyaml.safe_dump(SPEC))
    return path


def _verdict_relational(path: Path, data: dict[str, Any]) -> type[Exception] | str:
    try:
        sps.solve(path, data)
    except DataError:
        return DataError
    return ACCEPTED


def _verdict_linopy(path: Path, data: dict[str, Any]) -> type[Exception] | str:
    try:
        m = specsolve_linopy.build(path, data)
        m.solve(solver_name='highs', output_flag=False)
    except DataError:
        return DataError
    return ACCEPTED


#: A relation whose target is a temporal dimension.
TEMPORAL_RELATION_SPEC = {
    'dimensions': {'g': {}, 'd': {'dtype': 'datetime', 'ordered': True}},
    'relations': {'day_of': {'key': 'g', 'values': 'd'}},
    'parameters': {'p_max': {'dims': ['g']}, 'cap': {'dims': ['d']}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'k': {'dims': ['d'], 'expression': 'sum(x, over=g, by=day_of[d]) <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x, over=g)'},
}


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


#: Five spellings of one day, as a caller holds them.
SPELLINGS = ['pandas-date', 'pandas-datetime64', 'polars-date', 'polars-datetime-ns', 'parquet-datetime-ns']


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


def _spec(dtype: str | None) -> dict[str, Any]:
    return {
        'dimensions': {'d': {} if dtype is None else {'dtype': dtype}},
        'parameters': {'cap': {'dims': ['d']}},
        'variables': {'x': {'dims': ['d'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
    }


def _sources(labels: pl.Series) -> dict[str, object]:
    return {'d': pl.DataFrame({'d': labels}), 'cap': pl.DataFrame({'d': labels, 'value': [1.0, 2.0]})}


MICROSECONDS = pl.Datetime('us')
ENUM = pl.Enum(['a', 'b'])
DAYS = [dt.date(2030, 1, 1), dt.date(2030, 1, 2)]

PORTS = raw_of(Path(__file__).parent / 'frozen' / 'models' / 'label_types_ports.yaml')


def _ports(**replaced: object) -> dict[str, object]:
    return {
        'unit': ['a', 'b'],
        'port': [0, 1],
        'home': pl.DataFrame({'unit': ['a', 'b'], 'port': [0, 1]}),
        'eff': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'port': [0, 1, 0, 1], 'value': 1.0}),
        'delay': pl.DataFrame({'unit': ['a'], 'port': [1], 'value': [1.0]}),
    } | replaced


class TestContract:
    class TestTheVerdictTable:
        @pytest.mark.parametrize('case', CASES, ids=lambda c: c.label)
        def test_both_lanes_reach_the_same_verdict(self, case: Case, spec_path: Path):
            """And it is the verdict the table names, not merely the same one."""
            relational = _verdict_relational(spec_path, case.relational)
            linopy_lane = _verdict_linopy(spec_path, case.linopy_lane)

            assert relational == case.verdict, f'{case.label}: relational lane'
            assert linopy_lane == case.verdict, f'{case.label}: linopy lane'

    class TestAHole:
        """A null in a parameter is refused where it sits, on both lanes."""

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
            """One source object, both lanes — the linopy lane asks at a different site per shape."""
            sources = {'f': ['a', 'b'], 'cost': holed, 'cap': data_parity_tidy(f=['a', 'b'], value=[5.0, 5.0])}

            both_lanes_refuse(spec_path, sources, match='no value')

    class TestADenseTable:
        @pytest.mark.parametrize(
            ('cap', 'refusal'),
            [
                pytest.param(
                    pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]).with_columns(
                        pl.col('t').cast(pl.Int32)
                    ),
                    'more than one row for a coordinate',
                    id='a-row-twice-under-a-column-of-another-dtype',
                ),
                pytest.param(
                    pl.concat([dense_sources_dense(), dense_sources_dense().tail(1)]),
                    'more than one row for a coordinate',
                    id='a-row-twice',
                ),
                pytest.param(
                    dense_sources_dense().with_columns(t=pl.when(pl.int_range(pl.len()) == 7).then(999).otherwise('t')),
                    "dimension 't' that are not labels of it: 999",
                    id='a-label-outside-an-integer-dimension',
                ),
            ],
        )
        def test_a_dense_table_of_sixty_thousand_rows_is_judged_as_a_small_one_is(self, cap, refusal):
            """PyPSA hands its spec millions of dense rows, checked by position in the product of their labels."""
            with pytest.raises(DataError, match=refusal):
                sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(cap))

        @pytest.mark.parametrize(
            ('cap', 'refusal'),
            [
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
        def test_a_dense_table_is_refused_as_a_small_one_is(self, cap, refusal):
            with pytest.raises(sps.errors.DataError, match=refusal):
                sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(cap))

    class TestADimensionlessParameterWithNoRow:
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
                assert run.oracle == pytest.approx(4.0), 'the x sum to their cap of 4'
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
                    _temporal_sources(labels=EVEN, cap=FINE, day_of=EVEN),
                    "parameter 'cap'",
                    'finer',
                    id='parameter-finer',
                ),
                pytest.param(
                    _temporal_sources(labels=EVEN, cap=EVEN, day_of=FINE),
                    "relation 'day_of'",
                    'finer',
                    id='relation-finer',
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
        def test_a_datetime_label_the_dimension_cannot_hold_is_refused_on_both_lanes(
            self, tmp_path, sources, owner, match
        ):
            """A cast that drops a nanosecond, or a compare across two clocks, is refused rather than made."""
            sentence = both_lanes_refuse(data_parity_written(tmp_path, TEMPORAL_RELATION_SPEC), sources, match=match)
            assert sentence.startswith(owner), 'the refusal names what carried the label'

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
                pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), pl.Int8, pl.Int8, id='an-int8'),
                pytest.param(
                    'str', pl.Series(['a', 'b'], dtype=pl.Categorical), pl.String, pl.Categorical, id='str-categorical'
                ),
                pytest.param(None, pl.Series(['a', 'b'], dtype=ENUM), pl.String, ENUM, id='enum'),
            ],
        )
        def test_any_width_encoding_or_unit_builds_and_the_tidy_keeps_it_but_for_str(self, dtype, labels, held, column):
            """A `str` dimension's labels are `String`; a parameter's column, and labels of another dtype, stay as given.

            A dimension comes back as its labels alone, with no position beside them (#2383).
            """
            sources = {'d': pl.DataFrame({'d': labels}), 'cap': pl.DataFrame({'d': labels, 'value': [1.0, 2.0]})}
            with sps.build(_spec(dtype), sources) as model:
                assert model.metrics().columns == 2, 'one column per label'
            tables = sps.tidy(_spec(dtype), sources)
            assert tables['d'].columns == ['d'], 'the labels alone, and no position stands beside them'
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
                    pl.DataFrame(schema={'unit': pl.String, 'port': pl.Null, 'value': pl.Float64}), id='empty-null'
                ),
                pytest.param(
                    pl.DataFrame({'unit': ['a'], 'port': pl.Series([1], dtype=pl.Int32), 'value': [1.0]}),
                    id='an-int32-row',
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

        @pytest.mark.parametrize(
            ('dtype', 'labels'),
            [
                pytest.param('datetime', pl.Series(DAYS), id='dates-under-datetime'),
                pytest.param('int', pl.Series([1, 2], dtype=pl.Int32), id='a-narrower-integer'),
                pytest.param('str', pl.Series(['a', 'b'], dtype=pl.Categorical), id='categorical-strings'),
                pytest.param('str', pl.Series(['a', 'b'], dtype=pl.Enum(['a', 'b'])), id='enum-strings'),
                pytest.param(
                    'datetime',
                    pl.Series([dt.datetime(2030, 1, 1), dt.datetime(2030, 1, 2)]).dt.cast_time_unit('ns'),
                    id='datetimes-in-nanoseconds',
                ),
            ],
        )
        def test_labels_the_declared_dtype_holds_build(self, dtype, labels):
            """Within a dtype any width, encoding or unit builds; a date under `datetime` is its day's first microsecond."""
            with sps.build(_spec(dtype), _sources(labels)) as model:
                assert model.metrics().columns == 2, 'one column per label'

        @pytest.mark.parametrize(
            ('dtype', 'labels', 'held', 'column'),
            [
                pytest.param(
                    None, pl.Series(['a', 'b'], dtype=pl.Categorical), pl.String, pl.Categorical, id='a-categorical'
                ),
                pytest.param(None, pl.Series(['a', 'b'], dtype=ENUM), pl.String, ENUM, id='an-enum'),
                pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), pl.Int8, pl.Int8, id='a-narrower-integer'),
                pytest.param(
                    'float', pl.Series([0.5, 1.5], dtype=pl.Float32), pl.Float32, pl.Float32, id='a-narrower-float'
                ),
                pytest.param('datetime', pl.Series(DAYS), MICROSECONDS, MICROSECONDS, id='dates'),
            ],
        )
        def test_the_tidy_returns_string_labels_as_strings_and_any_other_column_as_it_arrived(
            self, dtype, labels, held, column
        ):
            """A `str` dimension's labels are `String`; a parameter's column and labels of another `dtype` stay as given."""
            tables = sps.tidy(_spec(dtype), _sources(labels))
            assert tables['d'].schema['d'] == held, f'the labels of a `{dtype or "str"}` dimension'
            assert tables['cap'].schema['d'] == column, 'the column of a parameter over it'

        @pytest.mark.parametrize(
            'empty',
            [
                pytest.param(
                    pl.DataFrame(schema={'unit': pl.String, 'port': pl.String, 'value': pl.Float64}),
                    id='typed-as-strings',
                ),
                pytest.param(
                    pl.DataFrame(schema={'unit': pl.String, 'port': pl.Null, 'value': pl.Float64}), id='typed-as-null'
                ),
            ],
        )
        def test_an_empty_table_takes_its_labels_type(self, empty):
            """An empty table holds no label to misread, so its column is read in the labels' type."""
            with sps.build(
                PORTS, _ports(delay=pl.DataFrame(schema={'unit': pl.String, 'port': pl.Int64, 'value': pl.Float64}))
            ) as typed:
                expected = typed.metrics()
            with sps.build(PORTS, _ports(delay=empty)) as model:
                got = model.metrics()
            assert (got.columns, got.rows, got.nonzeros) == (expected.columns, expected.rows, expected.nonzeros), (
                'an empty table of another column type builds the model an empty table of the labels type does'
            )

    class TestWhatAParameterDtypeTakes:
        """A value column is one of the types its parameter's `dtype` names, an integer serving a `float` the one widening."""

        @pytest.mark.parametrize(
            ('dtype', 'values'),
            [
                pytest.param('float', pl.Series([1, 2], dtype=pl.UInt64), id='an-unsigned-integer-under-float'),
                pytest.param('int', pl.Series([1, 2], dtype=pl.Int8), id='a-narrow-integer-under-int'),
            ],
        )
        def test_a_value_column_the_declared_dtype_names_builds(self, dtype, values):
            """Any width the dtype names builds."""
            spec = _spec('str') | {'parameters': {'cap': {'dims': ['d'], 'dtype': dtype}}}
            with sps.build(spec, {'d': ['a', 'b'], 'cap': pl.DataFrame({'d': ['a', 'b'], 'value': values})}) as model:
                assert model.metrics().columns == 2, 'one column per label'

        @pytest.mark.parametrize(
            ('dtype', 'values'),
            [
                pytest.param('float', pl.Series([1, 2], dtype=pl.Int128), id='a-128-bit-integer-under-float'),
                pytest.param('int', pl.Series([1, 2], dtype=pl.Int128), id='a-128-bit-integer-under-int'),
                pytest.param('float', pl.Series([dt.datetime(2030, 1, 1)] * 2), id='datetimes-under-float'),
            ],
        )
        def test_a_value_column_the_declared_dtype_does_not_name_is_refused(self, dtype, values):
            """A 128-bit integer or a datetime is no parameter dtype, so the refusal suggests none."""
            spec = _spec('str') | {'parameters': {'cap': {'dims': ['d'], 'dtype': dtype}}}
            sources = {'d': ['a', 'b'], 'cap': pl.DataFrame({'d': ['a', 'b'], 'value': values})}
            with pytest.raises(DataError, match=f"is declared '{dtype}'") as refused:
                sps.build(spec, sources)
            assert 'dtype: datetime' not in str(refused.value), 'a parameter cannot declare datetime'

    class TestAStrLabelLeavesAsAString:
        @pytest.mark.parametrize(
            'encoding',
            [
                pytest.param(pl.Categorical, id='a-categorical'),
                pytest.param(pl.Enum(['b', 'a']), id='an-enum-in-the-other-order'),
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
            assert sps.read_inputs(tmp_path / 'a').sources['d'].collect_schema()['d'] == pl.String, (
                'the archived labels'
            )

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

        @pytest.mark.parametrize(
            'encoding',
            [
                pytest.param(pl.Categorical, id='categorical'),
                pytest.param(pl.Enum(['a', 'b', 'c']), id='an-enum-in-another-order-with-a-category-to-spare'),
            ],
        )
        def test_string_labels_with_a_dictionary_of_their_own_are_read_as_plain_strings(self, encoding):
            """A `Categorical` or an `Enum` encodes strings, and the labels are the strings, in row order (#2255)."""
            labels = pl.Series('d', ['b', 'a'], dtype=encoding)
            cap = pl.DataFrame({'d': ['a', 'b'], 'value': [1.0, 2.0]})
            with sps.solve(_spec(None), {'d': labels, 'cap': cap}) as result:
                primal = result.primal('x')
            assert primal.schema['d'] == pl.String, 'what leaves is what a caller can join against'
            assert primal.rows() == [('b', 2.0), ('a', 1.0)], 'each label in the order of its row, at its own cap'


class TestRefusals:
    class TestAHole:
        """A null in a parameter is refused where it sits, on both lanes."""

        def test_a_hole_is_named_where_it_sits_rather_than_as_a_divisor(self, spec_path: Path):
            """`x * cost` divides by nothing, so a gap in `cost` is refused at attach as a gap."""
            labels = {'f': ['a', 'b']}
            holed = {
                **labels,
                'cost': data_parity_tidy(f=['a', 'b'], value=[1.0, None]),
                'cap': data_parity_tidy(f=['a', 'b'], value=[5.0, 5.0]),
            }
            linopy_lane = {**labels, 'cost': pd.Series({'a': 1.0, 'b': None}), 'cap': pd.Series({'a': 5.0, 'b': 5.0})}

            with pytest.raises(DataError, match="parameter 'cost'") as relational_error:
                sps.build(spec_path, holed).close()
            with pytest.raises(DataError, match="parameter 'cost'") as linopy_error:
                specsolve_linopy.build(spec_path, linopy_lane)

            assert 'divisor' not in str(relational_error.value), (
                'the message names the gap, not a divisor the model has not got'
            )
            assert 'f=b' in str(relational_error.value), 'and names the coordinate the gap sits at'
            assert str(relational_error.value) == str(linopy_error.value), 'one defect, one sentence'


class TestEdgeCases:
    class TestTheVerdictTable:
        def test_the_table_covers_both_verdicts(self):
            """A table drifted to one verdict would still pass every assertion above."""
            verdicts = {c.verdict for c in CASES}
            assert verdicts == {ACCEPTED, DataError}, f'expected both verdicts to be exercised; got {verdicts}'

    class TestADenseTable:
        def test_a_dense_table_with_one_row_per_coordinate_builds(self):
            with sps.build(DENSE_SOURCES_SPEC, dense_sources_sources(dense_sources_dense())) as model:
                assert model.metrics().columns == 60_000, 'one column per row of `cap`'
