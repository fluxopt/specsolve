"""A folder of archives is one warehouse: ``docs/howto/warehouse.md`` runs here, and every table globs to one schema."""

from __future__ import annotations

import contextlib
import re
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import named_spec, with_dimension

PAGE = Path(__file__).resolve().parent.parent / 'docs' / 'howto' / 'warehouse.md'

#: mathspec advises a dimension with members that only an output expression reads as never used.
pytestmark = pytest.mark.filterwarnings("ignore:dimension 'connection' is never used")

SPEC = named_spec('warehouse_every_table')

GENERATORS = ['wind', 'gas', 'coal']
BUSES = ['north', 'south']


def _sources(periods=4, scale=1.0, **columns):
    """``SPEC``'s data over *periods* steps, load times *scale*; ``wind`` connects to two buses, ``coal`` moves zone."""
    steps = range(periods)
    load = {'t': [s for s in steps for _ in BUSES], 'bus': BUSES * periods}
    gen_t = pl.DataFrame(
        {
            'generator': GENERATORS * periods,
            't': [s for s in steps for _ in GENERATORS],
            'zone': [z for s in steps for z in ('z1', 'z2', 'z1' if s % 2 else 'z2')],
        }
    )
    return {
        't': list(steps), 'generator': GENERATORS, 'bus': BUSES, 'line': ['l1'], 'zone': ['z1', 'z2'],
        'generator.bus': pl.DataFrame({'generator': GENERATORS, 'bus': ['north', 'south', 'south']}),
        'gen_t': gen_t.select('generator', 't'), 'gen_t.zone': gen_t,
        'connection': pl.DataFrame({'generator': ['wind', 'wind', 'gas', 'coal'], 'bus': BUSES * 2}),
        'line.bus0': pl.DataFrame({'line': ['l1'], 'bus0': ['north']}),
        'line.bus1': pl.DataFrame({'line': ['l1'], 'bus1': ['south']}),
        'p_max': pl.DataFrame({'generator': GENERATORS, 'value': [15.0, 40.0, 40.0]}),
        'cost': pl.DataFrame({'generator': GENERATORS, 'value': [0.0, 50.0, 30.0]}),
        'load': pl.DataFrame({**load, 'value': [scale * (10.0 + s) for s in steps for _ in BUSES], **columns}),
        'zone_cap': pl.DataFrame({'zone': ['z1', 'z2'], 'value': [100.0, 100.0]}),
    }  # fmt: skip


def _by_scenario():
    """``_sources`` over two scenarios of the load."""
    scaled = [_sources(scale=scale, scenario=[name] * 8)['load'] for name, scale in (('low', 0.5), ('high', 1.5))]
    return {**_sources(), 'scenario': ['low', 'high'], 'load': pl.concat(scaled)}


#: What the page's first block takes from its reader: a spec, that spec over scenarios, and data for each run.
GIVEN = {
    'spec': SPEC,
    'sources': _sources(),
    'peak': _sources(scale=1.5),
    'scenario_spec': with_dimension(SPEC, 'scenario', 'load'),
    'by_scenario': _by_scenario(),
}

#: The runs the page writes, each in a folder ``run=<name>``, in the order a sorted glob returns them.
RUNS = ['base', 'peak', 'rolling', 'scenarios']

_FENCE = re.compile(
    r'^(?P<marker><!--[^\n]*-->\n)?```(?P<lang>python|sql)\n(?P<code>.*?)^```$', re.DOTALL | re.MULTILINE
)


def _blocks():
    """``(language, code, runs)`` for each python and sql fence on the page, in page order."""
    unrun = '<!-- warehouse: not run'
    return [
        (m['lang'], m['code'], not (m['marker'] or '').startswith(unrun)) for m in _FENCE.finditer(PAGE.read_text())
    ]


@pytest.fixture(scope='module')
def page(tmp_path_factory):
    """The folder the page writes and the namespace its blocks leave, every block run in order, sql through polars."""
    under = tmp_path_factory.mktemp('warehouse')
    namespace = {'__name__': '__warehouse__', **GIVEN, 'longer': _sources(periods=8)}
    with contextlib.chdir(under):
        for language, code, runs in _blocks():
            if runs and language == 'python':
                exec(compile(code, str(PAGE), 'exec'), namespace)
            elif runs:
                namespace.setdefault('sql_results', []).append(pl.SQLContext().execute(code, eager=True))
    return under / 'runs', namespace


@pytest.fixture(scope='module')
def runs(page):
    return page[0]


def _disagreements(under):
    """``member: column dtype`` for every column under *under* of an unsigned, nested, ns or non-UTC datetime type."""

    def disagreed_on(dtype):
        zoned = isinstance(dtype, pl.Datetime) and (dtype.time_unit == 'ns' or dtype.time_zone not in (None, 'UTC'))
        return dtype.is_unsigned_integer() or dtype.is_nested() or zoned

    return [
        f'{file.relative_to(under)}: {column} {dtype}'
        for file in sorted(under.rglob('*.parquet'))
        for column, dtype in pl.read_parquet_schema(file).items()
        if disagreed_on(dtype)
    ]


_RECORD = ['status', 'termination_condition', 'objective', 'has_primal', 'dual_bound', 'optimality_gap', 'solved_at']
_PROVENANCE = ['solver', 'solver_version', 'solver_options', 'specsolve_version', 'mathspec_version']
_PHASES = ['load', 'tidy', 'attach', 'build', 'handoff', 'solve', 'readback', 'write', 'archive']
_SLICE = {'slice_axis': pl.String, 'slice': pl.String}
_FLOAT = {'objective', 'dual_bound', 'optimality_gap'}

#: Every table a warehouse globs that has one schema across every kind of run.
STRICT = {
    'answer/record.parquet': {
        **{c: pl.Float64 if c in _FLOAT else pl.Boolean if c == 'has_primal' else pl.String for c in _RECORD},
        'solved_at': pl.Datetime('us', 'UTC'), **_SLICE, **dict.fromkeys(_PROVENANCE, pl.String),
    },
    'answer/metrics.parquet': {
        **dict.fromkeys(['columns', 'rows', 'nonzeros', 'solves', 'solver_instances'], pl.Int64),
        **{f'{phase}_seconds': pl.Float64 for phase in _PHASES}, **_SLICE,
    },
    'catalog.parquet': dict.fromkeys(
        ['path', 'name', 'kind', 'description', 'dtype', 'column', 'dim'], pl.String
    ),
    'sources/generator.parquet': {'generator': pl.String},
    'sources/p_max.parquet': {'generator': pl.String, 'value': pl.Float64},
    'sources/generator.bus.parquet': {'generator': pl.String, 'bus': pl.String},
    'sources/connection.parquet': {'generator': pl.String, 'bus': pl.String},
    'sources/line.bus0.parquet': {'line': pl.String, 'bus0': pl.String},
}  # fmt: skip


def _globs(member):
    """*member* as the files that hold it: the one a solve writes, and under ``answer/`` a sweep's one per slice."""
    return [member, member.removesuffix('.parquet') + '/*.parquet'] if member.startswith('answer/') else [member]


def _stacked(runs, member, schema=None):
    """*member* of every run as one table, with the ``run`` its folder names; read under *schema* where the files must hold exactly that."""
    named = {'hive_partitioning': True, 'hive_schema': {'run': pl.String}}
    return pl.concat([pl.scan_parquet(runs / '*' / glob, schema=schema, **named).collect() for glob in _globs(member)])


#: ``p`` across the folder: each sweep adds its key.
P_UNION = {
    'scenario': pl.String,
    't_start': pl.Int64,
    't': pl.Int64,
    'generator': pl.String,
    'value': pl.Float64,
    'run': pl.String,
}


def _value_table(runs: Path, name: str = 'p') -> pl.DataFrame:
    """One answer table across every run, unioned by column name."""
    files = sorted([*runs.glob(f'*/answer/primal/{name}.parquet'), *runs.glob(f'*/answer/primal/{name}/*.parquet')])
    return pl.concat([pl.read_parquet(file, hive_partitioning=True) for file in files], how='diagonal')


HOURS = [datetime(2026, 1, 1, hour) for hour in range(3)]


class TestContract:
    class TestThePage:
        def test_every_block_on_the_page_runs_but_the_ones_it_says_do_not_and_writes_one_folder(self, page):
            """Two single solves, a scenario sweep and a rolling horizon, every column a type every reader agrees on."""
            runs, namespace = page
            unrun = [code.splitlines()[0] for _, code, ran in _blocks() if not ran]
            assert len(unrun) == 3, (
                f'only the two DuckDB-only blocks and the Delta Lake one are shown and not run: {unrun}'
            )
            assert sorted(path.name for path in runs.iterdir()) == [f'run={name}' for name in RUNS], (
                'two solves, a scenario sweep and a rolling one'
            )
            assert namespace['moved'] == ['load'], 'base and peak differ in their load alone'
            assert namespace['sql_results'], 'the sql blocks ran'
            assert not _disagreements(runs), 'a column of a type readers disagree on'

    class TestOneGlobOneSchema:
        @pytest.mark.parametrize('member', sorted(STRICT), ids=str)
        def test_one_table_reads_every_run_under_one_strict_schema(self, member, runs):
            """A column added, dropped or retyped in one kind of run fails the read, as it fails a warehouse."""
            table = _stacked(runs, member, STRICT[member])
            assert table['run'].unique().sort().to_list() == RUNS, 'every run is in the one table'
            if member.startswith('answer/'):
                assert table.select('run', 'slice_axis', 'slice').sort('run', 'slice').rows() == [
                    ('base', None, None), ('peak', None, None), ('rolling', 't_start', '0'), ('rolling', 't_start', '4'),
                    ('scenarios', 'scenario', 'high'), ('scenarios', 'scenario', 'low'),
                ], 'one row per solve and per slice, the slice named as text and null for a single solve'  # fmt: skip

        def test_a_value_table_unions_by_name_across_kinds_of_run(self, runs: Path) -> None:
            """A union by name has exactly the columns the runs add."""
            union = _value_table(runs)
            assert union.select(sorted(union.columns)).schema == pl.Schema(dict(sorted(P_UNION.items()))), (
                'the union of p is t, generator and value, plus the key of each sweep'
            )

    class TestTheWarehouseJoins:
        def test_a_value_table_joins_its_dimension_tables_on_run_and_label(self, runs: Path) -> None:
            """Every row of every run finds its label in its own run's table, and only there."""
            p = _value_table(runs)
            generators = _stacked(runs, 'sources/generator.parquet')
            assert generators.select('run', 'generator').is_duplicated().sum() == 0, 'run and label is a key'
            assert generators['generator'].is_duplicated().any(), 'and the label alone is not one across runs'
            stray = p.join(generators, on=['run', 'generator'], how='anti')
            assert stray.is_empty(), 'every generator of the answer is a label of its run'

            held = sorted(runs.glob('*/sources/t.parquet'))
            steps = pl.concat([pl.read_parquet(file, hive_partitioning=True) for file in held])
            assert p.join(steps, on=['run', 't'], how='anti').is_empty(), 'every step is a label of its run'
            assert sorted(file.parent.parent.name for file in held) == [f'run={name}' for name in RUNS], (
                'every run holds the labels of t, a rolling horizon the whole of it'
            )

        def test_a_value_table_joins_the_record_on_the_run(self, runs: Path) -> None:
            """A run's objective reaches each of its rows, and a sweep's through its slice."""
            record = _stacked(runs, 'answer/record.parquet')
            single = record.filter(pl.col('slice').is_null())
            joined = _value_table(runs).join(single.select('run', 'objective'), on='run')
            assert sorted(joined['run'].unique()) == ['base', 'peak'], 'a single solve has one record row'
            sweeps = record.filter(pl.col('slice').is_not_null()).group_by('run').agg(pl.col('slice').sort())
            assert sorted(sweeps.rows()) == [
                ('rolling', ['0', '4']),
                ('scenarios', ['high', 'low']),
            ], 'a sweep has one record row per slice, named in slice as text'

        def test_a_mapping_joins_on_run_and_its_subject(self, runs: Path) -> None:
            """Output per bus, through ``generator.bus``, balances the load less what the line moves."""
            sited = _stacked(runs, 'sources/generator.bus.parquet')
            p = _value_table(runs).filter(run='base')
            per_bus = p.join(sited, on=['run', 'generator']).group_by('t', 'bus').agg(pl.col('value').sum())
            flow = pl.read_parquet(runs / 'run=base' / 'answer' / 'primal' / 'f.parquet')
            load = pl.read_parquet(runs / 'run=base' / 'sources' / 'load.parquet')
            balance = (
                load.join(per_bus, on=['t', 'bus'], suffix='_made')
                .join(flow.select('t', pl.col('value').alias('flow')), on='t')
                .with_columns(moved=pl.when(pl.col('bus') == 'north').then(-pl.col('flow')).otherwise(pl.col('flow')))
            )
            assert (balance['value_made'] + balance['moved'] - balance['value']).abs().max() < 1e-9, (
                'the join through generator.bus reproduces the balance the model met, to solver precision'
            )

        def test_a_total_through_a_dimension_with_members_counts_a_member_once_per_tuple_it_is_in(
            self, runs: Path
        ) -> None:
            """``reach`` gives each bus every connected generator's output, so its total counts ``wind`` twice."""
            p = pl.read_parquet(runs / 'run=base' / 'answer' / 'primal' / 'p.parquet')
            reach = pl.read_parquet(runs / 'run=base' / 'answer' / 'expression' / 'reach.parquet')
            wind = p.filter(pl.col('generator') == 'wind')['value'].sum()
            assert wind > 0, 'wind runs, so counting it twice shows'
            assert reach['value'].sum() == pytest.approx(p['value'].sum() + wind, rel=1e-9), (
                'the sum of reach over buses is the total output plus wind once more, wind being connected to both buses'
            )

    class TestTheTypesEveryReaderAgreesOn:
        @pytest.mark.parametrize(
            ('labels', 'weight', 'written'),
            [
                pytest.param(pl.Series([0, 1, 2], dtype=pl.UInt32), pl.Int64, pl.Int64, id='unsigned-labels'),
                pytest.param(pl.Series([0, 1, 2]), pl.UInt8, pl.Int64, id='an-unsigned-value'),
                pytest.param(pl.Series(HOURS, dtype=pl.Datetime('ns')), pl.Int64, pl.Datetime('us'), id='nanosecond-labels'),
                pytest.param(
                    pl.Series(HOURS, dtype=pl.Datetime('us', 'Europe/Berlin')), pl.Int64, pl.Datetime('us', 'UTC'),
                    id='labels-in-a-time-zone',
                ),
            ],
        )  # fmt: skip
        def test_an_archive_writes_a_source_of_a_type_readers_disagree_on_as_one_they_agree_on(
            self, labels, weight, written, tmp_path
        ):
            """Each of these reached ``sources/`` and ``answer/`` as it arrived."""
            spec = named_spec(
                'over_t_datetime' if labels.dtype.is_temporal() else 'over_t',
                {
                    'parameters': {'load': {'dims': ['t']}, 'weight': {'dims': ['t'], 'dtype': 'int'}},
                    'constraints': {'covered': {'dims': ['t'], 'expression': 'x >= load'}},
                    'objective': {'expression': 'sum(x * weight)'},
                },
            )
            steps = labels.alias('t')
            sources = {
                't': steps.to_frame(),
                'load': pl.DataFrame({'t': steps, 'value': [1.0, 2.0, 3.0]}),
                'weight': pl.DataFrame({'t': steps, 'value': pl.Series([1, 2, 3], dtype=weight)}),
            }
            with sps.solve(spec, sources, archive=tmp_path / 'run') as result:
                live = result.primal('x')
            assert not _disagreements(tmp_path / 'run'), 'a column of a type readers disagree on'
            archived = pl.read_parquet(tmp_path / 'run' / 'answer' / 'primal' / 'x.parquet')
            assert archived['t'].dtype == written
            assert archived['t'].to_list() == live['t'].cast(written).to_list(), 'the same labels, as the same instants'
