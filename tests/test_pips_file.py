"""``.pips`` writes a model in PIPS-IPM++'s parquet format, cut into blocks, and `Model.read_solution` reads its solution back.

HiGHS stands in for PIPS: it loads the written files, solves them, and leaves
``solution/`` beside them as ``pipsipmpp`` 0.1.1 does, whose signs and columns
a run of PIPS on two processes gave. No run of PIPS is in this suite.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import mathspec
import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.helpers import EXAMPLES_DIR, PORT_REFERENCES, named_spec, port_sources, port_spec
from tests.models import (
    BUSY_DISPATCH,
    DISPATCH,
    LP,
    MAX,
    MIP,
    NO_ROWS,
    QUADRATIC_COST,
    SOS_DATA,
    STORAGE,
    Model,
    sos_spec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mathspec import Spec

PARTS = ('amat', 'cols', 'rows', 'scalar')

#: ``examples/blocks/``: a capacity no snapshot indexes, a level that reads the one before it, and a budget over the horizon.
STORAGE_SPEC = EXAMPLES_DIR / 'blocks' / 'storage.yaml'
_SNAPSHOTS = pl.read_csv(EXAMPLES_DIR / 'blocks' / 'snapshots.csv')
STORAGE_DATA = {
    'snapshot': _SNAPSHOTS['snapshot'],
    'load': _SNAPSHOTS.select('snapshot', value='load'),
    'price': _SNAPSHOTS.select('snapshot', value='price'),
}

#: A loose row from each side, and an equality after them with a dual of its own.
LOOSE = Model(
    'loose',
    named_spec(
        'over_t',
        {
            'parameters': {'need': {'dims': ['t']}},
            'variables': {'y': {'dims': ['t']}},
            'constraints': {
                'meet': {'dims': ['t'], 'expression': 'x >= need'},
                'below': {'dims': ['t'], 'expression': 'x <= 8'},
                'tie': {'dims': ['t'], 'expression': 'y == 2 * x'},
                'above': {'dims': ['t'], 'expression': 'y >= 0 - 5'},
            },
            'objective': {'expression': 'sum(x) + sum(4 * y)'},
        },
    ),
    {'t': range(4), 'need': pl.DataFrame({'t': range(4), 'value': [3.0, 1.0, 4.0, 2.0]})},
    unique_duals=True,
)

#: Each linear model that has one optimum, and the cut it is written in.
CUT = [
    pytest.param(LP, ('t', 3), id='lp'),
    pytest.param(MAX, ('t', 2), id='maximized'),
    pytest.param(NO_ROWS, ('t', 2), id='no-rows'),
    pytest.param(DISPATCH, ('snapshot', 2), id='dispatch'),
    pytest.param(BUSY_DISPATCH, ('snapshot', 4), id='busy-dispatch'),
    pytest.param(STORAGE, ('snapshot', 3), id='a-block-per-snapshot'),
    pytest.param(LOOSE, ('t', 2), id='loose-rows'),
]

#: What each vector is called by the ``pipsipmpp`` package, and by PIPS-IPM++'s own tool.
SPELLINGS = [
    pytest.param(('primal', 'dual_eq', 'dual_ineq'), id='as-the-package-names-it'),
    pytest.param(('level', 'dual', 'dual'), id='as-the-tool-names-it'),
]

#: A model whose bounds, right side and price are all data: `x` is 3 at every `t`.
FED = named_spec(
    'over_t',
    {
        'parameters': {name: {'dims': ['t']} for name in ('least', 'most', 'need', 'price')},
        'variables': {'x': {'bounds': {'lower': 'least', 'upper': 'most'}}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'x >= need'}},
        'objective': {'expression': 'sum(x * price)'},
    },
)

#: `x` has a floor and no bound, and `y` neither, nor a row or a cost.
FREE = named_spec(
    'over_t',
    {
        'variables': {'x': {'bounds': None}, 'y': {'dims': ['t']}},
        'constraints': {'floor': {'dims': ['t'], 'expression': 'x >= 0 - 2'}},
    },
)


def _fed(count: int = 4, **changed: float) -> dict[str, Any]:
    """The data of ``FED`` over *count* labels, with each of *changed* at its new value."""
    numbers = {'least': 1.0, 'most': 10.0, 'need': 3.0, 'price': 1.0} | changed
    return {'t': range(count)} | {
        name: pl.DataFrame({'t': range(count), 'value': [value] * count}) for name, value in numbers.items()
    }


def _parts(path: Path) -> dict[str, pl.DataFrame]:
    """The four tables written for *path*, by part."""
    return {part: pl.read_parquet(path.with_name(f'{path.name}.{part}.parquet')) for part in PARTS}


def _solved_by_highs(path: Path) -> tuple[float, np.ndarray, np.ndarray]:
    """The files at *path* solved as they state the model, minimized: the objective, the primal and the duals."""
    import highspy

    parts = _parts(path)
    entries, columns, rows, stated = (parts[part] for part in PARTS)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = columns.height, rows.height
    lp.col_cost_ = columns['cost'].to_numpy() * stated['objcoef'].item()
    lp.offset_ = stated['objconst'].item()
    lp.col_lower_, lp.col_upper_ = columns['lower'].to_numpy(), columns['upper'].to_numpy()
    lp.row_lower_, lp.row_upper_ = rows['lower'].to_numpy(), rows['upper'].to_numpy()
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.concatenate([[0], np.cumsum(np.bincount(entries['row'], minlength=rows.height))])
    lp.a_matrix_.index_, lp.a_matrix_.value_ = entries['col'].to_numpy(), entries['value'].to_numpy()
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.passModel(lp)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, 'the files hold a model with an optimum'
    solution = h.getSolution()
    return h.getObjectiveValue(), np.array(solution.col_value), np.array(solution.row_dual)


def _solve(path: Path, spelled: tuple[str, str, str] = ('primal', 'dual_eq', 'dual_ineq'), **stated: object) -> Path:
    """Leave the solution of the files at *path* in ``solution/`` as PIPS does, the manifest saying *stated*; that folder."""
    objective, primal, dual = _solved_by_highs(path)
    rows = _parts(path)['rows']
    equality = (rows['lower'] == rows['upper']).to_numpy()
    folder = path.parent / 'solution'
    folder.mkdir(exist_ok=True)
    column, *row = spelled
    pl.DataFrame({'index': np.arange(len(primal))[::-1], column: primal[::-1]}).write_parquet(
        folder / 'variables.parquet'
    )
    for kind, name, chosen in zip(('equalities', 'inequalities'), row, (equality, ~equality), strict=True):
        pl.DataFrame({'index': np.flatnonzero(chosen), name: dual[chosen]}).write_parquet(folder / f'{kind}.parquet')
    outcome = {'problem': path.name, 'status': 0, 'status_name': 'SUCCESSFUL_TERMINATION', 'objective': objective}
    (folder / 'manifest.json').write_text(json.dumps(outcome | stated))
    return folder


def _assert_partitioned(path: Path) -> None:
    """Every row stands where the columns it reads say, and the manifest counts what the tables hold."""
    parts = _parts(path)
    manifest = json.loads(path.with_name(f'{path.name}.manifest.json').read_text())
    linking = manifest['n_blocks'] + 1
    columns = parts['cols'].select(pl.row_index('col').cast(pl.UInt32), of='partition')
    read = parts['amat'].join(columns, on='col').filter(pl.col('of') > 1).group_by('row').agg(pl.col('of').unique())
    expected = {row: blocks[0] if len(blocks) == 1 else linking for row, blocks in read.select('row', 'of').iter_rows()}
    written = parts['rows']['partition'].to_list()
    assert written == [expected.get(row, 1) for row in range(len(written))], (
        'a row that reads one block is in it, one that reads several is linking, and one that reads none is in the border'
    )
    counted = parts['rows'].select('partition', equality=pl.col('lower') == pl.col('upper'))
    assert manifest['linking_partitions'] == [linking], 'the linking rows have the partition after the last block'
    assert [block['partition'] for block in manifest['blocks']] == list(range(1, linking)), (
        'the manifest lists the border and then each block in order'
    )
    for block in manifest['blocks']:
        at = pl.col('partition') == block['partition']
        assert block['n'] == parts['cols'].filter(at).height, 'n counts the columns of the block'
        assert block['my'] == counted.filter(at, pl.col('equality')).height, 'my counts its equality rows'
        assert block['mz'] == counted.filter(at, ~pl.col('equality')).height, 'mz counts its inequality rows'
    tied = counted.filter(pl.col('partition') == linking)['equality']
    assert {(block['myl'], block['mzl']) for block in manifest['blocks']} == {(tied.sum(), (~tied).sum())}, (
        'every block states how many equality and inequality rows link the blocks'
    )


class TestContract:
    class TestTheFilesAreTheModelCutIntoBlocks:
        @pytest.mark.parametrize(('model', 'blocks'), CUT)
        def test_the_files_solve_to_the_optimum_of_the_model(
            self, model: Model, blocks: tuple[str, int], tmp_path: Path
        ) -> None:
            """A maximized objective is stated negated, so its optimum is too (#2409)."""
            path = sps.write(*model.inputs, tmp_path / 'model.pips', blocks=blocks)
            _assert_partitioned(path)
            objective, *_ = _solved_by_highs(path)
            sign = _parts(path)['scalar']['objcoef'].item()
            assert sign * objective == pytest.approx(sps.solve(*model.inputs).objective, rel=1e-9), (
                'the files solve to the optimum of the model solved directly, to 1e-9'
            )

        def test_a_store_cut_into_three_blocks(self, tmp_path: Path) -> None:
            """The rows of the border are the ones that link two blocks, not every row the ``.dec`` file puts there (#2409)."""
            path = sps.write(STORAGE_SPEC, STORAGE_DATA, tmp_path / 'store.pips', names=True, blocks=('snapshot', 3))
            assert path == tmp_path / 'store.pips', 'write hands back the stem, which pipsipmpp takes as it is'
            parts = _parts(path)
            columns, rows = (dict(parts[part].select('name', 'partition').iter_rows()) for part in ('cols', 'rows'))
            assert {name: at for name, at in columns.items() if at == 1} == {'cap()': 1}, (
                'the capacity no snapshot indexes is the one column of the border'
            )
            assert {name for name, at in rows.items() if at == 5} == {'budget()', 'level(2)', 'level(4)'}, (
                'the budget, and the level at the first snapshot of the second and the third block, link the blocks'
            )
            assert [rows[f'room({t})'] for t in range(6)] == [2, 2, 3, 3, 4, 4], (
                'two snapshots a block, a row that also reads the capacity included'
            )

        @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
        def test_every_linear_reference_model_is_cut_along_each_dimension(self, name: str, tmp_path: Path) -> None:
            """The corpus at its own sizes, cut in two along every dimension with two labels or more (#2409)."""
            spec, sources = mathspec.to_spec(port_spec(name)).expand(), port_sources(name)
            tidy = sps.tidy(spec, sources)
            with sps.build(spec, sources) as model:
                try:
                    model.check_sink('.pips')
                except SpecsolveError as refused:
                    assert 'binary or integer variables' in str(refused), 'a linear model is not refused'
                    pytest.skip(f'{name} is mixed-integer, which .pips refuses')
                for dimension, declared in sps.check(spec).dimensions.items():
                    if len(tidy[declared.alias or dimension]) >= 2:
                        _assert_partitioned(model.write(tmp_path / f'{dimension}.pips', blocks=(dimension, 2)))

    class TestASolutionReadsBackAsTheAnswerOfTheModel:
        @pytest.mark.parametrize('spelled', SPELLINGS)
        @pytest.mark.parametrize(('model', 'blocks'), CUT)
        def test_every_quantity_is_what_a_solve_answers(
            self, model: Model, blocks: tuple[str, int], spelled: tuple[str, str, str], tmp_path: Path
        ) -> None:
            """The objective, the duals and the reduced costs of a maximized model come back in the model's own sense (#2409)."""
            outputs = {'activity', 'reduced_cost', 'slack'}
            entries = sps.check(model.spec)
            kinds: Mapping[str, Mapping[str, object]] = {
                'primal': entries.variables,
                'activity': entries.constraints,
                'slack': entries.constraints,
            }
            if model.unique_duals:
                kinds |= {'dual': entries.constraints, 'reduced_cost': entries.variables}
            with sps.build(*model.inputs) as built:
                _solve(built.write(tmp_path / 'model.pips', blocks=blocks), spelled)
                read = built.read_solution(tmp_path / 'model.pips', outputs=outputs)
                solved = built.solve(outputs=outputs)
                assert read.termination_condition == 'optimal'
                assert read.objective == pytest.approx(solved.objective, rel=1e-9), 'the optimum agrees to 1e-9'
                for kind, names in kinds.items():
                    for name in names:
                        ours, theirs = getattr(read, kind)(name), getattr(solved, kind)(name)
                        assert ours.drop('value').equals(theirs.drop('value')), f'{kind} of {name}: one table shape'
                        assert ours['value'].to_list() == pytest.approx(theirs['value'].to_list(), abs=1e-7), (
                            f'the {kind} of {name} agrees to 1e-7'
                        )

        @pytest.mark.parametrize(
            ('status', 'wording', 'condition'),
            [
                pytest.param(2, 'MAX_ITS_EXCEEDED', 'iteration_limit', id='an-iteration-limit'),
                pytest.param(3, 'TIMELIMIT', 'time_limit', id='a-time-limit'),
                pytest.param(9, 'SLOW_CONVERGENCE', 'suboptimal', id='slow-convergence'),
            ],
        )
        def test_a_solve_that_stopped_early_says_so(
            self, status: int, wording: str, condition: str, tmp_path: Path
        ) -> None:
            with sps.build(FED, _fed()) as model:
                _solve(model.write(tmp_path / 'x.pips', blocks=('t', 2)), status=status, status_name=wording)
                read = model.read_solution(tmp_path / 'x.pips')
            assert (read.termination_condition, read.has_primal) == (condition, True), 'its values are still read'

        def test_a_model_built_again_reads_it_and_the_result_names_pips(self, tmp_path: Path) -> None:
            """The solve ran elsewhere, so the result names no version, options or timings it does not know."""
            _solve(sps.write(FED, _fed(), tmp_path / 'x.pips', blocks=('t', 2)))
            with sps.build(FED, _fed()) as model:
                read = model.read_solution(tmp_path / 'x.pips')
            assert read.primal('x')['value'].to_list() == pytest.approx([3.0] * 4), 'the need at every label'
            assert read.evaluate('sum(x)')['value'].item() == pytest.approx(12.0), 'an expression reads the solution'
            provenance = read.provenance
            assert (provenance.solver, provenance.solver_version, provenance.solver_options) == ('pips', None, None), (
                'the solution says which solver wrote it and nothing of its version or options'
            )
            assert read.metrics is None, 'no solve of this process is timed'
            with pytest.raises(SpecsolveError, match='records no solver settings'):
                _ = read.solver_settings


class TestRefusals:
    class TestAModelPipsCannotTake:
        def test_a_write_without_blocks_writes_nothing(self, tmp_path: Path) -> None:
            with pytest.raises(SpecsolveError, match=r"a \.pips file holds a model cut into blocks.*blocks=\('snap"):
                sps.write(FED, _fed(), tmp_path / 'x.pips')
            assert list(tmp_path.iterdir()) == [], 'a refused write leaves no file behind'

        @pytest.mark.parametrize(
            ('inputs', 'says'),
            [
                pytest.param(MIP.inputs, 'binary or integer variables', id='integrality'),
                pytest.param(QUADRATIC_COST.inputs, 'a quadratic objective', id='a-quadratic-objective'),
                pytest.param((sos_spec(1), SOS_DATA), 'special-ordered sets', id='a-set'),
            ],
        )
        def test_a_model_that_is_not_linear_is_refused_and_a_set_is_not_sent_to_binaries(
            self, inputs: tuple[Any, dict[str, Any]], says: str
        ) -> None:
            """A set written out has binaries, which PIPS refuses as well."""
            with sps.build(*inputs) as model, pytest.raises(SpecsolveError, match=says) as refused:
                model.check_sink('.pips')
            assert 'expand()' not in str(refused.value), 'the way past a missing set is no way past .pips'

    class TestASolutionThatIsNotOfThisModel:
        def test_none_is_there(self, tmp_path: Path) -> None:
            with (
                sps.build(FED, _fed()) as model,
                pytest.raises(SpecsolveError, match=r'no solution of x\.pips.*PIPS writes none for a model it finds'),
            ):
                model.read_solution(model.write(tmp_path / 'x.pips', blocks=('t', 2)))

        def test_another_model_of_the_folder_was_solved_last(self, tmp_path: Path) -> None:
            with sps.build(FED, _fed()) as model:
                model.write(tmp_path / 'x.pips', blocks=('t', 2))
                _solve(model.write(tmp_path / 'y.pips', blocks=('t', 2)))
                with pytest.raises(SpecsolveError, match=r'the solution of y\.pips, not of x\.pips'):
                    model.read_solution(tmp_path / 'x.pips')

        @pytest.mark.parametrize(
            ('status', 'wording'),
            [pytest.param(4, 'INFEASIBLE', id='infeasible'), pytest.param(10, 'NUMERICAL', id='numerical')],
        )
        def test_the_solve_left_nothing_to_read(self, status: int, wording: str, tmp_path: Path) -> None:
            with sps.build(FED, _fed()) as model:
                _solve(model.write(tmp_path / 'x.pips', blocks=('t', 2)), status=status, status_name=wording)
                with pytest.raises(SpecsolveError, match=f'PIPS ended x.pips with {wording}'):
                    model.read_solution(tmp_path / 'x.pips')

        def test_a_model_of_another_size(self, tmp_path: Path) -> None:
            _solve(sps.write(FED, _fed(4), tmp_path / 'x.pips', blocks=('t', 2)))
            with (
                sps.build(FED, _fed(5)) as model,
                pytest.raises(SpecsolveError, match='holds 4 columns and 4 rows, and this model has 5 and 5'),
            ):
                model.read_solution(tmp_path / 'x.pips')

        @pytest.mark.parametrize(
            'changed',
            [
                pytest.param({'need': 4.0}, id='a-row'),
                pytest.param({'least': 5.0}, id='a-lower-bound'),
                pytest.param({'most': 2.0}, id='an-upper-bound'),
                pytest.param({'price': 2.0}, id='the-objective'),
            ],
        )
        def test_the_data_changed_since(self, changed: dict[str, float], tmp_path: Path) -> None:
            """PIPS writes no solution for a model it finds infeasible, so the one before the change still stands there."""
            _solve(sps.write(FED, _fed(), tmp_path / 'x.pips', blocks=('t', 2)))
            with (
                sps.build(FED, _fed(**changed)) as model,
                pytest.raises(
                    SpecsolveError, match='does not solve this model: it misses a row, a bound or the objective by'
                ),
            ):
                model.read_solution(tmp_path / 'x.pips')

        @pytest.mark.parametrize(
            ('spec', 'data'),
            [
                pytest.param(FED, _fed(), id='of-a-bounded-variable'),
                pytest.param(FREE, {'t': range(4)}, id='of-a-free-variable-in-no-row'),
            ],
        )
        def test_a_value_is_nan(self, spec: Spec, data: dict[str, Any], tmp_path: Path) -> None:
            with sps.build(spec, data) as model:
                folder = _solve(model.write(tmp_path / 'x.pips', blocks=('t', 2)))
                values = pl.read_parquet(folder / 'variables.parquet')
                spoilt = pl.when(pl.col('index') == values.height - 1).then(float('nan')).otherwise('primal')
                values.with_columns(spoilt.alias('primal')).write_parquet(folder / 'variables.parquet')
                with pytest.raises(SpecsolveError, match='by a relative nan'):
                    model.read_solution(tmp_path / 'x.pips')


class TestEdgeCases:
    class TestAnInfiniteBound:
        def test_a_free_variable_reads_back(self, tmp_path: Path) -> None:
            """An infinite bound is missed by nothing, where a relative miss of it is ``nan``."""
            with sps.build(FREE, {'t': range(4)}) as model:
                path = model.write(tmp_path / 'x.pips', blocks=('t', 2))
                assert _parts(path)['cols']['lower'].to_list() == [float('-inf')] * 8, 'no lower bound at any label'
                _solve(path)
                read = model.read_solution(path)
            assert read.primal('x')['value'].to_list() == pytest.approx([-2.0] * 4), 'the floor at every label'
