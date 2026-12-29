"""``blocks=`` writes a ``.dec`` file beside the model: every row and column under one block of a dimension, or the border.

The oracle is the model file the ``.dec`` sits beside, read back by HiGHS:
the ``.dec`` names each of its rows and columns exactly once, every block row
reads only its own block's columns and the border's, and the file solves to
the optimum specsolve reaches solving the model directly. GCG 4.1 read the
``examples/blocks/`` file and took it as three blocks, three master rows and
one linking column (#2409); no reader of the format runs in this suite.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mathspec
import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from tests.helpers import EXAMPLES_DIR, PORT_REFERENCES, named_spec, port_sources, port_spec
from tests.models import DISPATCH_SPEC, MPS_TEXT_DISPATCH_DATA

if TYPE_CHECKING:
    from pathlib import Path

#: ``examples/blocks/``: a store over six snapshots whose ``level`` reads the
#: level before it, whose ``room`` reads a size no snapshot indexes, and whose
#: ``budget`` sums the horizon.
STORAGE_SPEC = EXAMPLES_DIR / 'blocks' / 'storage.yaml'
_SNAPSHOTS = pl.read_csv(EXAMPLES_DIR / 'blocks' / 'snapshots.csv')
STORAGE_DATA = {
    'snapshot': _SNAPSHOTS['snapshot'],
    'load': _SNAPSHOTS.select('snapshot', value='load'),
    'price': _SNAPSHOTS.select('snapshot', value='price'),
}

#: ``examples/storage.yaml``, whose level wraps from the last snapshot to the first.
CYCLIC_DATA = {
    'snapshot': [0, 1, 2, 3],
    'generator': ['a', 'b'],
    'p_max': pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 20.0]}),
    'cost': pl.DataFrame({'generator': ['a', 'b'], 'value': [1.0, 3.0]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [5.0, 15.0, 25.0, 8.0]}),
}

#: Each section of a ``.dec`` file, and the block it opens; ``0`` is the border.
_BORDER = {'MASTERCONSS': 0, 'LINKINGVARS': 0}


def _read_dec(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    """Each row's block and each column's block, as the ``.dec`` lists them, refusing a name listed twice."""
    rows: dict[str, int] = {}
    columns: dict[str, int] = {}
    lines = path.read_text().splitlines()
    assert lines[:2] == ['PRESOLVED', '0'], 'the file is about the model as written, before any presolve'
    assert lines[2] == 'NBLOCKS', 'the block count follows the presolve flag'
    into, block = rows, 0
    for line in lines[4:]:
        keyword, _, number = line.partition(' ')
        if keyword in ('MASTERCONSS', 'BLOCK', 'LINKINGVARS', 'BLOCKVARS'):
            into = rows if keyword in ('MASTERCONSS', 'BLOCK') else columns
            block = _BORDER[keyword] if keyword in _BORDER else int(number)
            continue
        assert line not in into, f'{line} is listed twice'
        into[line] = block
    return rows, columns


def _written_blocks(path: Path) -> tuple[int, dict[str, int], dict[str, int]]:
    """The block count, each row's block and each column's block of the ``.dec`` beside *path*."""
    dec = path.with_suffix('.dec')
    rows, columns = _read_dec(dec)
    return int(dec.read_text().splitlines()[3]), rows, columns


def _assert_bordered_block_diagonal(path: Path) -> None:
    """The ``.dec`` beside *path* assigns every row and column HiGHS reads in *path* once, and no block row reads another block."""
    import highspy

    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.readModel(str(path))
    lp = h.getLp()
    _, rows, columns = _written_blocks(path)
    row_names, col_names = list(lp.row_names_), list(lp.col_names_)
    assert sorted(rows) == sorted(row_names), 'the .dec lists exactly the rows of the model file'
    assert sorted(columns) == sorted(col_names), 'the .dec lists exactly the columns of the model file'
    matrix = lp.a_matrix_
    row_block = np.array([rows[name] for name in row_names], dtype=np.int64)[np.asarray(matrix.index_)]
    col_block = np.repeat([columns[name] for name in col_names], np.diff(np.asarray(matrix.start_)))
    across = (row_block > 0) & (col_block > 0) & (row_block != col_block)
    assert not across.any(), f'{across.sum()} coefficients join a block row to a column of another block'


class TestContract:
    class TestEveryRowAndColumnLandsInOneBlock:
        def test_a_store_cut_into_three_blocks(self, tmp_path: Path) -> None:
            """Two snapshots a block, the capacity and the budget in the border, and the level at each block's first snapshot too (#2409)."""
            path = sps.write(STORAGE_SPEC, STORAGE_DATA, tmp_path / 'storage.mps', names=True, blocks=('snapshot', 3))
            count, rows, columns = _written_blocks(path)
            assert count == 3, 'six snapshots cut into the three blocks asked for'
            by_snapshot = {
                f'{entry}({t})': t // 2 + 1 for entry in ('buy', 'charge', 'discharge', 'soc') for t in range(6)
            }
            assert columns == {'cap()': 0, **by_snapshot}, (
                'a column is in the block of its snapshot, and a variable no snapshot indexes is in the border'
            )
            assert rows == {
                'budget()': 0,
                **{f'{entry}({t})': t // 2 + 1 for entry in ('balance', 'room') for t in range(6)},
                **{f'level({t})': 0 if t in (2, 4) else t // 2 + 1 for t in range(6)},
            }, 'the sum over the horizon is in the border, and so is a level that reads the block before it'

        def test_a_quadratic_row_that_reads_across_a_block_edge_is_in_the_border(self, tmp_path: Path) -> None:
            """A pair counts as a read, as a term does (#2409)."""
            spec = named_spec(
                'over_t', {'constraints': {'q': {'dims': ['t'], 'expression': 'x * shift(x, along=t, offset=1) <= 1'}}}
            )
            path = sps.write(spec, {'t': range(4)}, tmp_path / 'pairs.lp', names=True, blocks=('t', 2))
            _, rows, _ = _written_blocks(path)
            assert rows == {'q(1)': 1, 'q(2)': 0, 'q(3)': 2}, (
                'only the row whose pair spans two blocks is in the border'
            )

        def test_every_row_of_a_wrapped_constraint_is_in_the_border(self, tmp_path: Path) -> None:
            """A wrap couples the whole axis in mathspec's verdict, not only the row that wraps (#2409)."""
            path = sps.write(
                EXAMPLES_DIR / 'storage.yaml', CYCLIC_DATA, tmp_path / 'cyclic.mps', names=True, blocks=('snapshot', 2)
            )
            _, rows, _ = _written_blocks(path)
            wrapped = {name: block for name, block in rows.items() if name.startswith('soc_balance(')}
            assert wrapped == {f'soc_balance({t})': 0 for t in range(4)}, (
                'each row of the wrapped level is in the border'
            )

        @pytest.mark.parametrize(
            ('spec', 'data', 'dimension', 'count'),
            [
                pytest.param(STORAGE_SPEC, STORAGE_DATA, 'snapshot', 4, id='store-uneven-blocks'),
                pytest.param(EXAMPLES_DIR / 'storage.yaml', CYCLIC_DATA, 'snapshot', 2, id='cyclic-store-by-snapshot'),
                pytest.param(
                    EXAMPLES_DIR / 'storage.yaml', CYCLIC_DATA, 'generator', 2, id='cyclic-store-by-generator'
                ),
                pytest.param(DISPATCH_SPEC, MPS_TEXT_DISPATCH_DATA, 'generator', 2, id='dispatch-by-generator'),
            ],
        )
        def test_the_file_is_bordered_block_diagonal_and_solves_to_the_direct_optimum(
            self, spec: Any, data: Any, dimension: str, count: int, tmp_path: Path
        ) -> None:
            """The undecomposed solve is the oracle (#2409)."""
            path = sps.write(spec, data, tmp_path / 'model.mps', names=True, blocks=(dimension, count))
            _assert_bordered_block_diagonal(path)
            import highspy

            h = highspy.Highs()
            h.setOptionValue('output_flag', False)
            h.readModel(str(path))
            h.run()
            assert h.getInfo().objective_function_value == pytest.approx(sps.solve(spec, data).objective, rel=1e-9), (
                'the file beside the .dec solves to the optimum of the model solved directly, to 1e-9'
            )

        @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
        def test_every_referenced_model_is_bordered_block_diagonal_along_each_dimension(
            self, name: str, tmp_path: Path
        ) -> None:
            """The corpus at its own sizes, cut in two along every dimension with two labels or more (#2409)."""
            spec, sources = mathspec.to_spec(port_spec(name)).expand(), port_sources(name)
            tidy = sps.tidy(spec, sources)
            with sps.build(spec, sources) as model:
                for dimension, declared in sps.check(spec).dimensions.items():
                    if len(tidy[declared.alias or dimension]) < 2:
                        continue
                    path = model.write(tmp_path / f'{dimension}.mps', blocks=(dimension, 2))
                    _assert_bordered_block_diagonal(path)


class TestRefusals:
    class TestABlockFileIsRefused:
        @pytest.mark.parametrize(
            ('spec', 'data', 'keywords', 'says'),
            [
                pytest.param(
                    STORAGE_SPEC,
                    STORAGE_DATA,
                    {'blocks': ('snapshots', 2)},
                    "unknown dimension 'snapshots'",
                    id='no-such-dimension',
                ),
                pytest.param(
                    STORAGE_SPEC,
                    STORAGE_DATA,
                    {'blocks': ('snapshot', 0)},
                    'ask for between 1 and 6',
                    id='no-blocks',
                ),
                pytest.param(
                    STORAGE_SPEC,
                    STORAGE_DATA,
                    {'blocks': ('snapshot', 7)},
                    'ask for between 1 and 6',
                    id='more-blocks-than-labels',
                ),
                pytest.param(
                    mathspec.to_spec(EXAMPLES_DIR / 'sos.yaml').expand('piecewise'),
                    {
                        'snapshot': [0],
                        'generator': ['a'],
                        'bp': [0, 1],
                        'p_max': pl.DataFrame({'generator': ['a'], 'value': [10.0]}),
                        'load': pl.DataFrame({'snapshot': [0], 'value': [5.0]}),
                        'bp_x': pl.DataFrame({'generator': ['a', 'a'], 'bp': [0, 1], 'value': [0.0, 10.0]}),
                        'bp_y': pl.DataFrame({'generator': ['a', 'a'], 'bp': [0, 1], 'value': [0.0, 20.0]}),
                    },
                    {'blocks': ('bp', 2)},
                    "set 'cost_curve' is a set along bp (cut only between whole sets), and a block file has no place",
                    id='a-set-along-the-dimension',
                ),
            ],
        )
        def test_refused_before_anything_is_written(
            self, spec: Any, data: Any, keywords: dict[str, Any], says: str, tmp_path: Path
        ) -> None:
            with pytest.raises(SpecsolveError) as caught:
                sps.write(spec, data, tmp_path / 'model.lp', **keywords)
            assert says in str(caught.value)
            assert not list(tmp_path.iterdir()), 'a refused write leaves no model file and no .dec behind'
