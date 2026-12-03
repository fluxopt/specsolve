"""The LP sink renders every double so that it reads back bit for bit, and writes the same bytes twice (#109).

A golden file proves the bytes of one write did not move, not that they are correct.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import DISPATCH_SPEC, override, scaled_dispatch
from tests.models import lp_text_bits

if TYPE_CHECKING:
    from pathlib import Path


#: One row over three columns whose every number a naive formatter rounds:
#: repeating binary fractions, a sum that is not its own literal, a negative
#: coefficient, and magnitudes far from one that HiGHS still keeps as written.
ROUND_TRIP_SPEC = {
    'dimensions': {'g': {}},
    'parameters': {'eff': {'dims': ['g']}, 'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}, 'need': {'dims': []}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'meet': {'dims': [], 'expression': 'sum(p * eff, over=g) >= need'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=g)'},
}

ROUND_TRIP_NUMBERS = {
    'eff': [0.1, -1 / 3, 123456789.12345679],
    'cap': [7 / 3, 0.1 + 0.2, 9.87654321e12],
    'cost': [2 / 3, 0.3, 1e-7],
    'need': [0.7],
}


class TestEveryNumberIsWrittenExactly:
    def test_written_bounds_are_bit_exact(self, tmp_path: Path) -> None:
        """End to end: awkward data in, the same doubles back out of the file."""
        upper = [1 / 3, 1e-17]
        cost = [2 / 3, 1.7976931348623157e308]
        data = {
            'generator': ['wind', 'gas'],
            'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': upper}),
            'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': cost}),
            'snapshot': pl.DataFrame({'snapshot': [0]}),
            'load': pl.DataFrame({'snapshot': [0], 'value': [0.0]}),
        }
        lp = tmp_path / 'model.lp'
        with sps.build(DISPATCH_SPEC, data) as model:
            model.write(lp)
        text = lp.read_text()

        section = text.split('bounds\n')[1].split('\nend')[0]
        written = sorted(float(line.rsplit('<=', 1)[1]) for line in section.strip().splitlines())
        assert written == sorted(upper)

        objective = text.split('obj:\n')[1].split('\ns.t.')[0]
        coefficients = sorted(float(line.split(' x')[0]) for line in objective.strip().splitlines())
        assert coefficients == sorted(cost)

    @pytest.mark.parametrize('suffix', ['.lp', '.mps'])
    def test_a_solver_reads_back_every_number_the_file_holds(self, suffix: str, tmp_path: Path) -> None:
        """End to end through HiGHS's own reader, from both sinks: costs, bounds, coefficients and right-hand side."""
        import highspy

        g = ['a', 'b', 'c']
        data = {
            'g': g,
            **{
                name: pl.DataFrame({'g': g, 'value': values})
                for name, values in ROUND_TRIP_NUMBERS.items()
                if name != 'need'
            },
            'need': pl.DataFrame({'value': ROUND_TRIP_NUMBERS['need']}),
        }
        path = sps.write(ROUND_TRIP_SPEC, data, tmp_path / f'model{suffix}')
        h = highspy.Highs()
        h.setOptionValue('output_flag', False)
        h.readModel(str(path))
        lp = h.getLp()

        read = {
            'cost': list(lp.col_cost_),
            'cap': list(lp.col_upper_),
            'eff': list(lp.a_matrix_.value_),
            'need': list(lp.row_lower_),
        }
        for name, expected in ROUND_TRIP_NUMBERS.items():
            assert [lp_text_bits(x) for x in read[name]] == [lp_text_bits(x) for x in expected], (
                f'{name} must read back bit for bit, in index order: {read[name]} != {expected}'
            )


class TestTheSectionsAndTheBytes:
    @pytest.mark.parametrize(
        ('sense', 'keyword'),
        [
            pytest.param('minimize', 'min', id='minimize'),
            pytest.param('maximize', 'max', id='maximize'),
            pytest.param(None, 'min', id='no-objective-at-all'),
        ],
    )
    def test_the_direction_keyword_is_the_files_own(self, sense: str | None, keyword: str, tmp_path: Path) -> None:
        """The format opens with a direction even for a feasibility model, where it is ``min`` over nothing."""
        schema, data = scaled_dispatch(n_generators=2, n_snapshots=3)
        if sense is None:
            schema = {k: v for k, v in schema.items() if k != 'objective'}
        else:
            schema = override(schema, **{'objective.sense': sense})

        lp = tmp_path / 'model.lp'
        with sps.build(schema, data) as model:
            model.write(lp)
        assert lp.read_text().splitlines()[0] == keyword, 'the opening keyword is the direction the file asked for'

    def test_section_keywords_survive_sections_far_larger_than_a_buffer(self, tmp_path: Path) -> None:
        """The sink writes the keywords and polars the sections, on one handle, which megabyte sections would show."""
        n_generators, n_snapshots = 50, 2000
        schema, data = scaled_dispatch(n_generators, n_snapshots)

        lp = tmp_path / 'model.lp'
        with sps.build(schema, data) as model:
            model.write(lp)
        lines = lp.read_text().splitlines()

        keywords = ['min', 'obj:', 's.t.', 'bounds', 'end']
        at = [i for i, line in enumerate(lines) if line in keywords]
        assert [lines[i] for i in at] == keywords, 'a section keyword is missing, doubled or out of order'

        variables = n_generators * n_snapshots
        objective, bounds = at[1], at[3]
        assert lp.stat().st_size > 4_000_000, 'sections too small for the buffer boundary to be crossed'
        assert sum(1 for line in lines[objective + 1 : at[2]] if line.startswith(('+', '-'))) == variables
        assert sum(1 for line in lines[bounds + 1 : at[4]] if ' <= x' in line) == variables

    def test_quadratic_rows_keep_their_order_and_their_parts_in_place(self, tmp_path: Path) -> None:
        """The quadratic rows are one sorted stream, so its key decides every line's place: a term, a pair, a row."""
        schema = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'floor': {'dims': []}},
            'variables': {
                'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
                'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            },
            'constraints': {
                'coupled': {'dims': ['g'], 'expression': 'p * q + q + p >= floor'},
                'squares': {'dims': [], 'expression': 'sum(p * p, over=g) <= 40'},
            },
            'objective': {'sense': 'minimize', 'expression': 'sum(p + q, over=g)'},
        }
        lp = tmp_path / 'model.lp'
        sps.write(schema, {'g': ['a', 'b'], 'floor': pl.DataFrame({'value': [4.0]})}, lp)

        constraints = lp.read_text().split('s.t.\n\n')[1].split('\n\nbounds')[0]
        assert constraints.splitlines() == [
            'c0:', '+1.0 x0', '+1.0 x2', '+ [', '+1.0 x0 * x2', '] >= 4.0',
            'c1:', '+1.0 x1', '+1.0 x3', '+ [', '+1.0 x1 * x3', '] >= 4.0',
            'c2:', '+ [', '+1.0 x0 ^ 2', '+1.0 x1 ^ 2', '] <= 40.0',
        ], 'each row is header, linear terms by column, bracketed pairs, then its footer, in row order'  # fmt: skip
