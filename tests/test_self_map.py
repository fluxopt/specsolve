"""A mapping into its own subject: `snapshot[rep]` maps each snapshot to the one that stands for it."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import in_coordinate_order, override, primal_by_coordinate, spec_mapping

#: Each snapshot capped at the price of the snapshot that stands for it, and sold at its own.
PRICED_AT_ITS_REPRESENTATIVE = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
mappings:
  snapshot: {rep: {dim: snapshot}}
parameters:
  price: {dims: [snapshot]}
variables:
  p: {dims: [snapshot], bounds: {lower: 0, upper: 5}}
constraints:
  capped: {dims: [snapshot], expression: 'p <= at(price, by=snapshot[rep])'}
objective: {sense: maximize, expression: sum(p * price)}
""")


def _sources() -> dict:
    """Snapshot 0 stands for itself and for 1, and 2 for itself, at prices 1, 2 and 3."""
    return {
        'snapshot': [0, 1, 2],
        'snapshot.rep': pl.DataFrame({'snapshot': [0, 1, 2], 'rep': [0, 0, 2]}),
        'price': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
    }


class TestContract:
    class TestASelfMap:
        """A self-map read through `at`, grouped by `sum`, partitioning a `shift`, and as a condition."""

        def test_a_pullback_through_a_self_map_reads_the_representative(self):
            """`at(price, by=snapshot[rep])` is the price at the snapshot that stands for this one, so 1 is capped at the price of 0 (#1652)."""
            from tests.differential import differential

            with differential(PRICED_AT_ITS_REPRESENTATIVE, _sources()) as run:
                assert run.result.objective == pytest.approx(12.0, rel=1e-9, abs=1e-9), '1 + 2 + 9'
                assert in_coordinate_order(run.result.primal('p')) == pytest.approx(
                    [1.0, 1.0, 3.0], rel=1e-9, abs=1e-9
                ), 'snapshot 1 is capped at the price of 0'

        def test_a_group_through_a_self_map_sums_the_snapshots_it_represents(self):
            """The adjoint of the pullback; the pair sharing a representative fills the dearer of the two, and 2 fills its bound (#1652)."""
            from tests.differential import differential

            spec = override(
                PRICED_AT_ITS_REPRESENTATIVE,
                **{
                    'parameters.cap': {'dims': ['snapshot']},
                    'constraints.capped': {
                        'dims': ['snapshot'],
                        'expression': 'sum(p, over=snapshot, by=snapshot[rep]) <= cap',
                    },
                },
            )
            cap = pl.DataFrame({'snapshot': [0, 1, 2], 'value': [4.0, 9.0, 6.0]})
            with differential(spec, _sources() | {'cap': cap}) as run:
                assert run.result.objective == pytest.approx(23.0, rel=1e-9, abs=1e-9), '4 at 2 and 5 at 3'
                assert in_coordinate_order(run.result.primal('p')) == pytest.approx(
                    [0.0, 4.0, 5.0], rel=1e-9, abs=1e-9
                ), 'the pair fills the dearer of the two, and 2 fills its bound'

        def test_a_shift_partitioned_by_a_self_map_walks_inside_each_representatives_group(self):
            """The snapshots one representative stands for are one group, so the pair ramps 1 then 2 and the singleton stays at 1."""
            from tests.differential import differential

            spec = override(
                PRICED_AT_ITS_REPRESENTATIVE,
                **{
                    'constraints.capped.expression': (
                        'p <= shift(p, along=snapshot, offset=1, edge=0, within=snapshot[rep]) + 1'
                    )
                },
            )
            with differential(spec, _sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(8.0, rel=1e-9, abs=1e-9), '1 + 4 + 3'
                assert in_coordinate_order(run.result.primal('p')) == pytest.approx(
                    [1.0, 2.0, 1.0], rel=1e-9, abs=1e-9
                ), 'the pair ramps 1 then 2, and the singleton stays at 1'

        def test_a_where_reads_a_self_map_at_its_key(self):
            """A self-map read as a condition compares at its key, so `p` exists at the two snapshots the map sends to 0."""
            from tests.differential import differential

            spec = override(
                PRICED_AT_ITS_REPRESENTATIVE,
                **{
                    'variables.p.where': 'snapshot[rep] == 0',
                    'constraints.capped': {'dims': ['snapshot'], 'expression': 'p <= price'},
                },
            )
            with differential(spec, _sources()) as run:
                assert primal_by_coordinate(run.result, 'p', 'snapshot') == pytest.approx(
                    {0: 1.0, 1: 2.0}, rel=1e-9, abs=1e-9
                ), 'p exists at 0 and 1 alone, each at its price'

        def test_a_self_map_supplied_twice_for_one_key_is_refused(self):
            """Both columns are over one dimension, and the key is still the one the file named."""
            twice = pl.DataFrame({'snapshot': [0, 1, 2, 0], 'rep': [0, 0, 2, 0]})
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("mapping 'snapshot.rep' holds 1 key(s) more than once: snapshot=0"),
            ):
                sps.solve(PRICED_AT_ITS_REPRESENTATIVE, _sources() | {'snapshot.rep': twice}).close()
