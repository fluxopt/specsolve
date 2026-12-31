"""The slices of an earlier sweep's archive, each read back where the sweep that runs now would solve the same model again.

The caller-facing rules are [sweeps](https://specsolve.readthedocs.io/en/latest/reference/sweeps/).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import polars as pl

from specsolve._answer.layout import as_written, read_answer
from specsolve._answer.records import settings_of
from specsolve._clock import Clock
from specsolve._collect import collected
from specsolve._inputs import as_table
from specsolve._sweep.axes import as_built

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._answer import Answer
    from specsolve._answer.records import SolverSettings
    from specsolve._inputs import Label, ReadSource
    from specsolve._sweep.axes import Slice
    from specsolve._sweep.solve_over import Slicing
    from specsolve._sweep.sweep import SliceFiles


@dataclass(frozen=True)
class EarlierSlices:
    """An earlier archive of the sweep that runs now, asked for one slice at a time.

    Both slicings cut the tables [`tidy`][specsolve._api.tidy] returns, which
    are what an archive holds, so a source given in another shape is equal.
    """

    files: SliceFiles
    before: Slicing
    now: Slicing
    #: The solver and the options the slices are solved with now, as a record holds them.
    settings: SolverSettings
    #: Each pair last compared under a name, and whether it was equal: a source no slice cuts is one object in all of them.
    _compared: dict[str, tuple[ReadSource, ReadSource, bool]] = field(default_factory=dict, repr=False)

    @cached_property
    def _positions(self) -> dict[Label, int]:
        """Where each earlier slice is, by its key."""
        return {cut.key: position for position, cut in enumerate(self.before.slices)}

    def unchanged(self, position: int, current: Slice) -> Answer | None:
        """The earlier answer to the slice *current*, at *position* now, or ``None`` where it has to be solved.

        It is the earlier slice of the same key, solved from equal data on
        the same solver and options, however that solve ended. *current* is
        the slice as it is built, so it has what the slice before handed on.
        """
        cut = self.now.slices[position]
        there = self._positions.get(cut.key)
        if there is None or (ended := self.files.read_back(there)) is None:
            return None
        if settings_of(ended.record.provenance, f'slice {cut.key!r}') != self.settings:
            return None
        if (before := self._as_solved(there)) is None:
            return None
        handed: dict[str, ReadSource] = {name: current.sources[name] for name in self.now.carry} if position else {}
        now = {**cut.sources, **handed}
        if not all(self._same(name, now[name], before[name]) for name in now):
            return None
        size = ended.metrics
        assert size is not None, 'every slice of an archive has its metrics'
        took_nothing = Clock().metrics(size.columns, size.rows, size.nonzeros)
        answer = read_answer(self.files.directory, self.before.program, there, eager=False)
        return replace(answer, metrics=took_nothing)

    def _as_solved(self, position: int) -> Mapping[str, ReadSource] | None:
        """What the earlier slice at *position* was built from, or ``None`` where the slice that handed it its state is gone."""
        slices, carry = self.before.slices, self.before.carry
        if not carry or not position:
            return slices[position].sources
        handing = self.files.read_back(position - 1, {rule.variable for rule in carry.values()})
        if handing is None:
            return None
        left = {name: table.pipe(collected) for name, table in handing.tables['primal'].items()}
        *_, solved = as_built(slices[position - 1 : position + 1], carry, lambda _: left)
        return solved.sources

    def _same(self, name: str, now: ReadSource, before: ReadSource) -> bool:
        """Whether one source of two slices is the same table, its rows in the same order."""
        last = self._compared.get(name)
        if last is None or last[0] is not now or last[1] is not before:
            last = self._compared[name] = (now, before, _table(now).equals(_table(before)))
        return last[2]


def _table(source: ReadSource) -> pl.DataFrame:
    """A source of a slice as a table an archive would hold it as; a slice's own labels are a column alone."""
    table = source.to_frame().lazy() if isinstance(source, pl.Series) else as_table(source)
    assert table is not None, 'a slice of tidy tables holds tables and columns of labels'
    return as_written(table).pipe(collected)
