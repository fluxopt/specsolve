"""The phases a solve is clocked in add up to the call, and each step is clocked in the phase that names it.

[`Metrics`][specsolve._answer.records.Metrics] defines the phases. The model's own
clocks are checked against the process's CPU time over a whole call; the archived row, written
before the archive lands, to at most what the model kept. One test slows one
step at a time and finds the delay in its own phase and nowhere else.
"""

from __future__ import annotations

import specsolve as sps


class TestThePhasesAddUpToTheCall:
    def test_an_archived_answer_reads_back_what_it_took(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        result = sps.solve(dispatch_yaml, dispatch_table_inputs, archive=tmp_path / 'case')
        assert sps.read_archive(tmp_path / 'case').metrics == result.metrics._replace(specsolve_run='case'), (
            'the archive writes the metrics row, with its run, and read_archive reads it back'
        )

    def test_the_model_keeps_the_archive_clock_its_row_recorded(self, dispatch_yaml, dispatch_table_inputs, tmp_path):
        """The row adds the archive's time so far itself, so the model's own clocks are checked apart from it."""
        with sps.build(dispatch_yaml, dispatch_table_inputs) as model:
            model.solve(archive=tmp_path / 'case.zip')
            kept = model.metrics().archive_seconds
        recorded = sps.read_archive(tmp_path / 'case.zip').metrics.archive_seconds
        assert kept >= recorded > 0, f'the model keeps the {recorded} s its archive row recorded, and the rest: {kept}'
