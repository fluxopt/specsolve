"""What specsolve hands back: the objects a call returns, the rows they hold, and the outputs and starts one can pass.

A caller never constructs one of these. A call returns it, and a caller names it
to annotate a function, to check one with ``isinstance``, or to read its
reference. [`Output`][] and [`Start`][] are the exceptions: they name what
``outputs=`` and ``start=`` take, so a caller that builds one writes its type.

Example::

    from specsolve.types import Result


    def total_cost(result: Result) -> float:
        return result.objective
"""

from specsolve._answer.outputs import Output
from specsolve._answer.records import Decomposition, Metrics, Provenance, Record
from specsolve._answer.result import ConstraintRow, Diagnostics, InfeasibleSubsystem, Result
from specsolve._api import Model
from specsolve._archive import ArchivedInputs
from specsolve._decomposition import BendersRun
from specsolve._start import Start
from specsolve._sweep.sweep import Sweep

__all__ = [
    'ArchivedInputs',
    'BendersRun',
    'ConstraintRow',
    'Decomposition',
    'Diagnostics',
    'InfeasibleSubsystem',
    'Metrics',
    'Model',
    'Output',
    'Provenance',
    'Record',
    'Result',
    'Start',
    'Sweep',
]
