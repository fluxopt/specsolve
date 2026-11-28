"""Checks that a refactored spec still means what the spec it replaces meant, for a test suite to call.

Each check takes the spec before and after the refactor, and fails with an
``AssertionError`` that lists every difference in the new names. Use the
strongest check the refactor keeps: [`assert_spec_equal`][] where only
names and order changed, [`assert_build_equal`][] where the spec changed and
the model it builds did not, and [`assert_answer_equal`][] where the model
changed and its answer did not. The two checks with data also run on
copies of it with other values, fewer rows and fewer labels, and
[`sample`][] gives back the copy a failure names.

Example::

    import pytest

    import specsolve.testing as spt

    NAMES = {'p': 'dispatch', 'p_max': 'capacity'}


    @pytest.mark.parametrize('sources', [peak_day, empty_wind], ids=['peak', 'no-wind'])
    def test_the_refactor_builds_the_same_model(sources):
        spt.assert_build_equal('old/dispatch.yaml', 'dispatch.yaml', sources, names=NAMES)
"""

from specsolve._refactoring import assert_answer_equal, assert_build_equal, assert_spec_equal
from specsolve._sampling import sample

__all__ = ['assert_answer_equal', 'assert_build_equal', 'assert_spec_equal', 'sample']
