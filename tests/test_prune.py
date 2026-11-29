"""`specsolve.testing.prune`: a spec cut to what its data builds builds the same model, and refuses data that needs more."""

from __future__ import annotations

import importlib.util
from functools import partial

import polars as pl
import pytest

import specsolve as sps
import specsolve.testing as spt
from specsolve.errors import DataError

SPEC = {
    'dimensions': {'g': {}, 'bp': {'dtype': 'int'}},
    'parameters': {
        'p_max': {'dims': ['g']},
        'committable': {'dims': ['g'], 'dtype': 'bool'},
        'min_up': {'dims': ['g'], 'missing': 0},
        'curve': {'dims': ['g', 'bp'], 'missing': 'absent'},
    },
    'variables': {
        'p': {'dims': ['g'], 'bounds': {'lower': 0}},
        'on': {'dims': ['g'], 'where': 'committable', 'domain': 'binary'},
        'w': {'dims': ['g', 'bp'], 'bounds': {'lower': 0}},
    },
    'expressions': {
        'cap': {
            'dims': ['g'],
            'cases': {'unit': {'when': 'committable', 'expression': 'p_max * on'}},
            'otherwise': 'p_max',
        },
    },
    'constraints': {
        'upper': {'dims': ['g'], 'expression': 'p <= cap'},
        'up_time': {'dims': ['g'], 'where': 'committable', 'expression': 'on >= min_up'},
        'on_curve': {'dims': ['g', 'bp'], 'where': 'curve', 'expression': 'w <= curve'},
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
}

NO_CURVE = pl.DataFrame(schema={'g': pl.String, 'bp': pl.Int64, 'value': pl.Float64})

SOURCES = {
    'g': pl.Series('g', ['a', 'b']),
    'bp': pl.Series('bp', [], pl.Int64),
    'p_max': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 2.0]}),
    'committable': pl.DataFrame({'g': ['a', 'b'], 'value': [False, False]}),
    'min_up': pl.DataFrame({'g': ['a'], 'value': [3.0]}),
    'curve': NO_CURVE,
}

HAS_HYPOTHESIS = importlib.util.find_spec('hypothesis') is not None
build_equal = spt.assert_build_equal if HAS_HYPOTHESIS else partial(spt.assert_build_equal, samples=0)


def kept(sources: dict[str, object], removed: frozenset[str]) -> dict[str, object]:
    """*sources* less what the pruned spec no longer declares."""
    return {name: source for name, source in sources.items() if name not in removed}


def test_the_pruned_spec_builds_the_same_model_on_the_data_and_its_samples():
    pruned, removed = spt.prune(SPEC, SOURCES)
    build_equal(SPEC, pruned, SOURCES, removed=removed)


def test_what_the_data_builds_nothing_for_is_deleted_and_what_only_that_read():
    pruned, removed = spt.prune(SPEC, SOURCES)
    assert sorted(removed) == ['curve', 'min_up', 'on', 'on_curve', 'up_time', 'w'], (
        'the committable and curve entries, and the parameters only they read'
    )
    assert pruned['expressions']['cap'] == {'dims': ['g'], 'expression': 'p_max'}, (
        'the committable arm is cut, so the otherwise stands alone'
    )


def test_each_deletion_leaves_the_fact_that_decided_it_as_an_assumption():
    pruned, _ = spt.prune(SPEC, SOURCES)
    guards = {name: a['holds'] for name, a in pruned['assumptions'].items()}
    assert guards == {
        'no_bp': 'count(bp == 0 OR bp != 0, over=bp) == 0',
        'pruned_cap': 'NOT committable',
    }, 'one guard per fact: committable is false everywhere, and bp has no label'


@pytest.mark.parametrize(
    ('change', 'guard'),
    [
        pytest.param(
            {'committable': pl.DataFrame({'g': ['a', 'b'], 'value': [True, False]})},
            'pruned_cap',
            id='a-committable-unit',
        ),
        pytest.param(
            {'bp': pl.Series('bp', [0, 1]), 'curve': pl.DataFrame({'g': ['a'], 'bp': [0], 'value': [1.0]})},
            'no_bp',
            id='a-breakpoint',
        ),
    ],
)
def test_the_pruned_spec_refuses_data_that_would_build_what_it_deleted(change, guard):
    """The spec builds rows on this data that the pruned spec lacks, so the pruned spec refuses it by the guard."""
    pruned, removed = spt.prune(SPEC, SOURCES)
    with pytest.raises(DataError, match=guard):
        sps.build(pruned, kept(SOURCES | change, removed))


def test_a_variable_a_kept_constraint_reads_is_kept():
    """Deleting `on` would leave `fixed` reading a name the spec does not declare."""
    declared = SPEC | {'constraints': SPEC['constraints'] | {'fixed': {'dims': ['g'], 'expression': 'p >= on'}}}
    pruned, removed = spt.prune(declared, SOURCES)
    assert 'on' in pruned['variables'], 'a kept constraint reads it'
    assert 'up_time' in removed, 'its own constraint still goes, as the data rules it out'
    build_equal(declared, pruned, SOURCES, removed=removed)


def test_a_where_the_data_leaves_true_somewhere_is_kept():
    partly = SOURCES | {'committable': pl.DataFrame({'g': ['a', 'b'], 'value': [True, False]})}
    pruned, removed = spt.prune(SPEC, partly)
    assert {'on', 'up_time'} <= set(pruned['variables']) | set(pruned['constraints']), 'a builds them'
    assert 'pruned_cap' not in pruned['assumptions'], 'nothing about committable was cut'
    build_equal(SPEC, pruned, partly, removed=removed)


def test_a_where_a_fact_settles_with_no_spelling_is_kept():
    """A comparison with infinity settles, but no condition writes the literal, so no guard could stand for it."""
    declared = SPEC | {
        'constraints': SPEC['constraints']
        | {'big': {'dims': ['g'], 'where': 'p_max > 1e400', 'expression': 'p <= p_max'}}
    }
    pruned, _ = spt.prune(declared, SOURCES)
    assert 'big' in pruned['constraints'], 'the guard it would need cannot be written'


def test_an_arm_whose_cut_would_leave_the_expression_over_fewer_dimensions_stays():
    """`p_max` alone is not over `t`, so `upper`, over `g` and `t`, would not carry `t` and mathspec refuses it."""
    declared = SPEC | {
        'dimensions': SPEC['dimensions'] | {'t': {'dtype': 'int'}},
        'parameters': SPEC['parameters'] | {'derate': {'dims': ['g', 't']}},
        'expressions': {
            'cap': {
                'dims': ['g', 't'],
                'cases': {'unit': {'when': 'committable', 'expression': 'p_max * derate * on'}},
                'otherwise': 'p_max',
            }
        },
        'constraints': SPEC['constraints'] | {'upper': {'dims': ['g', 't'], 'expression': 'p <= cap'}},
    }
    sources = SOURCES | {
        't': pl.Series('t', [0, 1]),
        'derate': pl.DataFrame({'g': ['a', 'a', 'b', 'b'], 't': [0, 1, 0, 1], 'value': [1.0, 0.5, 1.0, 0.5]}),
    }
    pruned, removed = spt.prune(declared, sources)
    assert pruned['expressions']['cap'] == declared['expressions']['cap'], 'the arm carries t, so it stays'
    build_equal(declared, pruned, sources, removed=removed)
