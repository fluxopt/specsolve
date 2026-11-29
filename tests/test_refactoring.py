"""`specsolve.testing`: a refactor that keeps what it claims to keep passes, and one that does not fails by name."""

from __future__ import annotations

import copy
import importlib.util
import sys
from functools import partial

import polars as pl
import pytest
from mathspec import rename

import specsolve.testing as spt

BASE = {
    'dimensions': {'snapshot': {'dtype': 'int'}, 'generator': {}},
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot']},
    },
    'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) >= load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}

SOURCES = {
    'generator': pl.Series('generator', ['wind', 'gas']),
    'snapshot': pl.Series('snapshot', [0, 1, 2]),
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [50.0, 200.0]}),
    'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [60.0, 80.0, 40.0]}),
}

NAMES = {'p': 'dispatch', 'p_max': 'capacity'}

#: Samples need the ``testing`` extra. Without it, as in the floors job, a check runs on ``SOURCES`` alone.
HAS_HYPOTHESIS = importlib.util.find_spec('hypothesis') is not None
needs_hypothesis = pytest.mark.skipif(not HAS_HYPOTHESIS, reason='samples need the testing extra (hypothesis)')
build_equal = spt.assert_build_equal if HAS_HYPOTHESIS else partial(spt.assert_build_equal, samples=0)
answer_equal = spt.assert_answer_equal if HAS_HYPOTHESIS else partial(spt.assert_answer_equal, samples=0)


def spec(*edits: tuple[str, object]) -> dict:
    """``BASE`` with each ``('section.entry.key', value)`` set, and a value of ``None`` deleting its key."""
    written = copy.deepcopy(BASE)
    for path, value in edits:
        *parents, last = path.split('.')
        held = written
        for key in parents:
            held = held.setdefault(key, {})
        if value is None:
            del held[last]
        else:
            held[last] = value
    return written


def renamed(*edits: tuple[str, object]) -> dict:
    """``spec(*edits)`` in the names ``NAMES`` gives, written by hand as a refactor would be."""
    written = spec(*edits)
    written['parameters']['capacity'] = written['parameters'].pop('p_max')
    written['variables']['dispatch'] = written['variables'].pop('p')
    written['variables']['dispatch']['bounds']['upper'] = 'capacity'
    for entry in written['constraints'].values():
        entry['expression'] = entry['expression'].replace('p,', 'dispatch,').replace('p <', 'dispatch <')
    written['objective']['expression'] = written['objective']['expression'].replace('p *', 'dispatch *')
    return written


# --- spec level -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('after', 'names'),
    [
        pytest.param(renamed(), NAMES, id='a-rename'),
        pytest.param(spec(('objective.expression', 'sum(cost * p)')), None, id='factors-of-a-product-swapped'),
        pytest.param(dict(reversed(BASE.items())), None, id='sections-in-another-order'),
    ],
)
def test_a_spec_that_only_moves_names_and_order_passes(after, names):
    spt.assert_spec_equal(BASE, after, names=names)


def test_a_spec_that_states_something_else_fails_with_the_canonical_diff():
    with pytest.raises(AssertionError) as raised:
        spt.assert_spec_equal(BASE, renamed(('objective.expression', 'sum(2 * p * cost)')), names=NAMES)
    assert '-  expression: sum(cost * dispatch)' in str(raised.value), 'the diff is in the new names'


# --- build level ----------------------------------------------------------------------------------------

SPLIT = spec(
    ('constraints.balance', None),
    ('constraints.high', {'dims': ['snapshot'], 'where': 'load > 50', 'expression': 'sum(p, over=generator) >= load'}),
    ('constraints.low', {'dims': ['snapshot'], 'where': 'load <= 50', 'expression': 'sum(p, over=generator) >= load'}),
)

REDUNDANT = spec(('constraints.cap', {'dims': ['snapshot', 'generator'], 'expression': 'p <= p_max'}))

UNITS = rename(BASE, {'generator': 'unit'}).to_dict()


def as_units(variable, coordinates):
    """The column map from ``BASE`` to ``UNITS``: each generator is the unit of its name with ``unit`` in front."""
    return variable, coordinates.select('snapshot', unit='unit ' + pl.col('generator'))


def in_units(sources):
    """``SOURCES`` as ``UNITS`` reads them: every generator label with ``unit`` in front."""
    out = {}
    for name, table in sources.items():
        frame = table.to_frame() if isinstance(table, pl.Series) else table
        if 'generator' in frame.columns:
            frame = frame.with_columns(('unit ' + pl.col('generator')).alias('generator')).rename({'generator': 'unit'})
        out['unit' if name == 'generator' else name] = frame
    return out


@pytest.mark.parametrize(
    ('before', 'after', 'options'),
    [
        pytest.param(BASE, renamed(), {'names': NAMES}, id='a-rename'),
        pytest.param(
            BASE,
            spec(('constraints.balance.expression', 'load <= sum(p, over=generator)')),
            {},
            id='an-inequality-written-the-other-way-round',
        ),
        pytest.param(
            spec(('constraints.balance.expression', 'sum(p, over=generator) == load')),
            spec(('constraints.balance.expression', 'load == sum(p, over=generator)')),
            {},
            id='an-equality-written-the-other-way-round',
        ),
        pytest.param(
            BASE,
            spec(
                ('expressions.supply', {'dims': ['snapshot'], 'expression': 'sum(p, over=generator)'}),
                ('constraints.balance.expression', 'supply >= load'),
            ),
            {},
            id='a-named-expression-takes-the-place-of-its-body',
        ),
        pytest.param(BASE, spec(('variables.p.dims', ['generator', 'snapshot'])), {}, id='dimensions-reordered'),
        pytest.param(SPLIT, BASE, {}, id='two-constraints-merged-into-one'),
        pytest.param(
            BASE,
            spec(('constraints.balance', None), ('constraints.supply', BASE['constraints']['balance'])),
            {},
            id='a-constraint-renamed-without-names',
        ),
        pytest.param(
            BASE,
            UNITS,
            {'columns': as_units, 'after_sources': in_units},
            id='a-dimension-relabelled-through-a-column-map',
        ),
        pytest.param(REDUNDANT, BASE, {'removed': ['cap']}, id='a-constraint-removed-on-purpose'),
    ],
)
def test_a_refactor_that_keeps_the_model_passes(before, after, options):
    build_equal(before, after, SOURCES, **options)


@pytest.mark.parametrize(
    ('after', 'options', 'printed'),
    [
        pytest.param(
            renamed(('objective.expression', 'sum(2 * p * cost)')),
            {'names': NAMES},
            'objective term dispatch[generator=gas, snapshot=0]: coefficient 50 before, 100 after',
            id='a-cost-doubled',
        ),
        pytest.param(
            spec(('constraints.balance.expression', 'sum(p, over=generator) >= 2 * load')),
            {},
            'row balance[snapshot=0]: rhs -60 before, -120 after',
            id='a-right-hand-side-changed',
        ),
        pytest.param(
            spec(('variables.p.bounds.upper', None)),
            {},
            'column p[generator=gas, snapshot=0]: upper 200 before, inf after',
            id='a-bound-dropped',
        ),
        pytest.param(
            spec(('constraints.balance.expression', 'sum(p, over=generator) == load')),
            {},
            'row balance[snapshot=0]: sense <= before, == after',
            id='an-inequality-made-an-equality',
        ),
        pytest.param(
            spec(('variables.p.domain', 'integer')),
            {},
            'column p[generator=gas, snapshot=0]: domain continuous before, integer after',
            id='a-variable-made-integer',
        ),
    ],
)
def test_a_refactor_that_changes_the_model_fails_at_the_difference(after, options, printed):
    with pytest.raises(AssertionError) as raised:
        build_equal(BASE, after, SOURCES, **options)
    assert printed in str(raised.value)


def test_a_constraint_lost_without_saying_so_fails_at_its_rows():
    with pytest.raises(AssertionError) as raised:
        build_equal(REDUNDANT, BASE, SOURCES)
    assert (
        'row cap[generator=gas, snapshot=0]: only before, sense <=, rhs 200, terms p[generator=gas, snapshot=0] 1'
        in str(raised.value)
    )


def test_a_variable_lost_without_saying_so_fails_with_the_argument_that_says_so():
    spare = spec(
        ('variables.spare', {'dims': ['snapshot'], 'bounds': {'lower': 0}}),
        ('constraints.balance.expression', 'sum(p, over=generator) + spare >= load'),
    )
    with pytest.raises(AssertionError) as raised:
        build_equal(spare, BASE, SOURCES)
    assert 'column spare[snapshot=0]: only before' in str(raised.value)
    assert "The new spec has no variable 'spare'. Pass one the refactor deletes in removed=" in str(raised.value)


def test_a_row_the_old_spec_states_twice_is_a_difference():
    """Rows are matched by what they hold, so a second copy of a row has nothing to match after."""
    both = spec(
        ('constraints.balance', None),
        ('constraints.high', {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) >= load'}),
        ('constraints.low', {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) >= load'}),
    )
    with pytest.raises(AssertionError, match=r'row (high|low)\[snapshot=0\]: only before'):
        build_equal(both, BASE, SOURCES)


def test_a_column_map_renames_a_variable_over_no_dimension():
    """A table with no columns has no rows in polars, so a scalar's one column was read as a map that drops it."""
    total = spec(
        ('variables.total', {'dims': [], 'bounds': {'lower': 0}}),
        ('constraints.cover', {'dims': [], 'expression': 'total >= sum(load)'}),
    )
    renamed_total = spec(
        ('variables.sum_out', {'dims': [], 'bounds': {'lower': 0}}),
        ('constraints.cover', {'dims': [], 'expression': 'sum_out >= sum(load)'}),
    )
    build_equal(total, renamed_total, SOURCES, columns=lambda v, c: ('sum_out' if v == 'total' else v, c), samples=0)


@pytest.mark.parametrize(
    ('columns', 'refusal'),
    [
        pytest.param(lambda v, c: (v, c.head(1)), "columns= maps the 6 columns of 'p' to 1 coordinates", id='too-few'),
        pytest.param(
            lambda v, c: (v, c.with_columns(generator=pl.lit('gas'))),
            'columns= maps more than one column to',
            id='two-to-one',
        ),
    ],
)
def test_a_column_map_that_is_not_one_to_one_is_refused(columns, refusal):
    with pytest.raises(ValueError, match=refusal):
        build_equal(BASE, BASE, SOURCES, columns=columns, samples=0)


@pytest.mark.parametrize(
    'check',
    [
        pytest.param(build_equal, id='build'),
        pytest.param(answer_equal, id='answer'),
    ],
)
def test_a_change_the_data_never_builds_fails_rather_than_passing_unseen(check):
    """A constraint whose ``where:`` no coordinate meets builds no row, so any edit to it would pass."""
    unbuilt = {'dims': ['snapshot'], 'where': 'load > 1000', 'expression': 'sum(p, over=generator) <= load'}
    before = spec(('constraints.peak', unbuilt))
    after = spec(('constraints.peak', unbuilt | {'expression': 'sum(p, over=generator) <= 2 * load'}))
    with pytest.raises(AssertionError, match="this data builds nothing of constraint 'peak', before the refactor"):
        check(before, after, SOURCES)


@pytest.mark.parametrize(
    ('options', 'refusal'),
    [
        pytest.param(
            {'removed': ['nowhere']},
            "removed names 'nowhere', which the old spec does not declare",
            id='removed-unknown',
        ),
        pytest.param(
            {'removed': ['balance']},
            "removed names 'balance', which the new spec still declares",
            id='removed-still-there',
        ),
    ],
)
def test_an_argument_the_two_specs_do_not_bear_out_is_refused_before_a_build(options, refusal):
    with pytest.raises(ValueError, match=refusal):
        build_equal(BASE, BASE, SOURCES, **options)


def test_an_expression_written_as_one_string_can_be_removed():
    """An entry written as a string was not counted as declared, so removed= refused it as unknown."""
    before = spec(('expressions.spare', 'p * 2'))
    build_equal(before, BASE, SOURCES, removed=['spare'])


# --- answer level ---------------------------------------------------------------------------------------

CENTS = spec(
    ('parameters.cost', None),
    ('parameters.cost_cents', {'dims': ['generator']}),
    ('objective.expression', 'sum(p * cost_cents) / 100'),
)


def in_cents(sources: dict) -> dict:
    """The renamed sources, with the cost a parameter of its own in cents."""
    cost = sources.pop('cost')
    return sources | {'cost_cents': cost.with_columns(pl.col('value') * 100)}


@pytest.mark.parametrize(
    ('before', 'after', 'options'),
    [
        pytest.param(BASE, renamed(), {'names': NAMES, 'observe': ['dispatch']}, id='a-rename'),
        pytest.param(REDUNDANT, BASE, {'observe': ['p']}, id='a-redundant-constraint-dropped'),
        pytest.param(
            BASE,
            spec(('constraints.total', {'dims': [], 'expression': 'sum(p) >= sum(load)'})),
            {},
            id='a-valid-inequality-added',
        ),
        pytest.param(
            BASE,
            CENTS,
            {
                'removed': ['cost'],
                'after_sources': in_cents,
                'observe': [('sum(p * cost)', 'sum(p * cost_cents) / 100')],
            },
            id='the-data-reshaped-with-the-spec',
        ),
    ],
)
def test_a_refactor_that_keeps_the_answer_passes(before, after, options):
    answer_equal(before, after, SOURCES, **options)


@pytest.mark.parametrize(
    ('after', 'options', 'printed'),
    [
        pytest.param(
            spec(('objective.expression', 'sum(2 * p * cost)')),
            {},
            'objective: 2140 before, 4280 after',
            id='a-cost-doubled',
        ),
        pytest.param(
            spec(('variables.p.bounds.upper', 0)),
            {},
            'termination: optimal before, infeasible after',
            id='a-model-made-infeasible',
        ),
        pytest.param(
            BASE,
            {'observe': [('sum(p, over=generator)', 'sum(2 * p, over=generator)')]},
            'sum(2 * p, over=generator)[snapshot=0]: value 60 before, 120 after',
            id='an-observed-quantity-that-differs',
        ),
    ],
)
def test_a_refactor_that_changes_the_answer_fails_at_the_difference(after, options, printed):
    with pytest.raises(AssertionError) as raised:
        answer_equal(BASE, after, SOURCES, **options)
    assert printed in str(raised.value)


UNBUILT = {'dims': ['snapshot'], 'where': 'load > 1000', 'expression': 'peak_supply <= load'}


@pytest.mark.parametrize(
    ('before', 'after', 'extra'),
    [
        pytest.param(
            spec(
                ('expressions.peak_supply', {'dims': ['snapshot'], 'expression': 'sum(p, over=generator)'}),
                ('constraints.peak', UNBUILT),
            ),
            spec(
                ('expressions.peak_supply', {'dims': ['snapshot'], 'expression': 'sum(2 * p, over=generator)'}),
                ('constraints.peak', UNBUILT),
            ),
            {},
            id='a-named-expression-the-constraint-reads',
        ),
        pytest.param(
            spec(
                ('parameters.reserve', {'dims': ['generator'], 'missing': 0}),
                ('constraints.peak', UNBUILT | {'expression': 'sum(p + reserve, over=generator) <= load'}),
            ),
            spec(
                ('parameters.reserve', {'dims': ['generator'], 'missing': 1}),
                ('constraints.peak', UNBUILT | {'expression': 'sum(p + reserve, over=generator) <= load'}),
            ),
            {'reserve': pl.DataFrame({'generator': ['wind'], 'value': [1.0]})},
            id='a-parameter-the-constraint-reads',
        ),
    ],
)
def test_a_change_the_data_never_builds_is_seen_through_what_the_entry_reads(before, after, extra):
    """The constraint's own text is the same on both sides, so only what it reads tells the edit apart.

    The guard compared each entry's YAML, so an edit to a named expression or to a
    parameter read by a constraint that builds no row passed unseen.
    """
    with pytest.raises(AssertionError, match="this data builds nothing of constraint 'peak'"):
        build_equal(before, after, SOURCES | extra)


def test_a_description_is_not_a_change_the_data_has_to_build():
    after = spec(('constraints.peak', UNBUILT | {'description': 'what the peak may draw'}))
    before = spec(
        ('constraints.peak', UNBUILT),
        ('expressions.peak_supply', {'dims': ['snapshot'], 'expression': 'sum(p, over=generator)'}),
    )
    after['expressions'] = before['expressions']
    build_equal(before, after, SOURCES)


def test_two_answers_that_are_not_optimal_fail_rather_than_agree():
    """Two infeasible solves end the same way and compare nothing.

    The check passed them, so data that made both specs infeasible read as a
    refactor that kept the answer.
    """
    infeasible = spec(('variables.p.bounds.upper', 0))
    with pytest.raises(AssertionError, match='both specs end infeasible'):
        answer_equal(infeasible, infeasible, SOURCES)


# --- samples ---------------------------------------------------------------------------------------------


def changes(message: str) -> list[str]:
    """The change lines of the sample a failure prints."""
    after = message.split('The sample changes the data so:\n', 1)[1]
    return [line.strip() for line in after.splitlines() if line.startswith('  ')]


@needs_hypothesis
@pytest.mark.parametrize(
    ('check', 'before', 'after', 'tables'),
    [
        pytest.param(
            spt.assert_answer_equal,
            BASE,
            spec(('constraints.total', {'dims': [], 'expression': 'sum(p) >= 180'})),
            ('load ', 'snapshot '),
            id='a-cut-that-holds-only-on-the-given-load',
        ),
        pytest.param(
            spt.assert_build_equal,
            spec(('variables.p.where', 'p_max > 0')),
            spec(('variables.p.where', 'p_max > 40')),
            ('p_max ',),
            id='a-condition-that-agrees-only-on-the-given-capacity',
        ),
    ],
)
def test_an_edit_that_agrees_only_on_the_given_data_fails_on_the_smallest_sample_that_shows_it(
    check, before, after, tables
):
    """Both edits agree on ``SOURCES``, and one change to a table the edit reads tells them apart.

    Less load or fewer snapshots each bring the total load under the cut, so
    either is a smallest sample, and which one the shrink reaches can differ
    between processes.
    """
    with pytest.raises(AssertionError, match='on a sample of the data') as raised:
        check(before, after, SOURCES)
    found = changes(str(raised.value))
    assert len(found) == 1, f'the sample shrinks to one change, not {found}'
    assert found[0].startswith(tables), f'the change is to a table the edit reads: {found[0]}'


@needs_hypothesis
def test_the_same_seed_fails_with_the_same_sample():
    cut = spec(('constraints.total', {'dims': [], 'expression': 'sum(p) >= 180'}))
    messages = set()
    for _ in range(2):
        with pytest.raises(AssertionError) as raised:
            spt.assert_answer_equal(BASE, cut, SOURCES, seed=7)
        messages.add(str(raised.value))
    assert len(messages) == 1, 'a seed draws the same samples on every run'


@needs_hypothesis
def test_a_sample_the_new_spec_refuses_and_the_old_one_builds_fails():
    """The old spec reads a missing capacity as 0; the new one refuses it, and only a sample leaves one out."""
    lenient = spec(('parameters.p_max.missing', 0))
    with pytest.raises(AssertionError, match='the new spec refuses a sample the old spec builds') as raised:
        spt.assert_build_equal(lenient, BASE, SOURCES)
    assert changes(str(raised.value)) == ['p_max loses 1 of its 2 rows'], 'one dropped row is all it takes'


@needs_hypothesis
def test_samples_that_rarely_solve_fail_rather_than_pass_on_the_few_that_do():
    """Every generator runs at its capacity and the load is their sum, so any other load or capacity is infeasible."""
    pinned = spec(
        ('variables.p.bounds.lower', 'p_max'),
        ('constraints.balance.expression', 'sum(p, over=generator) == load'),
    )
    tight = SOURCES | {'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [250.0, 250.0, 250.0]})}
    with pytest.raises(AssertionError, match=r'\d+ of 20 samples were skipped'):
        spt.assert_answer_equal(pinned, pinned, tight)


def test_a_mapping_for_the_new_data_is_refused_with_samples():
    with pytest.raises(ValueError, match='after_sources= is a mapping'):
        spt.assert_build_equal(BASE, BASE, SOURCES, after_sources=SOURCES)
    spt.assert_build_equal(BASE, BASE, SOURCES, after_sources=SOURCES, samples=0)


def test_samples_without_hypothesis_name_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'hypothesis', None)
    with pytest.raises(ImportError, match=r'pip install "specsolve\[testing\]", or pass samples=0'):
        spt.assert_build_equal(BASE, BASE, SOURCES)
    spt.assert_build_equal(BASE, BASE, SOURCES, samples=0)


@needs_hypothesis
def test_a_sample_the_old_spec_refuses_is_skipped_rather_than_a_failure():
    """The spec assumes the load stays at or below 100, so a sample that scales the given load up is refused by both."""
    modest = spec(('assumptions.modest_load', 'load <= 100'))
    spt.assert_build_equal(modest, modest, SOURCES)


@needs_hypothesis
def test_every_change_a_sample_draws_changes_the_data():
    """A change that changes nothing spends a sample on a copy of the data, and no-change is the shrink's alone."""
    import hypothesis
    from hypothesis import HealthCheck

    from specsolve._api import tidy
    from specsolve._inputs import as_program
    from specsolve.testing._samples import Dropped, Scaled, applied, plans

    lenient = spec(('parameters.p_max.missing', 0), ('dimensions.snapshot.ordered', True))
    program, tables = as_program(lenient), tidy(lenient, SOURCES)

    @hypothesis.seed(0)
    @hypothesis.settings(max_examples=300, database=None, deadline=None, suppress_health_check=list(HealthCheck))
    @hypothesis.given(plans(program, tables))
    def every_change_takes_effect(plan):
        drawn, _ = applied(plan, program, tables)
        for name in plan.labels:
            assert 1 <= drawn[name].height < tables[name].height, f'{name} keeps some but not all of its labels'
        for name, scaling in plan.values.items():
            if isinstance(scaling, Scaled):
                assert scaling.exponent != 0, f'{name} is scaled by a factor other than 1'
        for name, dropping in plan.rows.items():
            assert isinstance(dropping, Dropped)
            assert drawn[name].height < tables[name].height, f'{name} loses a row'

    every_change_takes_effect()
