"""`decomposition=Benders(...)`: a spec solved as a master and a subproblem answers as the whole model.

The oracle is the whole model solved directly on the same sources: the same
objective, the same values under the same names, and an archive with the same
layout. The loop's bookkeeping is checked through `Benders.run`, where each
bound moves one way and each cut holds where it should.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from specsolve._api import SolveOptions
from specsolve._benders import Run, _Loop, driven
from specsolve.errors import SpecsolveError
from tests.conftest import EXAMPLES_DIR

MONOLITH = to_spec(EXAMPLES_DIR / 'benders' / 'monolith.yaml')
SNAPSHOTS = [0, 1, 2, 3]
GENERATORS = ['wind', 'gas']
SOURCES = {
    'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
    'generator': pl.DataFrame({'generator': GENERATORS}),
    'invest': pl.DataFrame({'generator': GENERATORS, 'value': [90.0, 30.0]}),
    'cost': pl.DataFrame({'generator': GENERATORS, 'value': [0.0, 25.0]}),
    'load': pl.DataFrame({'snapshot': SNAPSHOTS, 'value': [40.0, 80.0, 55.0, 95.0]}),
    'avail': pl.DataFrame(
        {
            'snapshot': [s for s in SNAPSHOTS for _ in GENERATORS],
            'generator': GENERATORS * len(SNAPSHOTS),
            'value': [0.9, 1.0, 0.2, 1.0, 0.6, 1.0, 0.1, 1.0],
        }
    ),
}
BENDERS = sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=25)
HIGHS = SolveOptions.of('highs', None, None, ())

#: The monolith with a constraint only the master holds, and a named expression.
WITH_BUDGET = to_spec(
    {
        **MONOLITH.to_dict(),
        'constraints': {
            **MONOLITH.to_dict()['constraints'],
            'budget': {'dims': [], 'expression': 'sum(cap) <= 1000'},
        },
        'expressions': {'build_cost': {'expression': 'sum(cap * invest)'}},
    }
)


@pytest.fixture(scope='module')
def whole() -> sps.types.Result:
    return sps.solve(MONOLITH, SOURCES)


@pytest.fixture(scope='module')
def decomposed() -> sps.types.Result:
    return sps.solve(MONOLITH, SOURCES, decomposition=BENDERS)


@pytest.fixture(scope='module')
def run() -> Run:
    return driven(BENDERS, MONOLITH, SOURCES, HIGHS, keep_answers=True)


def test_the_decomposition_reaches_the_whole_model(decomposed, whole):
    assert whole.objective == pytest.approx(9600.0), 'the oracle itself, as examples/benders/run.out prints it'
    assert decomposed.objective == pytest.approx(whole.objective, rel=1e-6), (
        'the objective is the upper bound, within 1e-6'
    )
    assert decomposed.termination_condition == 'optimal'
    for name in MONOLITH.variables:
        assert_frame_close(decomposed.primal(name), whole.primal(name), f'variable {name!r}')


def test_the_loop_takes_the_steps_the_example_takes(run):
    """A feasibility cut first, since no capacity is dispatchable, then one optimality cut closes the gap."""
    assert run.steps['kind'].to_list() == ['feasibility', 'optimality'], 'examples/benders/run.out takes these two'
    assert run.cuts['optimality_constant'].height == 1, 'one optimality cut'
    assert run.cuts['feasibility_constant'].height == 1, 'one feasibility cut'


def test_the_bounds_move_one_way_and_meet(run):
    lower, upper, gap = (run.steps[c].to_list() for c in ('lower', 'upper', 'gap'))
    assert lower == sorted(lower), 'the master only gains cuts, so its objective never falls'
    assert upper == sorted(upper, reverse=True), 'the upper bound is the best found so far'
    assert all(g >= -1e-9 for g in gap), 'the gap is never negative beyond tolerance'
    assert upper[-1] - lower[-1] <= BENDERS.tolerance * abs(upper[-1]), 'the loop stopped at the tolerance'


def test_each_cut_holds_where_it_should(run):
    """A feasibility cut excludes the first stage it came from; an optimality cut never overstates a later step's cost."""
    proposals = [run.subproblem.scan('cap').filter(pl.col('step') == s).collect() for s in run.subproblem.keys]
    feasible = run.subproblem.records.filter(pl.col('has_primal'))
    fslope = run.cuts['cap_feasibility_slope']
    fconstant = run.cuts['feasibility_constant']['value'][0]
    assert _at(fslope, proposals[0]) > fconstant, 'the first stage the cut came from violates it'
    oslope = run.cuts['cap_optimality_slope']
    oconstant = run.cuts['optimality_constant']['value'][0]
    for step, cost in zip(feasible['step'], feasible['objective'], strict=True):
        assert oconstant + _at(oslope, proposals[step]) <= cost + 1e-6, f'the cut overstates step {step}'


def test_a_run_keeps_answers_only_when_asked(run):
    assert run.master is not None and run.master.keys == [0, 1, 2], 'the master with no cut, then one per step'
    assert run.subproblem is not None and run.subproblem.keys == [0, 1], 'one subproblem per step'
    assert driven(BENDERS, MONOLITH, SOURCES, HIGHS).master is None, 'answers are kept only when asked'


def test_the_answer_has_no_duals_unless_asked(decomposed):
    with pytest.raises(SpecsolveError, match='no duals of the whole model'):
        decomposed.dual('balance')
    with pytest.raises(SpecsolveError, match='no duals of the whole model'):
        decomposed.evaluate('dual(balance)')


def test_subproblem_duals_are_the_subproblems_at_the_first_stage_the_answer_holds():
    """Not the whole model's in general: at snapshot 3 the gas capacity binds, and the subproblem's dual there is not unique."""
    asked = sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=25, duals='subproblem')
    run = driven(asked, WITH_BUDGET, SOURCES, SolveOptions.of('highs', None, None, {'reduced_cost'}), keep_answers=True)
    decomposed = run.result
    best = run.steps.filter(pl.col('upper') == pl.col('upper').min())['step'][0]
    priced = run.subproblem.scan('balance', kind='dual').filter(pl.col('step') == best).drop('step').collect()
    assert_frame_close(decomposed.dual('balance'), priced, 'the duals of balance')
    with pytest.raises(SpecsolveError, match='only the master holds'):
        decomposed.dual('budget')
    with pytest.raises(SpecsolveError, match='first-stage variable has no reduced cost'):
        decomposed.reduced_cost('cap')
    assert decomposed.reduced_cost('p').height == sps.solve(WITH_BUDGET, SOURCES).primal('p').height


def test_the_answer_reads_as_a_whole_solve_does(tmp_path):
    """Values, expressions, activity, sizes and the archive, all as a solve of the whole model gives them."""
    outputs = {'activity', 'slack'}
    whole = sps.solve(WITH_BUDGET, SOURCES, outputs=outputs, archive=tmp_path / 'whole')
    decomposed = sps.solve(
        WITH_BUDGET, SOURCES, outputs=outputs, decomposition=BENDERS, archive=tmp_path / 'decomposed'
    )
    for name in WITH_BUDGET.constraints:
        assert_frame_close(decomposed.activity(name), whole.activity(name), f'the activity of {name!r}')
    assert_frame_close(decomposed.evaluate('build_cost'), whole.evaluate('build_cost'), 'a declared expression')
    assert_frame_close(decomposed.evaluate('sum(p * cost)'), whole.evaluate('sum(p * cost)'), 'an undeclared one')
    sizes = ('columns', 'rows', 'nonzeros')
    assert [getattr(decomposed.metrics, s) for s in sizes] == [getattr(whole.metrics, s) for s in sizes], (
        'the sizes are those of the whole model, which no build of it measured'
    )
    layout = {p.relative_to(tmp_path / 'whole').as_posix() for p in (tmp_path / 'whole').rglob('*')}
    written = {p.relative_to(tmp_path / 'decomposed').as_posix() for p in (tmp_path / 'decomposed').rglob('*')}
    assert sorted(layout - written) == [
        'answer/dual',
        'answer/dual/balance.parquet',
        'answer/dual/budget.parquet',
        'answer/dual/capacity.parquet',
    ], 'the archive holds no duals, as a mixed-integer solve holds none'
    assert sorted(written - layout) == ['answer/decomposition.parquet', 'answer/reasons.parquet'], (
        'it says why, as a mixed-integer solve does, and adds one row of how it was decomposed'
    )
    stamp = json.loads((tmp_path / 'decomposed' / 'answer' / 'format.json').read_text())
    assert stamp['layout'] == json.loads((tmp_path / 'whole' / 'answer' / 'format.json').read_text())['layout'], (
        'the new file raises no layout'
    )
    assert 'decomposition' in stamp['outputs'], 'and the stamp names it, which an older reader drops'
    back = sps.read_archive(tmp_path / 'decomposed')
    assert back.decomposition == BENDERS, 'the archive rebuilds the decomposition it was solved with'
    assert back.decomposition_record == decomposed.decomposition_record._replace(specsolve_run='decomposed'), (
        'and its outcome, as the run wrote it'
    )
    assert sps.read_archive(tmp_path / 'whole').decomposition is None, 'a solve of the whole model has none'
    assert back.objective == pytest.approx(whole.objective, rel=1e-6), 'the archive reads back the same objective'
    assert sps.solve(back.spec, back.sources).objective == pytest.approx(whole.objective, rel=1e-6), (
        'the archive solves again as the whole model'
    )


def test_each_slice_of_a_sweep_is_decomposed():
    two = {**SOURCES, 'load': pl.concat([SOURCES['load'].with_columns(draw=pl.lit(d)) for d in (0, 1)])}
    two['load'] = two['load'].with_columns(pl.col('value') * (1 + pl.col('draw')))
    swept = sps.solve_over(MONOLITH, two, sps.EachLabel('draw'), decomposition=BENDERS)
    plain = sps.solve_over(MONOLITH, two, sps.EachLabel('draw'))
    assert swept.records['objective'].to_list() == pytest.approx(plain.records['objective'].to_list(), rel=1e-6), (
        'each slice reaches what its whole model reaches, within 1e-6'
    )


def test_the_outcome_is_kept_beside_the_answer(decomposed, run):
    row = decomposed.decomposition_record
    assert row is not None
    assert (row.kind, row.converged, row.steps) == ('benders', True, 2), 'two steps, as the example takes'
    assert row.upper == pytest.approx(decomposed.objective), 'the upper bound is the objective'
    assert row.lower == pytest.approx(run.steps['lower'][-1]), 'the lower bound is the last master objective'
    assert json.loads(row.config) == BENDERS.to_dict(), 'the settings, as to_dict writes them'
    assert decomposed.decomposition == BENDERS, 'rebuilt from that row'


def test_settings_this_specsolve_does_not_take_fail_that_attribute_alone(decomposed):
    stale = replace(
        decomposed,
        _answer=replace(
            decomposed._answer,
            decomposition=decomposed.decomposition_record._replace(config='{"kind": "benders", "cuts": 3}'),
        ),
    )
    with pytest.raises(SpecsolveError, match=r"settings \['cuts'\], which this specsolve does not take"):
        _ = stale.decomposition
    assert stale.primal('cap').height == 2, 'every table still reads'
    other = replace(
        stale, _answer=replace(stale._answer, decomposition=stale.decomposition_record._replace(kind='lagrangian'))
    )
    with pytest.raises(SpecsolveError, match="kind='lagrangian'"):
        _ = other.decomposition


def test_a_sweep_keeps_one_outcome_row_per_slice(tmp_path):
    two = {**SOURCES, 'load': pl.concat([SOURCES['load'].with_columns(draw=pl.lit(d)) for d in (0, 1)])}
    swept = sps.solve_over(MONOLITH, two, sps.EachLabel('draw'), decomposition=BENDERS, archive=tmp_path / 'sweep')
    assert swept.decompositions is not None
    assert swept.decompositions['draw'].to_list() == [0, 1], 'keyed as the records are'
    back = sps.read_archive(tmp_path / 'sweep')
    assert back.decompositions is not None
    assert back.decompositions['converged'].to_list() == [True, True], 'and read back off the archive'
    assert sps.solve_over(MONOLITH, two, sps.EachLabel('draw')).decompositions is None, 'a plain sweep keeps none'


def test_a_stage_override_replaces_the_calls_options_and_is_recorded_redacted(tmp_path):
    """An option the solver does not record keeps its name and not its value, as provenance keeps it."""
    given = sps.Benders(
        first_stage=['cap'],
        lower_bound=0,
        max_steps=25,
        solver_options_master={'time_limit': 100.0, 'log_file': str(tmp_path / 'master.log')},
    )
    result = sps.solve(MONOLITH, SOURCES, solver_options={'random_seed': 3}, decomposition=given)
    config = json.loads(result.decomposition_record.config)
    assert config['solver_options_master'] == {'time_limit': 100.0, 'log_file': '<not recorded>'}, (
        'the override as provenance redacts it'
    )
    assert result.objective == pytest.approx(9600.0), 'the master solved with its own options reaches the oracle'


def test_a_start_is_the_first_stage_the_loop_begins_from(whole):
    """At the optimal first stage the first subproblem prices the answer: the upper bound is the oracle from step 0."""
    run = driven(BENDERS, MONOLITH, SOURCES, HIGHS, start=whole)
    assert run.steps['kind'][0] == 'optimality', 'the start is dispatchable, so the first cut is an optimality cut'
    assert run.steps['upper'][0] == pytest.approx(whole.objective, rel=1e-6), 'and its cost is the answer already'
    assert run.result.objective == pytest.approx(whole.objective, rel=1e-6), 'the answer does not change'


def test_a_start_outside_the_master_cuts_but_never_answers(whole):
    """Capacity 200 is past the master's bound of 100, so its cost sets no upper bound, while its cut still holds."""
    over = {'primal': {'cap': whole.primal('cap').with_columns(pl.lit(200.0).alias('value'))}}
    run = driven(BENDERS, MONOLITH, SOURCES, HIGHS, start=over)
    assert run.steps['upper'][0] == math.inf, 'the first step found no answer the whole model admits'
    assert run.result.objective == pytest.approx(whole.objective, rel=1e-6), 'the loop still reaches the oracle'


def test_a_start_below_a_first_stage_bound_cuts_but_never_answers():
    """Wind at 40 is under a lower bound of 50, while gas at 200 dispatches every snapshot alone."""
    floored = to_spec(
        {
            **MONOLITH.to_dict(),
            'variables': {
                **MONOLITH.to_dict()['variables'],
                'cap': {'dims': ['generator'], 'bounds': {'lower': 50, 'upper': 300}},
            },
        }
    )
    whole = sps.solve(floored, SOURCES)
    under = {'primal': {'cap': pl.DataFrame({'generator': GENERATORS, 'value': [40.0, 200.0]})}}
    run = driven(BENDERS, floored, SOURCES, HIGHS, start=under)
    assert run.steps['kind'][0] == 'optimality', 'the start is dispatchable'
    assert run.steps['upper'][0] == math.inf, 'but the whole model does not admit it, so it is not an answer'
    assert run.result.objective == pytest.approx(whole.objective, rel=1e-6), 'the loop still reaches the oracle'


def test_a_start_that_breaks_a_master_row_cuts_but_never_answers():
    """Within every bound, but over a budget of 150 the master holds alone."""
    tight = to_spec(
        {
            **MONOLITH.to_dict(),
            'constraints': {
                **MONOLITH.to_dict()['constraints'],
                'budget': {'dims': [], 'expression': 'sum(cap) <= 150'},
            },
        }
    )
    whole = sps.solve(tight, SOURCES)
    over = {'primal': {'cap': whole.primal('cap').with_columns(pl.lit(100.0).alias('value'))}}
    run = driven(BENDERS, tight, SOURCES, HIGHS, start=over)
    assert run.steps['upper'][0] == math.inf, 'the first step found no answer the whole model admits'
    assert run.result.objective == pytest.approx(whole.objective, rel=1e-6), 'the loop still reaches the oracle'


def test_a_decomposed_sweep_begins_each_slice_where_the_one_before_ended():
    two = {**SOURCES, 'load': pl.concat([SOURCES['load'].with_columns(draw=pl.lit(d)) for d in (0, 1)])}
    swept = sps.solve_over(MONOLITH, two, sps.EachLabel('draw'), decomposition=BENDERS)
    assert swept.decompositions is not None
    assert swept.records['objective'][0] == pytest.approx(swept.records['objective'][1], rel=1e-6), (
        'both slices hold the same data'
    )
    first, second = swept.decompositions['upper'].to_list()
    assert second == pytest.approx(first, rel=1e-6), 'the second begins at the first stage the first chose'
    plain = driven(BENDERS, MONOLITH, SOURCES, HIGHS)
    assert (
        swept.decompositions['steps'][1] == driven(BENDERS, MONOLITH, SOURCES, HIGHS, start=plain.result).steps.height
    ), 'the second slice takes the steps a loop started at that first stage takes'


@pytest.mark.parametrize(
    ('master', 'expected'),
    [
        pytest.param({}, ('highs', {'random_seed': 3}), id='neither-takes-the-calls'),
        pytest.param(
            {'solver_options_master': {'time_limit': 5.0}}, ('highs', {'time_limit': 5.0}), id='options-replace'
        ),
        pytest.param(
            {'solver_name_master': 'gurobi', 'solver_options_master': {}}, ('gurobi', {}), id='both-exactly-as-given'
        ),
    ],
)
def test_the_master_runs_on_what_it_is_given(master, expected):
    """The subproblem always takes the call's solver and options."""
    call = SolveOptions.of('highs', {'random_seed': 3}, None, ())
    loop = _Loop(sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, **master), MONOLITH, SOURCES, call)
    assert (loop._master_options.solver_name, loop._master_options.solver_options) == expected, (
        'the master solver and options, as the table in the docstring of Benders sets them'
    )
    assert loop._sub_options == call, 'the subproblem runs on what the call passed'


def test_a_named_master_solver_needs_its_options():
    with pytest.raises(SpecsolveError, match="the call's options are never carried to a master solver you name"):
        sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, solver_name_master='gurobi')


@pytest.mark.parametrize('options', [pytest.param(None, id='none'), pytest.param({}, id='empty')])
def test_the_masters_options_survive_the_archive(options, tmp_path):
    """``{}`` and ``None`` mean different things, so writing one out must not turn it into the other."""
    given = sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=25, solver_options_master=options)
    sps.solve(MONOLITH, SOURCES, decomposition=given, archive=tmp_path / 'run')
    assert sps.read_archive(tmp_path / 'run').decomposition == given, 'read back as it was passed'


def test_a_decomposition_holding_unrecorded_options_is_refused_and_a_recorded_one_reruns(tmp_path):
    """The archive keeps an option's name and not its value where provenance does not record it."""
    given = sps.Benders(
        first_stage=['cap'],
        lower_bound=0,
        max_steps=25,
        solver_options_master={'time_limit': 100.0, 'log_file': str(tmp_path / 'master.log')},
    )
    sps.solve(MONOLITH, SOURCES, decomposition=given, archive=tmp_path / 'run')
    back = sps.read_archive(tmp_path / 'run').decomposition
    assert back.solver_options_master == {'time_limit': 100.0, 'log_file': '<not recorded>'}, 'readable as archived'
    with pytest.raises(SpecsolveError, match="has values the archive did not record: 'log_file'"):
        sps.solve(MONOLITH, SOURCES, decomposition=back)
    recorded = replace(back, solver_options_master={'time_limit': 100.0})
    assert sps.solve(MONOLITH, SOURCES, decomposition=recorded).objective == pytest.approx(9600.0), (
        'with every value recorded, it reruns as is'
    )


def test_a_loop_cut_short_answers_iteration_limit():
    """One step only adds the feasibility cut, so no first stage has been priced and there are no values."""
    short = sps.solve(MONOLITH, SOURCES, decomposition=sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=1))
    assert short.termination_condition == 'iteration_limit'
    assert not short.has_primal, 'no subproblem was feasible, so no first stage was priced'
    assert math.isnan(short.objective)


def test_the_decomposition_writes_itself_as_plain_data():
    assert BENDERS.to_dict() == {'kind': 'benders', 'first_stage': ['cap'], 'lower_bound': 0, 'max_steps': 25}, (
        'the three fields with no default, and no field left at its default'
    )


BOUNDED = to_spec(
    {
        **MONOLITH.to_dict(),
        'variables': {
            **MONOLITH.to_dict()['variables'],
            'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 500}},
        },
    }
)


@pytest.mark.parametrize(
    ('call', 'match'),
    [
        pytest.param(
            lambda: sps.Benders(first_stage='cap', lower_bound=0, max_steps=5), 'one string', id='string-first-stage'
        ),
        pytest.param(
            lambda: sps.Benders(first_stage=['cap'], lower_bound=math.nan, max_steps=5),
            'is a number',
            id='nan-lower-bound',
        ),
        pytest.param(lambda: sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=0), '1 or more', id='no-steps'),
        pytest.param(
            lambda: sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, tolerance=-1),
            '0 or more',
            id='negative-tolerance',
        ),
        pytest.param(
            lambda: sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, feasibility='skip'),
            "'cuts' or 'refuse'",
            id='feasibility-word',
        ),
        pytest.param(
            lambda: sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, duals='master'),
            "None or 'subproblem'",
            id='duals-word',
        ),
        pytest.param(
            lambda: sps.solve(MONOLITH, SOURCES, decomposition=BENDERS, outputs={'basis'}),
            'no basis of the whole model',
            id='basis',
        ),
        pytest.param(
            lambda: sps.solve(
                MONOLITH, SOURCES, decomposition=BENDERS, start={'primal': {'p': pl.DataFrame({'value': [1.0]})}}
            ),
            'this start gives no value of',
            id='start-without-the-first-stage',
        ),
        pytest.param(
            lambda: sps.solve(MONOLITH, SOURCES, 'gurobi', decomposition=BENDERS),
            "leaves only with {'InfUnbdInfo': 1}",
            id='gurobi-without-rays',
        ),
        pytest.param(
            lambda: sps.solve(MONOLITH, SOURCES, decomposition=BENDERS, outputs={'reduced_cost'}),
            'Reduced costs come with the duals',
            id='reduced-cost-without-duals',
        ),
        pytest.param(
            lambda: sps.solve(BOUNDED, SOURCES, decomposition=BENDERS),
            "the subproblem variable 'p' has bounds",
            id='bounded-subproblem-variable',
        ),
        pytest.param(
            lambda: sps.solve(
                MONOLITH, SOURCES, decomposition=sps.Benders(first_stage=['cap'], lower_bound=1e6, max_steps=5)
            ),
            'below lower_bound',
            id='invalid-lower-bound',
        ),
        pytest.param(
            lambda: sps.solve(
                MONOLITH,
                SOURCES,
                decomposition=sps.Benders(first_stage=['cap'], lower_bound=0, max_steps=5, feasibility='refuse'),
            ),
            "feasibility='refuse' refuses it",
            id='infeasible-subproblem-refused',
        ),
        pytest.param(
            lambda: sps.solve(
                MONOLITH, SOURCES, decomposition=sps.Benders(first_stage=['cap', 'p'], lower_bound=0, max_steps=5)
            ),
            'names every variable',
            id='mathspec-refuses-the-split',
        ),
    ],
)
def test_what_the_loop_cannot_answer_exactly_is_refused(call, match):
    with pytest.raises((SpecsolveError, Exception), match=match):
        call()


def _at(slope: pl.DataFrame, proposal: pl.DataFrame) -> float:
    joined = slope.join(proposal.drop('step', strict=False), on='generator', suffix='_x')
    return float((joined['value'] * joined['value_x']).sum())


def assert_frame_close(got: pl.DataFrame, want: pl.DataFrame, what: str) -> None:
    assert got.columns == want.columns, f'{what}: the columns differ'
    assert got.schema == want.schema, f'{what}: the dtypes differ'
    keys = [c for c in want.columns if c != 'value']
    joined = (
        want.join(got, on=keys, suffix='_got', how='full', coalesce=True)
        if keys
        else want.with_columns(value_got=got['value'])
    )
    assert joined.height == want.height, f'{what}: the coordinates differ'
    assert ((joined['value'] - joined['value_got']).abs() <= 1e-6 * (1 + joined['value'].abs())).all(), (
        f'{what}: the values differ beyond 1e-6 relative'
    )
