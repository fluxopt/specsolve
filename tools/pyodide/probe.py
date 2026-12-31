"""specsolve in Pyodide, before pyarrow is loaded and after, each answer checked against its closed form.

Run by ``run.mjs`` inside Pyodide, never by pytest. The polars there has no
streaming engine and no parquet. Before pyarrow: a solve and a sweep from
tables, the sweep over an axis read from JSON, an archive refused by name, and
the calls of [`CALLS`][], which a 32-bit NumPy may refuse.
After: the sweep archived as a zip and read back, and solved again from it.
"""

from __future__ import annotations

import json

import polars as pl

import specsolve as sps
from specsolve._collect import collect_engine

GENERATORS = ['wind', 'gas']
LOAD = [80.0, 90.0, 100.0, 70.0, 60.0, 120.0]
WIND, GAS_COST = 50.0, 40.0
SPEC = {
    'dimensions': {'g': {'dtype': 'str'}, 't': {'dtype': 'int'}},
    'parameters': {'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}, 'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['g', 't'], 'bounds': {'lower': 0}}},
    'constraints': {
        'limit': {'dims': ['g', 't'], 'expression': 'p <= cap'},
        'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) == load'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


#: The dispatch over scenarios that nothing ties together, so a sweep solves each on its own.
SCENARIOS = {
    **SPEC,
    'dimensions': {**SPEC['dimensions'], 'scenario': {'dtype': 'str'}},
    'parameters': {**SPEC['parameters'], 'load': {'dims': ['scenario', 't']}},
    'variables': {'p': {'dims': ['g', 'scenario', 't'], 'bounds': {'lower': 0}}},
    'constraints': {
        'limit': {'dims': ['g', 'scenario', 't'], 'expression': 'p <= cap'},
        'balance': {'dims': ['scenario', 't'], 'expression': 'sum(p, over=g) == load'},
    },
}

#: Each scenario's flat load, and the cost the gas pays to cover what the wind does not.
FLAT = {'low': 60.0, 'high': 120.0}
EXPECTED = {name: GAS_COST * (load - WIND) * len(LOAD) for name, load in FLAT.items()}


def _sources() -> dict[str, object]:
    return {
        'g': GENERATORS,
        't': list(range(len(LOAD))),
        'cap': pl.DataFrame({'g': GENERATORS, 'value': [WIND, 200.0]}),
        'cost': pl.DataFrame({'g': GENERATORS, 'value': [0.0, GAS_COST]}),
        'load': pl.DataFrame({'t': range(len(LOAD)), 'value': LOAD}),
    }


def _by_scenario() -> dict[str, object]:
    scenarios = pl.DataFrame(
        {
            'scenario': [name for name in FLAT for _ in LOAD],
            't': list(range(len(LOAD))) * len(FLAT),
            'value': [load for load in FLAT.values() for _ in LOAD],
        }
    )
    return {**_sources(), 'scenario': list(FLAT), 'load': scenarios}


def _objectives(sweep: sps.types.Sweep) -> dict[str, float]:
    return dict(sweep.records.select('scenario', 'objective').iter_rows())


def without_pyarrow() -> str:
    sources = _sources()
    assert collect_engine() == 'in-memory', "Pyodide's polars refuses the streaming engine, and the probe saw it"

    result = sps.solve(SPEC, sources)
    assert result.termination_condition == 'optimal', result.termination_condition
    expected = GAS_COST * sum(load - WIND for load in LOAD)
    assert abs(result.objective - expected) < 1e-6, (
        f'gas covers the load above the wind: {result.objective} != {expected}'
    )

    axis = json.loads(json.dumps(sps.EachLabel('scenario').to_dict()))
    objectives = _objectives(sps.solve_over(SCENARIOS, _by_scenario(), axis))
    assert objectives == EXPECTED, f'one solve per scenario, gas covering the flat load above the wind: {objectives}'
    try:
        sps.solve(SPEC, sources, archive='/tmp/refused')
    except sps.errors.SpecsolveError as refused:
        assert 'this polars was built without it' in str(refused), f'the refusal names parquet: {refused}'
    else:
        raise AssertionError("Pyodide's polars has no parquet, and archive= went ahead regardless")
    return (
        f'polars {pl.__version__}, specsolve {sps.__version__}: a solve, a sweep of {len(objectives)}, '
        f'and an archive refused for want of parquet'
    )


#: Gas gives two units for each it is paid for, so its coefficient is a sum of two, and wind has a bound of its own.
TWICE = {
    **SPEC,
    'parameters': {**SPEC['parameters'], 'extra': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {
        'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) + sum(extra * p, over=g) == load'},
    },
}


def _extra(wind: float) -> dict[str, object]:
    return {'extra': pl.DataFrame({'g': GENERATORS, 'value': [wind, 1.0]})}


def _paid(load: list[float], wind: float = WIND) -> float:
    """What the gas costs that covers each hour's *load* above the *wind*."""
    return GAS_COST / 2 * sum(hour - wind for hour in load)


def _updated(change: dict[str, object], expected: float) -> None:
    with sps.build(TWICE, _sources() | _extra(0.0)) as model:
        assert abs(model.solve().objective - _paid(LOAD)) < 1e-6, 'gas covers the load above the wind'
        found = model.update(change).solve().objective
    assert abs(found - expected) < 1e-6, f'{found} != {expected}'


def _a_label_more() -> None:
    load = [*LOAD, 100.0]
    hours = list(range(len(load)))
    _updated({'t': hours, 'load': pl.DataFrame({'t': hours, 'value': load})}, _paid(load))


def _a_coefficient_that_becomes_zero() -> None:
    _updated(_extra(-1.0), _paid(LOAD, wind=0.0))


def _a_reduced_cost() -> None:
    costs = sps.solve(TWICE, _sources() | _extra(0.0), outputs={'reduced_cost'}).reduced_cost('p')
    wind = costs.filter(pl.col('g') == 'wind')['value'].to_list()
    assert wind == [-GAS_COST / 2] * len(LOAD), f'a unit of wind more saves half a unit of gas: {wind}'


def _written(suffix: str) -> None:
    import highspy

    path = f'/tmp/model{suffix}'
    with sps.build(TWICE, _sources() | _extra(0.0)) as model:
        model.write(path)
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.readModel(path)
    solver.run()
    found = solver.getInfo().objective_function_value
    assert abs(found - _paid(LOAD)) < 1e-6, f'the file solves to {found}, not {_paid(LOAD)}'


#: Each call that counts the coefficients of a row in NumPy, whose own integer has 32 bits here, or streams a file.
CALLS = {
    'an update that adds a label': _a_label_more,
    'an update that turns a coefficient to zero': _a_coefficient_that_becomes_zero,
    'a reduced cost': _a_reduced_cost,
    'an .lp file': lambda: _written('.lp'),
    'an .mps file': lambda: _written('.mps'),
}


def beyond_a_solve() -> str:
    failed = {}
    for name, call in CALLS.items():
        try:
            call()
        except BaseException as error:  # a polars panic is no Exception
            failed[name] = f'{type(error).__name__}: {error}'
    assert not failed, f'{len(failed)} of {len(CALLS)} calls fail here: {failed}'
    return ', '.join(CALLS)


def with_pyarrow() -> str:
    archived = sps.solve_over(SCENARIOS, _by_scenario(), sps.EachLabel('scenario'), archive='/tmp/study.zip')
    assert _objectives(archived) == EXPECTED, 'the archived sweep answers as the one in memory did'
    study = sps.read_archive('/tmp/study.zip', '/tmp/study')
    assert _objectives(study) == EXPECTED, 'the archive reads back through pyarrow'
    assert study.primal('p').equals(archived.primal('p')), 'every value it wrote'
    again = sps.solve_over(study.spec, study.sources, study.axis)
    assert _objectives(again) == EXPECTED, 'and solves again from what it holds'
    return 'a sweep archived as a zip through pyarrow, read back and solved again from it'
