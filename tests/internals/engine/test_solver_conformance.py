"""Every installed solver ends each model of ``tests.models.MODELS`` as the model states, and answers it as HiGHS does.

A difference that is a bug is in ``DIVERGENCES`` with the answer the solver gives and its issue; any other answer fails,
and so does an entry that no longer differs, so the table only shrinks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from specsolve.types import Record
from tests.models import (
    MODELS,
    Difference,
    Divergence,
    Model,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl
    from mathspec import Spec


#: Every bug the suite knows of, by ``(solver, model, field)``.
SOLVER_CONFORMANCE_DIVERGENCES: Mapping[tuple[str, str, str], Divergence] = {
    ('xpress', 'limit_before_a_solution', 'termination'): Divergence(
        'unknown',
        2279,
        'the sink reads solstatus, which is NOTFOUND, and not stopstatus, which names the limit',
    ),
}


def solver_conformance_unaccepted(
    found: Mapping[str, Difference], declared: Mapping[str, Divergence]
) -> dict[str, str]:
    """Each difference in *found* that *declared* does not accept, with the answer it accepts where it names one."""
    unaccepted = {}
    for name, difference in found.items():
        if name not in declared:
            unaccepted[name] = str(difference)
        elif difference.got != declared[name].answer:
            unaccepted[name] = (
                f'{difference}; DIVERGENCES accepts only {declared[name].answer!r} (#{declared[name].issue})'
            )
    return unaccepted


REFERENCE = 'highs'

#: Record columns that say who solved and when, and those the model states, which no solver is compared on.
UNCOMPARED = frozenset(
    {'solved_at', 'specsolve_run', 'slice_axis', 'slice', 'solver', 'solver_version', 'solver_options'}
    | {'specsolve_version', 'mathspec_version', 'status', 'termination_condition', 'has_primal'}
)

#: Record columns a limit decides, by where its solver was when it stopped.
LIMIT_DECIDES = frozenset({'dual_bound', 'optimality_gap'})

TOLERANCE = {'rel': 1e-6, 'abs': 1e-6}

OUTPUTS = ('activity', 'reduced_cost')


def _solved(spec: Spec | Mapping[str, Any], model: Model, solver_name: str) -> sps.types.Result:
    options = model.options.get(solver_name)
    return sps.solve(spec, dict(model.sources), solver_name=solver_name, solver_options=options, outputs=OUTPUTS)


def _stated_differences(model: Model, got: sps.types.Result) -> dict[str, Difference]:
    """Where *got* ends otherwise than *model* states, which holds for HiGHS as for any solver."""
    found = {}
    if got.termination_condition not in model.termination:
        found['termination'] = Difference(got.termination_condition, f'the model allows {sorted(model.termination)}')
    if got.has_primal != model.has_primal:
        found['has_primal'] = Difference(got.has_primal, f'the model states {model.has_primal}')
    return found


def _record_differences(model: Model, got: Record, expected: Record) -> dict[str, Difference]:
    """Each record column that differs from HiGHS's, by name, leaving out what the model states."""
    found = {}
    for name in Record._fields:
        if name in UNCOMPARED:
            continue
        if name in LIMIT_DECIDES and 'terminated_by_limit' in model.termination:
            continue
        mine, theirs = getattr(got, name), getattr(expected, name)
        if (mine is None) != (theirs is None):
            found[name] = Difference(mine, f'HiGHS {theirs!r}')
        elif isinstance(mine, float):
            if model.determined and mine != pytest.approx(theirs, **TOLERANCE):
                found[name] = Difference(mine, f'HiGHS {theirs!r}')
        elif mine != theirs:
            found[name] = Difference(mine, f'HiGHS {theirs!r}')
    return found


def _table_difference(got: pl.DataFrame, expected: pl.DataFrame) -> Difference | None:
    """How *got* departs from *expected*: other coordinates, or values outside the tolerance."""
    if got.columns != expected.columns or not got.drop('value').equals(expected.drop('value')):
        return Difference(got.drop('value').rows(), f'HiGHS has coordinates {expected.drop("value").rows()}')
    if got['value'].to_list() != pytest.approx(expected['value'].to_list(), **TOLERANCE):
        return Difference(got['value'].to_list(), f'HiGHS {expected["value"].to_list()}')
    return None


def _value_differences(model: Model, got: sps.types.Result, expected: sps.types.Result) -> dict[str, Difference]:
    """Each table that differs, as ``kind:name``, over the kinds this model has unique values for."""
    kinds = []
    if model.determined and got.has_primal and expected.has_primal:
        kinds += [('primal', 'variables'), ('activity', 'constraints')]
    if model.unique_duals and got.has_primal and expected.has_primal:
        kinds += [('dual', 'constraints'), ('reduced_cost', 'variables')]
    found = {}
    for kind, entries in kinds:
        read = getattr(got, kind)
        for name in getattr(model.spec, entries):
            if (why := _table_difference(read(name), getattr(expected, kind)(name))) is not None:
                found[f'{kind}:{name}'] = why
    return found


def _ray_difference(model: Model, got: sps.types.Result) -> Difference | None:
    """Why *got*'s ray is not a certificate of infeasibility, or ``None`` where it is one."""
    assert model.constant is not None, 'a ray is checked only on a model that names its constants'
    try:
        weighted = sum(
            weight * constant
            for name, constants in model.constant.items()
            for weight, constant in zip(got.dual_ray(name)['value'].to_list(), constants, strict=True)
        )
    except SpecsolveError as refused:
        return Difference(None, f'a ray, which is refused: {refused}')
    return None if weighted > 0 else Difference(weighted, 'Σ weight · constant has to be positive')


def _differences(model: Model, solver_name: str) -> dict[str, Difference]:
    """Every field of *solver_name*'s answer to *model* that is not what it has to be; HiGHS is compared with no one."""
    with _solved(_spec_for(model, solver_name), model, solver_name) as got:
        found = _stated_differences(model, got)
        if model.constant is not None and (why := _ray_difference(model, got)) is not None:
            found['dual_ray'] = why
        if solver_name != REFERENCE and _refusal(model, REFERENCE) is None:
            with _solved(_spec_for(model, REFERENCE), model, REFERENCE) as expected:
                found |= _record_differences(model, got.record, expected.record)
                if (reasons := _refused(got)) != (reference_reasons := _refused(expected)):
                    found['reasons'] = Difference(sorted(reasons), f'HiGHS {sorted(reference_reasons)}')
                found |= _value_differences(model, got, expected)
    return found


def _spec_for(model: Model, solver_name: str) -> Spec | Mapping[str, Any]:
    """The spec *solver_name* answers: ``model.reference`` for HiGHS where the model has one."""
    return model.reference if solver_name == REFERENCE and model.reference is not None else model.spec


def _refused(result: sps.types.Result) -> set[tuple[str, str]]:
    """Which kinds, and which names of them, the answer's reasons say are not there."""
    return {(kind, name) for kind, names in result._answer.reasons.items() for name in names}


def _refusal(model: Model, solver_name: str) -> str | None:
    """Why *solver_name*'s capabilities refuse *model*, or ``None`` where it takes it."""
    with sps.build(_spec_for(model, solver_name), dict(model.sources)) as built:
        try:
            built.check_sink(solver_name)
        except SpecsolveError as refused:
            return str(refused)
    return None


class TestEdgeCases:
    class TestEverySolverOnEveryModel:
        @pytest.mark.parametrize('model', MODELS, ids=str)
        def test_every_solver_ends_as_the_model_states_and_answers_as_highs_does(
            self, model: Model, solver_name: str
        ) -> None:
            if (refused := _refusal(model, solver_name)) is not None:
                pytest.skip(refused)
            found = _differences(model, solver_name)

            declared = {
                key[2]: entry
                for key, entry in SOLVER_CONFORMANCE_DIVERGENCES.items()
                if key[:2] == (solver_name, model.name)
            }
            unaccepted = solver_conformance_unaccepted(found, declared)
            assert not unaccepted, (
                f'{solver_name} answers {model} wrongly, and DIVERGENCES does not accept it: {unaccepted}'
            )
            agreed = sorted(set(declared) - set(found))
            assert not agreed, (
                f'{solver_name} now answers {model} rightly on {agreed}: delete those DIVERGENCES entries'
            )

    class TestTheDivergenceTable:
        def test_every_divergence_names_a_model(self) -> None:
            names = {model.name for model in MODELS}
            stray = sorted(key for key in SOLVER_CONFORMANCE_DIVERGENCES if key[1] not in names)
            assert not stray, f'these DIVERGENCES entries name no model, so nothing checks them: {stray}'

        def test_a_divergence_accepts_only_the_answer_it_names(self) -> None:
            declared = {'termination': Divergence('unknown', 2279, 'a bug')}
            named = solver_conformance_unaccepted(
                {'termination': Difference('unknown', 'the model allows it')}, declared
            )
            assert not named, 'the answer an entry names is accepted'
            another = solver_conformance_unaccepted(
                {'termination': Difference('other', 'the model allows it')}, declared
            )
            assert list(another) == ['termination'], 'a declared field that gives another wrong answer is not accepted'
            undeclared = solver_conformance_unaccepted(
                {'has_primal': Difference(True, 'the model states False')}, declared
            )
            assert list(undeclared) == ['has_primal'], 'an entry accepts its own field and no other'
