"""Every installed solver ends each shared model as the model states, and answers it as HiGHS does, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import specsolve as sps
from specsolve.errors import SpecsolveError
from specsolve.types import Record
from tests.models import (
    MODELS,
    SOLVER_CONFORMANCE_DIVERGENCES,
    Difference,
    Model,
    solver_conformance_unaccepted,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl
    from mathspec import Spec

REFERENCE = 'highs'

#: Record columns that say who solved and when, which differ by design.
PER_SOLVE = frozenset(
    {
        'solved_at',
        'specsolve_run',
        'slice_axis',
        'slice',
        'solver',
        'solver_version',
        'solver_options',
        'specsolve_version',
        'mathspec_version',
    }
)

#: Record columns the model states, so no solver is compared with HiGHS on them;
#: ``status`` is ``status_of`` the termination condition.
STATED = frozenset({'status', 'termination_condition', 'has_primal'})

#: Record columns a limit decides: a search stopped early has proved a bound or
#: has not, by where its solver was, so a model that ends at a limit compares
#: neither with HiGHS.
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
        if name in PER_SOLVE or name in STATED:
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
        for name in model.spec.get(entries, {}):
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


def _differences_from_highs(model: Model, got: sps.types.Result, expected: sps.types.Result) -> dict[str, Difference]:
    """Every field of *got* the model does not state that departs from *expected*, HiGHS's answer to the same model."""
    found = _record_differences(model, got.record, expected.record)
    reasons, reference_reasons = _refused(got), _refused(expected)
    if reasons != reference_reasons:
        found['reasons'] = Difference(sorted(reasons), f'HiGHS {sorted(reference_reasons)}')
    found |= _value_differences(model, got, expected)
    return found


def _differences(model: Model, solver_name: str) -> dict[str, Difference]:
    """Every field of *solver_name*'s answer to *model* that is not what it has to be.

    HiGHS is checked against what the model states and to the ray, and is not compared with itself. Neither is a solver
    compared with it on a model HiGHS refuses and that names no ``reference`` for it to answer instead.
    """
    with _solved(_spec_for(model, solver_name), model, solver_name) as got:
        found = _stated_differences(model, got)
        if model.constant is not None and (why := _ray_difference(model, got)) is not None:
            found['dual_ray'] = why
        if solver_name != REFERENCE and _refusal(model, REFERENCE) is None:
            with _solved(_spec_for(model, REFERENCE), model, REFERENCE) as expected:
                found |= _differences_from_highs(model, got, expected)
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
        assert not agreed, f'{solver_name} now answers {model} rightly on {agreed}: delete those DIVERGENCES entries'
