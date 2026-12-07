"""Every installed solver ends each shared model as the model states, and answers it as HiGHS does.

Each of ``tests.models.MODELS`` runs on every installed solver that takes it. The
model states how its solve may terminate and whether it leaves values, and every
solver is checked against that, HiGHS included. Every other field is compared with HiGHS's, the reference
because it always ships, where HiGHS takes the model too:

- exactly, which record columns are null and which kinds the reasons refuse;
- within a tolerance, the record's numbers, the primal values and the
  activity, where the model has one optimum;
- duals and reduced costs only where the model has unique ones;
- a dual ray by the certificate it has to be, since rays are not unique.

Where a model allows more than one termination condition, it states each.
A difference that is a bug is in ``DIVERGENCES`` with the answer the solver
gives and the issue that tracks it. Any other answer fails, and so does an
entry that no longer differs, so the table only shrinks.
What only one solver does, its licence, its wording and its options, stays in
that solver's own file.
"""

from __future__ import annotations

from tests.models import (
    MODELS,
    SOLVER_CONFORMANCE_DIVERGENCES,
    Difference,
    Divergence,
    solver_conformance_unaccepted,
)


class TestTheDivergenceTable:
    def test_every_divergence_names_a_model(self) -> None:
        names = {model.name for model in MODELS}
        stray = sorted(key for key in SOLVER_CONFORMANCE_DIVERGENCES if key[1] not in names)
        assert not stray, f'these DIVERGENCES entries name no model, so nothing checks them: {stray}'

    def test_a_divergence_accepts_only_the_answer_it_names(self) -> None:
        declared = {'termination': Divergence('unknown', 2279, 'a bug')}
        named = solver_conformance_unaccepted({'termination': Difference('unknown', 'the model allows it')}, declared)
        assert not named, 'the answer an entry names is accepted'
        another = solver_conformance_unaccepted({'termination': Difference('other', 'the model allows it')}, declared)
        assert list(another) == ['termination'], 'a declared field that gives another wrong answer is not accepted'
        undeclared = solver_conformance_unaccepted({'has_primal': Difference(True, 'the model states False')}, declared)
        assert list(undeclared) == ['has_primal'], 'an entry accepts its own field and no other'
