# Decomposing a model

For a modeller whose model is too large to solve at once, and who wants the
answer to the question they asked rather than to a smaller one.

## What decomposition gives you

**Decomposition answers the question you asked, and most methods bound the error.**
A model too large to solve is usually made smaller instead: representative
days in place of a year, forty nodes in place of three hundred. Each smaller
model answers a different question, and nothing bounds how far its answer is
from the one you wanted. A decomposition splits the model into pieces and
solves them again and again in a loop. Where the method bounds the optimum from
both sides, the loop can stop at a gap you choose: stop at 1% and the answer is
within 1% of the optimum. Two methods below stop on something else. SDDP stops
once its lower bound stalls, and only estimates what its policy costs.
Progressive hedging stops once the scenarios agree, which bounds nothing until
you compute a lower and an upper bound beside it.

**The pieces are ordinary specs.** A piece that waits for a decision made
elsewhere takes that decision as a parameter. A cut, one row that teaches one
piece about another, is a row of a parameter table, so a loop appends data
and writes no YAML. `Model.update` puts each iteration's numbers on a model
that is already built ([Change it and solve again](../change.md)).

## Choosing a method

The structure of the model decides the method.

| The model | Method | How-to |
| --- | --- | --- |
| a decision made once, then a large operation that depends on it | Benders decomposition | [`examples/benders/`](https://github.com/fluxopt/specsolve/blob/main/examples/benders/README.md) |
| the same, under several scenarios with probabilities | the L-shaped method, one cut per scenario | — |
| the same, split by scenario rather than by stage | progressive hedging | — |
| many stages, with a random input in each | stochastic dual dynamic programming (SDDP) | — |
| blocks tied together by a few rows, such as a shared emissions cap | Lagrangian decomposition | [Solving blocks tied by a few rows with Lagrangian decomposition](../howto/decompose-lagrangian.md) |
| many blocks under a shared limit, each with choices that can be listed | column generation | — |
| a subproblem with a convex quadratic part | generalized Benders decomposition | — |
| an integer decision made once, solved in one branch-and-bound | Benders decomposition with lazy constraints | — |
| one large linear model with blocks along time, for a parallel solver | a file that marks each block | — |

## The whole model is the oracle

**specsolve always builds the whole model from the same sources**, so every
decomposed run has a reference answer: solve the model once, without
decomposing it, and compare. A tool that builds only the pieces has no such
reference. Every how-to here ends with these checks, and each test in the
repository makes the ones its method allows:

| Check | What a failure means |
| --- | --- |
| The decomposed objective equals the whole model's, within a stated tolerance. | The answer is wrong. |
| Every lower bound is at most the whole model's objective, and every upper bound at least, at every iteration. | A bound crossed the optimum, so the loop can stop early on a wrong answer. |
| The decomposed decision, fixed in the whole model, gives the optimum. | The objective is right and the decision is not, which a comparison of values misses when two decisions tie. |
| Every cut, at the whole model's optimal decision, is at most the true cost there. | A cut is invalid, and it cuts off the optimum without any error. |
| The assembled answer meets every row of the whole model. | Only the pieces accept the answer. |

The whole model only has to solve once, on data small enough for one solve.
A decomposition that passes these checks on small data is run on the large
data without them.

## What specsolve leaves to you

**specsolve owns no decomposition algorithm**
([#596](https://github.com/fluxopt/specsolve/issues/596)). Each how-to writes
its loop out, and the loop is yours to change. These are left to you:

- **Cut management.** Cuts accumulate, and nothing removes one that no longer
  binds.
- **Stabilisation.** The first iterations can jump between extreme decisions.
- **Convergence that stalls.** A tolerance that holds on small data may not
  hold when duals are degenerate.
- **The pieces as files.** Each piece is a spec beside the whole model's, and
  you keep the two in step.

[#2409](https://github.com/fluxopt/specsolve/issues/2409) lists the methods,
and [#1677](https://github.com/fluxopt/specsolve/issues/1677) what specsolve
offers a decomposition it does not run.
