# How this suite is built

Six tiers. A new test lands in the cheapest tier that can catch its failure,
using the harness that serves it — not a hand-rolled copy.

| tier | the claim | the harness |
|---|---|---|
| **corpus sweeps** | every model in the repo loads, round-trips, stays inside the language, and its gallery page is current | `helpers.SPEC_PATHS` (= `tools.constructs.models()`) — one list, so a model added anywhere is covered the day it lands |
| **differential** | the same YAML means the same thing on the linopy lane and the relational one — the same objective, and the same shape in columns and rows — and in the written LP file, with `lp=True` | `tests.differential.differential()`; importing it *is* the `[linopy]` guard. `at_a_point()` for a read: no solver, every coordinate compared |
| **probes** | one mechanism each, pinned on the smallest model whose data can reach it | `models.DISPATCH_SPEC` + `helpers.override`, or a purpose-built module constant |
| **cases** | a model, its data and one call give what the case states: an objective, a row count, a table of values, or a refusal and its words | an entry in `tests/frozen/<construct>.yaml`, run by `test_frozen.py`; no Python |
| **goldens** | an example prints what the docs show | `helpers.run_example` + `assert_golden`; regenerate with `--update-golden` |
| **fuzz** | a random model and its data, drawn from a seed, passes every oracle: both lanes build, read at a point, solve and write the LP alike, and a shuffle of the table rows moves nothing | `python -m tests.fuzz --seeds 0:2000` runs a campaign and `--reduce` shrinks a seed's findings; `test_fuzz.py` keeps each reduced finding as a strict `xfail`. CI (`fuzz.yml`) runs `pixi run fuzz` on every pull request, which compares a thousand seeds with `tests/fuzz/baseline.json` both ways, and `pixi run fuzz-fresh` every night, which fails only on a kind `tests/fuzz/kinds.json` does not name |

## Three categories

The tiers say how a test checks. A category says how much it matters, and
every test and every case has exactly one:

| category | what it holds |
|---|---|
| **Contract** | a promise a user can read: a table, an example or a stated behaviour on a docs page, a public docstring, the language reference, or the gallery and ports; a refusal the docs print as a rule |
| **Refusals** | what specsolve refuses beyond that, and the words it uses |
| **Edge cases** | corner inputs, `#nnn` regressions, and what no page states |

A module nests its claim classes under `TestContract`, `TestRefusals` and
`TestEdgeCases`, in that order, after its helpers. A frozen group files its
cases under `contract`, `refusals` and `edge_cases`. `pytest -k Contract`
runs the first category across the suite, `-k Refusals` and `-k EdgeCases`
the others. The modules that test the repository itself take none, and
neither do the fuzzer's findings. `test_suite_layout.py` checks it.

`examples/ports/` cuts across the tiers: the one corpus checked against optima
that did not come from us (`conftest.port`, `references.json`) — data and
reference committed *because* the provenance is external.

**Across the lanes, compare the model — not the answer.** The corpus sweep
compares the two lanes' **coefficient matrices**, constraint by constraint,
canonically: each constraint as the sorted multiset of its rows, each row as
the sorted multiset of its coefficients, so the claim survives the two lanes
numbering rows and columns in their own entry order. Structure exactly,
values to a tolerance — the same coefficient reached by a different order of
operations differs in its last bit, and that is not a difference in the model.

That is the strongest cross-lane claim available, and the one an *answer*
cannot make. An LP with alternative optima has many optimal primal and dual
solutions, so comparing answers compares which vertex a solver happened to
reach: `genx_piecewise_fuel` agrees on the objective to nine decimals and
disagrees on a quarter of one dual vector, while its two matrices are
identical coefficient for coefficient ([#992]). Duals and primals are therefore **never**
compared lane to lane. A read at a point is the exception that proves
it: `at_a_point()` holds every variable at a seeded value rather than asking a
solver for one, so the point is the test's choice, and each lane's value of an
expression at it is a claim about the lane alone. That comparison sees a term in
a row that never binds, which an objective cannot.

A *recorded* dual is a different claim: that this instance has a **unique**
one, which is a property of the instance and something a port designs for
(#938). Both lanes owe it the same
answer, and both are asked — `test_ports` of the relational lane, the engine's
corpus sweep in `internals/engine/test_engine.py` of the linopy one, which
linopy-free `test_ports` cannot reach.

[#992]: https://github.com/fluxopt/specsolve/pull/992

## A case

A test that is one model, its data, one call and what came back is not
written in Python. It is an entry in the file of its construct under
`tests/frozen/`:

```yaml
by_parameter:
  spec:
    dimensions: {g: {dtype: str}, t: {dtype: int, ordered: true}}
    ...
  sources: {g: [a], t: [0, 1, 2], lead: {g: [a], value: [1]}}
  edge_cases:
    a-per-entity-offset-fills-its-own-edge-and-not-the-condition-under-it:
      why: Which coordinates are vacated is per entity; take at the last month is capped by nothing (#1049).
      sources: {usable: {t: [0, 1, 2], value: [1.0, 0.0, 1.0]}}
      lp: true
      both: {rows: 2, objective: 10.0}
```

A file is groups of cases that share a model. A group holds:

| word | what it holds |
|---|---|
| `spec` | a mapping, a path from the repository root, or the name of another group of the file, whose spec it shares |
| `sources` | the data its cases share: a mapping of columns is a table, a list is labels, a scalar is a scalar; a relation leaves out the label it does not map |
| `contract`, `refusals`, `edge_cases` | each case by its name in `pytest -k`, under its category |

A case holds:

| word | what it holds |
|---|---|
| `why` | one sentence with its `#nnn` |
| `patch` | dotted paths of the spec to replace |
| `sources` | the data it adds to the group's, or replaces by name |
| `solver`, `options`, `over`, `lp`, `tolerance`, `xfail` | which solver and how; `over:` makes a solve a sweep; `lp: true` re-solves the written file; the relative tolerance is 1e-9 unless stated, and `0` compares exactly; `xfail` is the reason a filed bug still fails |
| one call | `check`, `build`, `solve`, `both` for the two lanes, or `evaluate`, holding what it gives |

What a call gives is a refusal (`raises` with `says`, `matches`, `unsaid`, or the whole `message`), a
warning (`warns`), the model (`rows`, `columns`), the answer (`status`,
`termination`, `objective`, `primal`, `dual`, `expression`), a sweep (`keys`,
`objectives`), the reference lane (`linopy`), or for `evaluate`, the
`expression` and its `value`.
A table of values is a list in coordinate order, or a mapping by coordinate
such as `'a,0': 1.0`, with the dimensions in name order.
A model a Python test also reads is a file under `tests/frozen/models/`.
A word the runner does not read fails the file, so an expectation cannot be
skipped by a typo.

A test stays in Python where it needs more than that: a fixture of generated
data, a patched function, a file on disk, a solver's own handle, or two
answers compared with each other.

## Rules

- **A probe model is purpose-built.** A shared model cannot be assumed to
  express a failure: no data change moves a coefficient of
  `examples/dispatch.yaml`, because they are all 1 (#658). Build the smallest
  model whose data reaches the guard, with data small enough to read in a
  failure.
- **A probe moves to `tests/models.py` on its second importer.** Not before.
- **A model two modules solve lives in `tests/models.py`**, as a `Model` with
  its sources, or as a spec beside the function that makes its data. A `Model`
  declared there is in `MODELS`, so `test_solver_conformance.py` runs it on
  every installed solver that takes it. No test module imports from another;
  `test_suite_layout.py` checks it.
- **Three homes, by what is shared.** A model and its data are in
  `tests/models.py`; anything else two modules share is in `tests/helpers.py`;
  a fixture is in `conftest.py`, or in its module if no other module takes it.
  A fixture is taken by name and never imported, and it does what a function
  cannot: it sets something up and takes it down, runs once per parameter,
  solves once for a whole module, or skips. Data alone is a function or a
  constant, called where the test reads it, so a reader follows an import
  rather than a name. `test_suite_layout.py` checks both.
- **A test of the inside stands under `tests/internals/`.** A test that
  patches a function or reads a private name of specsolve goes in the folder
  of the component it reaches into: `engine`, `sinks`, `answer`, `sweep` or
  `sources`. A large topic keeps a file of its own there, and the small ones
  share `test_<component>.py`, a topic to a class. A module outside
  `internals/` calls specsolve as a user does. What the two halves of a topic
  share is in `tests/models.py` under the topic's banner, or in
  `tests/helpers.py` where it is not a model. `test_suite_layout.py` checks the rule, and names the
  modules that test the repository itself and so read what they check.
- **A claim about every output, or every shape of answer, is one test over the
  list.** `OUTPUT_KINDS` names the tables an output carries and
  `helpers.SWEEP_SHAPES` the shapes a sweep's answer takes: in memory, pooled,
  archived as it went, read and scanned. `internals/answer/test_answer.py` runs
  every output over every shape, so a new output or a new shape is covered by
  being listed, and a reader's own module keeps only what is particular to that
  reader.
- **A slice of a sweep is compared with that slice solved alone, on data with
  no tie.** A serial sweep starts each slice from the one before, so at a point
  with two bases it ends on the other one, and the reduced costs and the basis
  differ with nothing wrong. `scenario_sources()` has such a point: `mid` opens
  on a load of exactly wind's capacity. `internals/answer/test_answer.py` moves
  every load off it before it compares.
- **A test's docstring is one sentence and its `#nnn`.** What was wrong and
  how it was found are in the pull request the number names.
- **Every test stands in a class, under its category.** A module gives each
  claim it makes a class, named for the claim as a phrase:
  `TestWhatBindRefusesAndWhatItTakes`, not `TestBind`, nested in the category
  class of how much the claim matters. A module that makes one claim holds one
  class. A class takes a docstring where the name leaves something unsaid.
  `test_suite_layout.py` checks that no test stands outside one.
- **A claim decided at `to_spec` lives in mathspec's own suite** (#1150),
  and nothing there imports a tool — including `specsolve` itself, whose
  top-level namespace is the runner. The function the claim is *decided at* is the test, not
  the subject it is about: "a stray dimension is refused" is the language's, while
  "`check` reaches that refusal with no sources attached" is `check`'s and belongs
  beside it. The package docstring carries the rule and the two tests that
  deliberately span both halves.
- **Data is generated, seeded and feasible by construction**
  (`models.transport_data` is the model). Committed data needs one of two
  reasons: external provenance (the ports) or a golden whose diff is the
  review artifact.
- **linopy, xarray and pandas arrive through `tests.oracle`.** Its docstring
  says why any other spelling is a guard bypass; a function that hands out
  pandas imports it in its own body, so `tests/models.py` loads on a bare
  install.
- **A correctness guard lands with its mutation table** (AGENTS.md, Part 2):
  delete the guard, run the suite, show the result in the PR — a deletion the
  suite survives gets a probe first.
