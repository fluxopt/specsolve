# Sinks

How a built model leaves the engine — the boxes downstream of the engine in
[docs/development/architecture.md](../../../docs/development/architecture.md)'s pipeline, which
carries the argument for the split. This page is the membership list.

**Two families.** A **solver** takes the sink tables and runs them; a **writer**
takes them and renders them to a file. Everything else follows.

| | solver | writer |
|---|---|---|
| answers | a `Solver` subclass holding one model | `(tables, path, names) -> None` |
| chosen by | **name**, at the call — `solver_name='gurobi'` | **suffix**, from the output — `model.lp` |
| registry | `SOLVERS`, closed, holding the classes | `WRITERS`, closed |
| members | `highs.py` (`highspy`, ships), `gurobi.py` (`[gurobi]`: `gurobipy`, `scipy`), `xpress.py` (`[xpress]`), over `solver.py` | `write_lp_file` and `write_mps_file` in `writers.py` (nothing beyond polars) |

`tables.py` is what both read: the sink tables, and what a sink can ingest.

## Staying loaded

`solver.py` is what a solver **is**: a loaded model with a lifecycle, which is
linopy's shape and its word — their `Solver` is the persistent object too. It
holds no solver of its own, which is the whole reason it is allowed to exist
beside the members: it cannot carry an optional dependency across the fence
below, and sharing through it is what stops one member importing another.

The split is by who can answer. `loaded(current, name, …)` is the whole of
**reuse or load again**: it keeps a loaded solver exactly when it is the named
class, with the same options, and can take the new tables — closing and
replacing it otherwise, and starting the new one from the basis the old one
ended on. The base has the tables of the last load or `take`; a member owns
**the handoff**:

| | |
|---|---|
| `loaded(current, name, …)` | reuse or load again — the whole of that decision |
| `Solver.run(tables, basis=)` | `_solve`, then only the readers whose value the answer may carry, so every rule `SolveAnswer` states holds for every member; plus the refusal of a vector that does not span the model |
| `Solver.start(given)` | `_start`, plus the refusal of a basis or values that do not span the model; `None` starts from nothing |
| `Solver.basis()` | `_basis`, plus the refusal of one that does not span the model, in the model's order; `None` for a discrete model |
| `Solver.take(tables, earlier)` | `False` where the model has to be loaded again; else `_append` with the columns and rows the tables add, and `_push` with each number that is not the one the solver has |
| `Solver.infeasible_subsystem()` | `_infeasible_subsystem`, in the model's indices |
| `Solver.close()` | calls what `_load` handed back to release the model, and drops the handle |
| `_load(tables)` | hand the model over: a `Loaded`, the handle and what releases it |
| `_push(tables, changed)` | the bounds, costs, constants and coefficients at the positions `ChangedNumbers` lists |
| `_append(added)` | the columns of `Appended`, then its rows, after the ones the loaded model has |
| `_solve(tables)` | solve what is loaded and say how it ended, reading nothing back |
| `_solution(tables, dual=)` | a `SolutionVectors`: the objective, the primal and the activity off the last solve, and the duals where asked, or `None` |
| `_basis()` | the codes in `BASIS_STATUSES` of the columns and of the rows the last solve left, or `None` |
| `_start(given)` | set a `Basis` on the loaded model in the solver's own statuses, or hand it a value per column, as a MIP start where `self._is_discrete`; given `None`, discard the work the last solve did, keeping the model loaded |
| `_dual_bound(tables)` | the bound the solver's search proved on the optimum, the objective constant in it, or `None` where no search ran |
| `_dual_ray()` | after an infeasible solve: the certificate, or `None` |
| `_infeasible_subsystem()` | after an infeasible solve, on request: the rows and bounds that cannot hold together, in the solver's indices, or `None` |

The first seven are the family's and identical for everyone; the rest are a
member's, and are its own library's shape. A member hands back the library's
own arrays; the base checks their spans and makes them the answer's series.
A loaded model that took added rows and columns has them after all others, and
only the base knows (`_SolverOrder`): every index and every vector it gives a
member is in the solver's order, and every one a member returns is.
Nothing above the family decides which solver to keep or checks what one
returned — an engine hands over a `SinkTables` and is given an answer.

So a model rebuilt with new numbers (`model.update`) has them pushed onto what
the solver already holds. A solve carries the solver on by default;
`start=None` or an answer given calls `start(None)`, so the run begins as if
the model were new. A member with nothing to discard takes `None` as a no-op.
`start(None)` rather than a reload, because keeping the solver skips the handoff,
while carrying its progress wins or loses by model.

A **genuine rebuild** loads a fresh solver, which starts from the basis the old
one ended on, or cold where that is a discrete model or `start=None`.

A `Basis` is a code per
column and per row in `BASIS_STATUSES`, one vocabulary for every member, so a
basis HiGHS read warms Gurobi. It is positional, and the engine is what makes
it fit: `readback.earlier_indices` finds the index each column and row had in the
model solved last, by coordinate, and `carried` moves the basis along them, as `shifted` does for a solver that stays
loaded while a dimension moves to other labels;
`readback.matched_start` lays an earlier answer's onto the build. `start(values)` hands values over the same
way: an incumbent to a mixed-integer solve, and a primal to an LP where the
member's `lp_values` says it takes one.

The guard is `SinkTables.same_structure`: everything a re-solve may not change
is the same in the tables the solver has and in the new ones. Where they
differ, `SinkTables.extends` asks whether the new ones are the old ones with columns and
rows added, which `EarlierIndices` says whichever way the build was made.
`ChangedNumbers` is
then worked out once, in the base, and a member sends only that. A linear row
takes its new coefficients in place, a zero for one it has no more, and a
quadratic constraint, loaded whole, is loaded again. Where many coefficients
changed, HiGHS and Gurobi take all of them at once and get their basis back.
HiGHS does so past 100 that became zero or stopped being zero
(`ChangedNumbers.pattern_changes`), because each such call moves every
coefficient behind it.

The solver holds the tables of the model it was last given until it is given
the next, so between an `update` and its solve both are in memory. They share
every table the update left alone.

Neither family imports the other and no member imports a sibling —
`tests/test_architecture.py` reads all of that off the path, which is what
keeps `gurobipy` off the import path of a caller who solves with HiGHS.

## The contract

A sink takes a `SinkTables` and nothing else: the tables `cols`
(`LB`, `UB`, `DOMAIN`), `obj` (`COL`, `COEFFICIENT`), `rows` (`ROW`, `SENSE`,
`CONSTANT`), `matrix` (`COL`, `COEFFICIENT`) in CSR with its row starts, `quad`
(`SMALLER_COL`, `LARGER_COL`, `COEFFICIENT`), `qmatrix` (`ROW`, `SMALLER_COL`,
`LARGER_COL`, `COEFFICIENT`) and `sos` (`SOS_SET`, `SOS_TYPE`, `COL`,
`SOS_WEIGHT`), each column a member of `_names.InternalColumn`, plus
the counts it chunks by and the objective's sense and constant — those last
two live outside the tables because a constant has no column to attach to.

A sink never learns how the tables were filled, and the engine never learns
how they are read. That is the point: the MPS writer is a function beside the
LP writer, not another branch of the build.

The one thing sinks may share is a *projection* of those tables, never a step
of the work — `SinkTables.dense_columns`, which every solver reads — or a
family's shared code, which holds no member's own answer: `solver.py` is the
lifecycle without a solver in it, and `writers.py` renders a number, an index
and a name one way for both formats.

## Row-major, and the one format that is not

`matrix` is CSR, so every sink but one walks it by row and slices rather than
sorts. MPS is column-major — it hands a reader each column with its whole
column of the matrix — so `write_mps_file` sorts the matrix into `(col, row)` order
once and builds its own offsets from the result. That sort is the writer's
peak, and it is the only place in `sinks/` where the format, rather than the
engine, decides the order. The engine holds no column index because this is
its one reader, and building one on every build to serve it would be paid by
every caller who never writes a file.

## The tables not every sink takes

`cols`, `obj`, `rows` and `matrix` are the same question to every sink. `sos`,
`quad` and `qmatrix` are not. Take `sos`: Gurobi branches on a set, the LP
writer writes it as text, and HiGHS has no such concept at all. A sink **declares**
whether it takes one, in the descriptor *what a sink can ingest* below gives
it —

```python
supports = frozenset({'sos', ...})  # gurobi: addSOS, no binaries and no bound to have
# highs: left out, and the refusal names the way past it
```

— and `sinks.refusal(tables, name)` answers before the load, off the model
that was built, which is what `Model.check_sink(sink)` asks: a `sos:` block whose dimension has no labels builds no set and
asks for nothing, and the same goes for a square the data prices at zero or an
integer variable no column is built for. Nothing is
rewritten at the handoff: the language writes a set out itself,
`to_spec(...).expand()` stating each as binaries and linking rows, and that is
the model a sink without the concept is given. `_load`, `push`, `_solve` and the
span check see one model, the one that was built, so a member is written as
though `sos` were never there.

## How the three take the matrix

`matrix` is CSR, and two of the three want it that way: `highs.py` hands over
the three arrays and `xpress.py` hands `addRows` the linear rows' slice of
them. `gurobi.py` is the exception — `loadModel` reads the matrix by
column, so it transposes the CSR first, which is what the `[gurobi]` extra's
scipy is for.

The rest of what separates them is each library's own spelling, and the two
places it bites are worth naming because neither is a choice:

- **The objective's constant.** HiGHS and Gurobi have an attribute for it;
  Xpress spells it as the objective coefficient of column `-1`, *negated*.
- **Discarding a solve.** `Model.reset()` on Gurobi keeps the model and drops
  the solution, which is exactly `start(None)`. `problem.reset()` on Xpress
  clears the problem itself, so there it is what `close()` calls, and
  `start(None)` is the `keepbasis` control instead.

## Adding one

**A solver:** `<name>.py` named for the solver, defining a `Solver`
subclass named for it — its `name` and the underscored methods above — and the
class in the tuple `SOLVERS` is built from. What a caller is told about it, such
as `dual_ray_advice`, is a `ClassVar` beside them. Constructing it loads the
model and stops there, which is what `bench/` measures.
Import the solver **inside the function** and declare an extra for it — the
module boundary is the fence, the lazy import is what keeps this package free
to import for callers who will never use it. Copy linopy's status map for it
and pin the copy in `tests/internals/answer/test_solve_status.py`, including
anywhere you deliberately diverge. A reader reads one value and never tests the status or
the model: `Solver.run` calls it only where an answer may carry that value.
Where a start depends on whether the model is discrete, an integer column or a
set, read `self._is_discrete`, taken off the tables at the load, never the
solver's own attribute. Whether a search proved a bound is the
library's to say.

**A writer:** a `write_<format>_file` function in `writers.py`, and one line in
`WRITERS` keyed by suffix, holding a `Writer(write, capabilities)` — a function
has nowhere to carry a fact about itself, so the pair travels together. Render
through `number`, `digits` and `Names` rather than casting inline — that is
what makes two files describe one model to a reader holding both.

Either way it declares what it can ingest, and reads the tables as they
are — nothing here may materialise the model a second time — and nothing above changes. No method on the engine, no branch in `_api.py`,
no name in the public API.

## What a sink can ingest

`capabilities.py` is the second axis of [the
ceiling](https://mathspec.readthedocs.io/en/latest/about/what-counts-as-language/#what-each-tool-decides-for-itself) —
what a sink takes, as against what the language may say — and the module's
docstring is where each rule is argued. One descriptor per sink: a `ClassVar`
on a `Solver`, a field on a `Writer`.

Three callers read it, each off the built model, and between them a construct
a sink has no spelling for cannot reach that sink through any verb: `Model.check_sink`,
which asks without a solve, and the engine's `solve` and `write` — which ask
without being asked, a file written without the section being a different model
that parses and solves.

## Stable output

Two runs of one model produce the same bytes
([#109](https://github.com/fluxopt/specsolve/issues/109)). It is not free and it
is easy to lose: a parallel join hands back a group in whatever order it
finished it, so a sink that gathers a row's terms and *then* orders the rows
has already lost the order within one. Each writer emits one table of lines
carrying its own sort key instead, and sorts once. The solvers are ordered for
a different reason — `searchsorted` requires it, and the CSR `indptr` it
produces is only a row's extent if the rows it indexes are sorted.
