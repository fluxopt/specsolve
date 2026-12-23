# Architecture

How the package is put together, for anyone who changes its structure or adds
a sink or an operator. A PR that changes the structure described here updates
this page.

[The walkthrough](walkthrough.md) runs the pipeline stage by stage. Its output,
[walkthrough.out](https://github.com/fluxopt/specsolve/blob/main/examples/walkthrough/walkthrough.out),
is asserted line for line by `tests/test_examples.py`.

## The pipeline

A spec compiles to a **closed program known before any data is touched**, so
it can be built two ways that mean the same thing. The package's build is the
*relational lane* (`_engine/`, `_sinks/` and the modules both read), a program
built as tables a sink reads. The test suite's
is *the linopy lane* (`tests/linopy_lane/`), a `linopy.Model`.

```mermaid
flowchart TB
    Y[YAML file] --> SPEC
    DATA[("your data<br/>parquet · polars · any Arrow table")] --> SRC

    subgraph MS["mathspec — another package, pinned in pyproject.toml: read · expand · resolve · judge · compile"]
        SPEC["<b>Spec</b> — what the file says<br/>fully resolved: names typed, dimensions checked, degree judged"]
        SPEC --> TS["typesetting/<br/>latex · typst · markdown<br/><i>a tool, not a stage</i>"]
        SPEC -->|".program"| PROGRAM["<b>Program</b> — what it means, the narrow waist<br/>what both lanes build from<br/>closed from both sides"]
    end

    SPEC -->|"the entries to attach against"| SRC
    SRC["<b>_sources.py</b> — flat<br/>data → the tidy tables, by name<br/><i>tidy_sources, the one function both lanes read data through</i>"]
    SRC --> ENC["<b>_encoding.py</b> — flat<br/>the tidy tables in their dimensions' own types<br/><i>labels known, no coordinate twice, no row refused missing</i>"]

    PROGRAM -->|"outside the program:<br/>LanguageError naming the construct"| ERR["load error<br/>(no fallback)"]
    PROGRAM -->|"the program"| QUERIES
    ENC --> ATTACH
    PROGRAM -->|"the program, the same one"| BUILD
    SRC --> LOAD

    subgraph REL["the relational lane"]
        direction TB
        subgraph ENG["_engine/ — what the contract around it is written against"]
            direction TB
            QUERIES["queries.py<br/>program → lazy queries · reads nothing"] --> ENGINE
            ATTACH["attaching.py<br/>fill · specialize · assumptions<br/>→ AttachedSources, frozen"] --> ENGINE["assembly.py + conditions.py<br/>every entry into the sink tables"]
        end
        ENG --> TABLES["_sinks/tables.py, the sink tables<br/>cols · obj · quad · rows · matrix · qmatrix · sos"]
        TABLES --> LPS["_sinks/writers.py<br/>a file, chosen by suffix<br/>.lp · .mps"]
        TABLES --> DIRECT["_sinks/, a solver<br/>the matrix in one call → the solver, chosen by name<br/>highs (ships) · gurobi · xpress (extras)"]
        DIRECT --> SOL["_answer/result.py<br/>joined by label, never dense"]
    end

    SOL --> ANS["<b>Result</b> — the lane runs to the answer<br/>objective · primal · dual · activity · evaluate<br/>polars tables you can join"]

    subgraph LIN["tests/linopy_lane/ — the linopy lane, not shipped"]
        direction TB
        LOAD["loader.py<br/>the tidy tables → xr.Dataset"] --> BUILD["builder.py<br/>evaluate the program"]
    end

    BUILD --> MODEL["<b>a linopy.Model</b> — the linopy lane stops here<br/>solved by the tests, and compared with the Result"]

    classDef laneL stroke:#b7791f,stroke-width:2px
    classDef laneR stroke:#3a7d44,stroke-width:2px
    classDef laneE stroke:#4a5fc1,stroke-width:2px
    classDef laneT stroke:#8b3a7d,stroke-width:2px
    classDef waist stroke:#4a5fc1,stroke-width:3px
    classDef flat stroke:#8a8578,stroke-width:2px,stroke-dasharray:4 3
    classDef data stroke:#b7791f,stroke-width:1.5px
    classDef out stroke:#3a7d44,stroke-width:2px
    class MS laneL
    class REL laneR
    class LIN laneE
    class TS laneT
    class PROGRAM waist
    class SRC,ENC flat
    class DATA data
    class ANS,MODEL out
```

- **The language is another package.** `mathspec` reads a file and compiles it
  to a `Program`. It cannot import anything here.
- **A source's shape is decided once, where a verb receives it.**
  `_sources.as_sources` turns every shape [the data contract](../reference/data.md)
  accepts into a read source, and refuses one its kind alone rules out. Every
  verb calls it on the sources it is given, so a pandas table is converted
  once however often a build, an update or a sweep reads it.
- **Both lanes read data through one function.**
  `_sources.tidy_sources` reads the read sources into tidy polars tables, and
  refuses what needs a dimension's labels to refuse.
- **Data reaches a build through one function, in seven steps.**
  `_api.attach_sources` reads a caller's sources and returns them twice: as
  the tidy tables, and as a build reads them. `tidy_sources` reads each
  source and holds it to its shape. `_encoding.encoded` turns each label into
  its dimension's own type and holds each table to its content: every label
  one its dimension has, no coordinate twice, and a row wherever the spec
  refuses to lack one. `attaching.attach` fills the missing rows a divisor or
  a power reads, specializes the program to what the data decides, and
  checks the spec's assumptions, all in `_engine/attaching.py`. The first
  two need only what the
  spec declares and sit outside the engine. The last needs the program's
  expressions and conditions. The linopy lane calls `attach_sources` too.
- **One function decides what either lane builds.** `_inputs.as_program`, which
  every verb compiles a spec through, returns a `Program` or raises
  `LanguageError`. `DataError` is what a source failed to supply. A spec the language accepts and this lane cannot build raises
  `SpecsolveError`, naming the rewrite.

## The phases

**A model's life is clocked in nine phases, and every step is in exactly one.**
[`Metrics`](../reference/api.md#specsolve.types.Metrics) defines what each
phase covers, and [the timings guide](../howto/timings.md#the-phases-of-a-solve)
draws the phases for a caller. The clock
is one mark (`Clock`, `_clock.py`): each public call starts it with
`Clock.start()`, and `Clock.lap(phase)` adds the time since the mark to that
phase and moves the mark, so the laps tile the call and a step between two
named ones is in the phase of the one after it. `lap` refuses a name that has
no `Metrics` column.
`tests/internals/answer/test_phases.py` holds the phases' sum to the CPU time of the calls,
within the return from one call and the entry into the next (50–110 µs, #2180).

**One build and solve, phase by phase.** Each band is a phase, titled with
the function that clocks it. A bold word is a step, as
[`Model.timings`](../reference/api.md#specsolve.types.Model.timings) names
it. A rounded box is the value one phase hands the next, and a thick one is
what `Model` keeps between calls.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    accTitle: One build and solve, phase by phase
    accDescr: Nine bands, one per phase, from load to archive. Each band holds its steps in the order they run and names the module behind each. Between two bands is the value the first hands the second.
    SPECFILE["a spec<br/>a YAML file or a mapping"]
    DATA[("sources<br/>parquet paths · tables · sequences")]

    subgraph LOAD["load · Model.__init__"]
        READSPEC["read, checked and compiled by mathspec<br/><i>as_spec and as_program, _inputs.py</i>"]
        READSOURCES["<b>read sources</b> · once per source<br/>a table, a path or one column, by its kind<br/><i>as_sources, _sources.py</i>"]
        READSPEC --> READSOURCES
    end
    SPECFILE --> READSPEC
    READSPEC --> PROGRAM(["Spec and Program"])

    subgraph TIDY["tidy · tidy_sources, _sources.py"]
        direction TB
        READ["<b>read</b><br/>every parquet path, at once"]
        SHAPE["<b>shape</b> · once per entry, then once over all<br/>its columns, their types, no null, each label once"]
        READ --> SHAPE
    end
    DATA --> READSOURCES
    READSOURCES --> READ
    PROGRAM --> READ
    SHAPE --> TABLES(["the tidy tables<br/>what sps.tidy returns and an archive holds"])

    subgraph ATTACH["attach · attach_sources, _api.py"]
        direction TB
        subgraph ENC["encoded, _encoding.py"]
            direction TB
            ENCODE["<b>encode</b> · per table and parameter<br/>each column into its dimension's type"]
            CONTENT["<b>content</b> · per table and parameter<br/>every label known, no coordinate twice, no refused gap"]
            ENCODE --> CONTENT
        end
        subgraph ATT["attach, _engine/attaching.py"]
            direction TB
            FILL["<b>fill</b><br/>the missing rows a divisor or a power reads"]
            SPECIALIZE["<b>specialize</b><br/>each condition the data decides read once,<br/>and the program rewritten with them<br/><i>attaching.py</i>"]
            ASSUMPTIONS["<b>assumptions</b><br/>the spec's assumptions<br/><i>attaching.py</i>"]
            FILL --> SPECIALIZE --> ASSUMPTIONS
        end
        CONTENT --> FILL
    end
    TABLES --> ENCODE
    ASSUMPTIONS --> ATTACHED(["AttachedSources, frozen<br/>a Dimension per dimension, every table a lazy query,<br/>and the program specialized to them"])

    subgraph BUILD["build · Assembly, _engine/assembly.py"]
        direction TB
        ENTRIES["<b>variables</b> · <b>sos</b> · <b>constraints</b> · <b>objective</b> · one lap per entry<br/>an entry as lazy queries, collected, and given its solver indices;<br/>an update takes the entries that read no change as they stand<br/><i>queries.py, conditions.py, terms.py</i>"]
        MATRIX["<b>matrix</b><br/>every constraint's coefficients, stacked in row order"]
        SINKTABLES["<b>sink_tables</b><br/>cols · obj · rows · A · sos<br/><i>_sinks/tables.py</i>"]
        PLAN["<b>plan</b> · in an update that changes numbers alone, in place of matrix<br/>how the numbers of each entry it reaches follow from the parameters<br/><i>plans.py</i>"]
        ENTRIES --> MATRIX --> SINKTABLES
    end
    ATTACHED --> ENTRIES
    SINKTABLES --> BUILT(["BuiltModel, frozen<br/>the program, its data, the index tables and the sink tables"])

    subgraph HANDOFF["handoff · Model._handoff"]
        direction TB
        DIGEST["<b>digest</b> · in an update that builds every entry again, where a solver is loaded<br/>the loaded structure kept as a digest, and its build let go"]
        MATCH["<b>match</b><br/>a start= matched to this build<br/><i>readback.py, _encoding.py</i>"]
        CAPABILITY["<b>capability</b><br/>the sink can take this model<br/><i>_sinks/capabilities.py</i>"]
        LOADS["<b>solver_instance</b> or <b>push</b><br/>a solver loaded, or the new numbers pushed onto the loaded one"]
        GIVEN["<b>start</b><br/>the start given to the solver"]
        INSIDEHANDOFF["<b>solver</b> · after each lap that called the solver's library<br/>the time inside it, a row per function, split off that lap<br/><i>TimedLibrary, _sinks/solver.py</i>"]
        MATCH --> CAPABILITY --> LOADS --> GIVEN
        LOADS -.- INSIDEHANDOFF
    end
    BUILT --> MATCH
    GIVEN --> SOLVER(["the solver, holding the model"])

    subgraph SOLVE["solve · Model.solve"]
        RUN["Solver.run<br/><i>_sinks/: highs, gurobi, xpress</i>"]
        INSIDESOLVE["<b>solver</b><br/>the run and the vectors read, inside the library"]
        RUN -.- INSIDESOLVE
    end
    SOLVER --> RUN
    RUN --> VECTORS(["the solver's vectors and status"])

    subgraph READBACK["readback · Model.solve"]
        LAYOUT["result, _engine/readback.py<br/>each vector by coordinate"]
    end
    VECTORS --> LAYOUT
    LAYOUT --> RESULT(["Result over an Answer<br/>record · metrics · tables · reasons"])

    subgraph WRITE["write · Model.write"]
        WRITER["a writer, chosen by suffix<br/><i>_sinks/writers.py</i>"]
    end
    BUILT --> WRITER
    WRITER --> LPFILE[("an LP or MPS file")]

    subgraph ARCHIVE["archive · Model._solve"]
        PACK["the spec, the tidy tables and the answer written<br/>the metrics row last<br/><i>_archive_layout.py, _answer/layout.py</i>"]
    end
    RESULT --> PACK
    TABLES --> PACK
    PACK --> DISK[("the archive on disk")]

    RESULT -.->|"Model.update"| READ

    classDef value stroke:#4a5fc1,stroke-width:1.5px
    classDef kept stroke:#4a5fc1,stroke-width:3.5px
    classDef data stroke:#b7791f,stroke-width:1.5px
    class PROGRAM,ATTACHED,VECTORS,RESULT value
    class TABLES,BUILT,SOLVER kept
    class SPECFILE,DATA,LPFILE,DISK data
```

**An update takes the same road again, with a fork at three phases.**
[An update](#an-update) draws them.

**A result's metrics row is its share of the model's clocks**: `Clock.metrics`
builds the one `Metrics`, and `Model.solve` takes the laps since the previous
result was handed back. A sweep slice's row is its result's.
**The row is the archive's last member**, written after the zip is packed, so
`archive_seconds` covers every other member, and the result handed back
carries that row. Writing the row and landing the archive are in
`metrics()` alone (3.3–3.5 ms median, #2180). Closing the model comes
after the archive, and no phase holds it.

## An update

**`Model.update` runs the phases again and decides, at each fork, what it
can keep.** A six-sided box is a fork. A bold word is the step the
branch laps, as in [the diagram of a build](#the-phases).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    accTitle: An update, fork by fork
    accDescr: An update passes through tidy and attach, build, and handoff. At each it asks one question, and one branch keeps what the standing build or the loaded solver already holds.
    UPDATE["Model.update<br/>the names it is passed are the sources that changed"]

    subgraph READS["tidy and attach"]
        direction TB
        INMEMORY{{"is every changed source a parameter in memory,<br/>at the coordinates it had, read as numbers alone,<br/>and no dimension or mapping read from a file?"}}
        VALUES["its values taken, no attach<br/>a <b>shape</b> lap for it"]
        TOUCHED{{"for each parameter:<br/>was its own source replaced,<br/>or the labels of one of its dimensions?"}}
        AGAIN["read and checked again<br/>a <b>shape</b>, an <b>encode</b> and a <b>content</b> lap for it"]
        KEPT["taken as the standing build read it<br/>no lap"]
        EVERY["every time: each dimension and mapping,<br/>then <b>fill</b>, <b>specialize</b> and <b>assumptions</b>"]
        INMEMORY -->|yes| VALUES
        INMEMORY -->|no| TOUCHED
        TOUCHED -->|yes| AGAIN
        TOUCHED -->|no| KEPT
        AGAIN --> EVERY
        KEPT --> EVERY
    end
    UPDATE --> INMEMORY

    subgraph BUILDS["build"]
        direction TB
        NUMBERS{{"do the changed sources change numbers alone,<br/>at the coordinates they had?"}}
        APPLIED["applied to the standing build<br/>its indices kept, and only the entries those numbers feed worked out again<br/><b>plan</b>, those entries and <b>sink_tables</b>, with no <b>matrix</b>"]
        WHOLE["built whole<br/>every step, as a first build takes them"]
        NUMBERS -->|yes| APPLIED
        NUMBERS -->|no| WHOLE
    end
    EVERY --> NUMBERS
    VALUES --> APPLIED
    APPLIED --> SAME

    subgraph HANDS["handoff, at the next solve"]
        direction TB
        SAME{{"where a solver is loaded:<br/>same structure, same options,<br/>every quadratic row's coefficient as it was loaded?"}}
        PUSHED["<b>push</b><br/>the new bounds, costs, constants<br/>and linear coefficients onto the loaded solver"]
        LOADED["<b>solver_instance</b><br/>the solver closed and loaded again"]
        SAME -->|yes| PUSHED
        SAME -->|no| LOADED
    end
    WHOLE --> SAME

    classDef fork stroke:#b7791f,stroke-width:2px
    class INMEMORY,TOUCHED,NUMBERS,SAME fork
```

**What an update is passed decides the first fork** (`_api.attach_sources`): a
parameter's checks read its own source and the labels of each of its
dimensions, so a parameter is kept only where none of them was passed.
**What the changed parameters feed decides the next** (`plans.moved_values`):
each must have the coordinates it had, and every condition and amount that
reads one must read as it did. No quadratic constraint's coefficients may read
one. `UpdatePlan.apply` then works out the numbers of the entries that read
them, and every other part is the same object. A coefficient that becomes zero,
or stops being zero, changes the pattern of its own constraint alone: the part
an update gives holds exactly the coefficients a build would give. A model
whose structure changed takes the `solver_instance` branch at the handoff.
**The loaded solver decides the last** (`Solver.keeps`, `_sinks/solver.py`).

## The public API

**Three modules hold the public API.** `specsolve` holds what a caller calls,
`specsolve.types` every type a call returns, and `specsolve.errors` what a call
raises or warns, the language's errors included. Every other module starts
with an underscore and is internal. `tests/test_architecture.py` refuses a
public name outside `__all__` and a new module named without an underscore, and
[the Python API](../reference/api.md) renders exactly what each `__all__` holds.

**Nothing in the public API constructs math or reaches the program.** The YAML file
is the model, and Python runs it.

## Hard rules

*`tests/test_architecture.py` encodes these, and CI's bare-install job proves
the dependency claims.*

0. **The layers are ordered, and imports prove it.** Every module imports only
   downward, at module level. An undeclared in-function import fails the build
   (`DELIBERATE_LAZY_IMPORTS`).
1. **The program is the whole language, and the language is upstream.** The
   program that crosses is fully resolved: macros and named expressions without
   `cases:` are substituted, and `Spec.expand` expands `piecewise:` first.
   Every `mathspec` import names the package, never a module inside it.
2. **The engine knows nothing about linopy, xarray or YAML, and holds no state.**
   It imports nothing from the package but `errors.py` and `_messages.py`
   (`ENGINE_MAY_IMPORT`), and no contract module names a module inside it.
   `_engine/` is functions over frozen values: `attach`, `Assembly.run` and the
   read-back. `Model` holds the build, the solver and the clock between calls.
3. **One language, two builds, and linopy only in the linopy lane.** Both pass
   `_inputs.as_program`, and nothing under `src/` imports linopy. The three files
   that build on one side only are in
   [Verification](verification.md#the-same-language-but-not-every-build).
4. **A YAML file is self-contained.** No Python-side state may change what a
   file means.
5. **The public interface is a declared spec, not a Python API.** There is no
   API to construct a spec, hand in a program, or populate a registry
   ([the public API](#the-public-api)).

## The program, node for node

**The program is the vocabulary both lanes speak.** The table gives what the file
writes and what the relational query does with it. The linopy lane's call is in
[what a construct becomes in the linopy lane](verification.md#what-a-construct-becomes-in-the-linopy-lane).
`tests/test_docs_site.py` holds the table to `mathspec.program.Expression`'s
subclasses.

**Fan-in** says how an output row's coordinates relate to the input's
(`terms.fan_in`). Anything but one-to-one mixes several coordinates into one row, so
absence is pushed into the operand first
([#1142](https://github.com/fluxopt/specsolve/issues/1142)).

| program node | the file writes | fan-in | the relational query |
| --- | --- | --- | --- |
| `Constant` | a number | one-to-one | a one-row constant term |
| `ParameterReference` | a declared name | one-to-one | its table as `(dims…, cval)` |
| `VariableReference` | a declared name | one-to-one | `(dims…, col_index, coeff=1)`, plus where it exists; at a read, its primal as a constant term with the same presence, a zero at every absent coordinate under `missing: 0` |
| `Dual` | `dual(c)` | one-to-one | at a read only: the constraint's rows beside its share of the dual vector, a constant term present exactly where a row stands |
| `Negate` | `-x` | one-to-one | the value column negated |
| `Add` | `x + y`, `x - y` | one-to-one | the two lists of terms concatenated |
| `Multiply` | `x * y` | one-to-one | a join on the shared dimensions, a constant factor with a reduction under it added up to one value per coordinate first; two variable factors pair into a quadratic term |
| `Divide` | `x / p` | one-to-one | a **left** join, so a divisor parameter with no row leaves a null to report; where the divisor is absent, so is the quotient; a divisor with a reduction under it is added up to one value per coordinate first; at a read, a divisor that is zero makes the quotient absent |
| `Power` | `p ** q` | one-to-one | an inner join and `pow`, each side with a reduction under it added up to one value per coordinate first |
| `Sum` | `sum(x)`, `sum(x, over=d)`, `sum(x, over=c, by=t[m])` | many-to-one | the summed dimensions projected away — no aggregate; over the axes of a `Join` under it, one inner join with the dimension's table on the columns the join matches, the dropped dimensions traded for the added ones, and a dimension with members fans a label out to every group |
| `Join` | `at(x, by=t[m])` | one-to-one | the dimension's table joined on the columns read, the key coming back, fanning out; a `Join` that opens axes stands only under the `Sum` over them |
| `Translate` | `shift(x, along=d, offset=n)` | one-to-one | a remap through the dimension's `POSITION`, modulo its size under `wrap` |
| `WindowSum` | `sum_back(x, along=d, window=w)` | one-to-many | a row lands at every position whose window reaches it — no aggregate |
| `Cases` | a named expression's `cases:` block | one-to-one | each region's value cut to its own condition and the lists of terms concatenated |
| `ExpressionReference` | the name of an `expressions:` entry | one-to-one | its body, queried where the name stands |

**The engine only builds.** Every refusal about the shape of a file is made
upstream. The engine raises `DataError` about the data, and `SpecsolveError`
for the one construct the language accepts and this lane cannot build (#1137).

**Neither reduction aggregates.** A `Sum` drops columns or, through a
table, swaps them, and a `WindowSum` replicates rows. Every duplicate collapses once, in the
terminal `SUM(coeff) GROUP BY row, col` at assembly.

## The relational lane

**The spine is one module per box**: `attaching.py`,
`queries.py`, `assembly.py`, `_sinks/`, and `readback.py`, which lays a
solve's vectors out as a `Result`. `scope.py` sits under them all. `Model`
(`_api.py`) runs the lifecycle over them.

**`AttachedSources` and `BuiltModel` are frozen**, so a build that raises
leaves no model.

**Tables are tidy.** Every column specsolve names itself is an
[internal column](#internal-names), under the `specsolve_` prefix a dimension
cannot take. Parameters are
`(dims…, value)`. A variable's index table is `(dims…, COL)`. A linear expression is `(dims…, COL, COEFF)` plus a
constant term. An absent coordinate is a missing row, and broadcasting is a join.

**A bound with a row at every coordinate is read by position** (`AttachedSources.dense_values`).
A variable built at every coordinate lists them in its index table in position
order, so a bound over the same dimensions, in the same order and dense, is
attached to it row for row. Every other read is a join.

**Solver indices are contiguous `0..n-1`, row-major over the coordinate product, absent coordinates skipped.**
So `COL` is the solver column, `ROW` is the solver row, and a build is
the same from run to run. `update` puts the numbers that moved onto a loaded
solver by position, a linear row's coefficients included. Where many
coefficients moved, HiGHS and Gurobi take the whole model again, with the basis
they had, as that is faster than one call for each. Where an update changes only bounds, costs, right-hand
sides or a linear constraint's coefficients, at the coordinates they had, the
engine keeps the indices and works out only the entries they feed
(`UpdatePlan`).

**The program is affine.** No node adds variables or constraints. Binary and
integer are a column type, `sos:` is a table of its own, and `Spec.expand` writes
a formulation out.

**A table is the boundary in both directions.** `_inputs.py` reads a caller's
table through the Arrow PyCapsule protocol, and a `Result` hands back polars.

**Sinks read the sink tables** (`SinkTables`): `cols`, `obj`, `rows` and the
matrix in CSR, with `quad`, `qmatrix` and `sos` where a model has them. A sink
declares what it can ingest (`Capabilities`, `_sinks/capabilities.py`). A solver is chosen by
name from `SOLVERS`, and a writer by suffix from `WRITERS`.

## Module map

| Module | Role |
|---|---|
| `mathspec` (a dependency) | the whole language |
| `types.py` | public: every type a call returns |
| `errors.py` | public: the error tree |
| `_api.py` | the functions that take a spec, `Model`, which holds a build and its solver and runs the lifecycle, and `Start` |
| `_clock.py` | the clock a model's life is timed on: its laps, its runs, and the solves each run took |
| `_inputs.py` | what every function takes (`SpecLike`, `Source`), the compile (`as_program`), and a caller's table read through the Arrow PyCapsule protocol |
| `_sources.py` | a caller's data read into tidy tables, each shaped to its declared columns (`tidy_sources`) |
| `_encoding.py` | `encoded`: the tidy tables in their dimensions' own types, each checked against its labels and coordinates, and a start read against a build |
| `_archive_layout.py` | what an archive holds, and the writing of one |
| `_archive.py` | reads an archive back: `read_archive`, `scan_archive` and `read_inputs` |
| `_collect.py` | how polars materialises a lazy table |
| `_parquet.py` | every parquet file, through polars, or pyarrow where polars has none |
| `_names.py` | the columns specsolve writes beside a spec's own, and every internal column |
| `_attached.py` | the data a program is built against: `AttachedSources`, a `Dimension` per dimension, `Positions`, and the dense values read by position |
| `_messages.py` | a wording two modules raise |
| `_engine/scope.py` | the program, its attached data, and the variables' index tables built so far |
| `_engine/queries.py` | program → lazy queries, as terms |
| `_engine/terms.py` | the terms an expression turns into: linear, quadratic or constant, and where each is present |
| `_engine/tables.py` | a dimension table as a join reads it, and `shift` and `sum_back` |
| `_engine/conditions.py` | a `where:` condition as a boolean query, the coordinates it admits, and the placement each entry gets |
| `_engine/attaching.py` | what a model makes of its data: missing rows filled, the program specialized, assumptions checked |
| `_engine/assembly.py` | one build: every entry into its share of the sink tables, the checks that the data is there where it is read |
| `_engine/reads.py` | the sources each entry reads, so an update knows which entries a change reaches |
| `_engine/plans.py` | how each entry's numbers follow from the parameters, worked out once and applied by every update of numbers |
| `_engine/readback.py` | a row, a solve and a named expression, read back by coordinate, and a start laid onto a build |
| `_sinks/tables.py` | what every sink reads |
| `_sinks/capabilities.py` | what a sink can ingest |
| `_sinks/` | how a built model leaves: a solver by name, a writer by suffix ([README](https://github.com/fluxopt/specsolve/blob/main/src/specsolve/_sinks/README.md)) |
| `_answer/` | one solve's answer as plain data, `Answer`: its record, its metrics, its tables, why a table is not there, the outputs a solve is asked for, and the solve status on two axes |
| `_answer/records.py` | the rows an answer records: `Record`, `Metrics` and `Provenance`, and the `SolverSettings` read back from one |
| `_answer/layout.py` | an answer on disk, written and read back, and the `ANSWER_LAYOUT` stamp |
| `_answer/result.py` | what a caller reads an answer through: `Result`, and what a build says of itself |
| `_sweep/axes.py` | how a sweep cuts its sources, what each slice is built from, and the stitch back |
| `_sweep/solve_over.py` | a sweep's driver: one plan per slice, folded |
| `_sweep/sweep.py` | `Sweep`, and its answer as an archive holds it, written slice by slice and read back |

**The lane imports nothing else from the package but `errors.py` and
`_messages.py`.** The lane is `_engine/`, `_sinks/`, `_answer/`, `_clock.py`,
`_collect.py`, `_attached.py`, `_names.py` and `_parquet.py` (`LANE`). No module imports
linopy, and none imports xarray at module level.

## Internal names

The names the code uses for its own parts. The names a caller meets are in
[the glossary](../reference/glossary.md).

**Lane**
: One way to build a spec: the relational lane, which is this package, or
  the linopy lane under `tests/linopy_lane/`, which builds a `linopy.Model`
  and is what every build is checked against.

**Compile** and **specialize**
: Compile turns a spec into its `Program`, through `_inputs.as_program`,
  the one function every verb compiles a spec through. Specialize rewrites
  that program with what the data
  [settled](../reference/glossary.md#how-it-runs): each atom of a condition,
  a comparison or a defined test, that holds everywhere or nowhere becomes its
  literal, and an entry it empties holds no row (`attaching.specialized`). The
  attached sources hold the specialized program, and a build reads it.

**TimedLibrary**
: The proxy every solver reaches its library through (`TimedLibrary`,
  `_sinks/solver.py`). Each attribute read or set on the native object it
  wraps, and each method called on it, adds its wall time to the model's
  `LibrarySeconds` (`_clock.py`), and the next lap logs that time as its own
  `solver` row. A call that starts the clock first drops it, as after an
  `infeasible_subsystem` between two solves. A member wraps its library's
  module and each object it creates in `_load`, before calling them.

**Read source**
: A source as `as_sources` leaves it for every reader after a verb's entry
  (`ReadSource`, `_inputs.py`): a path, which stays one until `tidy_sources`
  reads every path at once, a polars table, one polars column for any
  sequence, a `{label: value}` dict, or one number. numpy, pandas and plain
  Python sequences become a column by one rule, `_inputs.read_column`.

**Attached sources**
: The caller's data as every query reads it (`AttachedSources`,
  `_attached.py`). `tidy_sources` checks each source's shape: its columns,
  their types and no null. `encoded` checks its content: its labels are its
  dimensions', no coordinate has two rows, and none lacks one where the spec
  refuses that. Inside the build, a column of string labels is an `Enum` in
  the labels' order, and a column over a dimension with members each tuple's
  position. `readback` returns the `Enum` as a `String` and a position as its
  tuple's struct
  ([the type of a label](../reference/data.md#the-type-of-a-label)). The
  engine reads a member from the dimension's table, never off a label.

**Positions**
: The product of some dimensions, each coordinate at its row-major position,
  the last dimension running fastest (`Positions`, `_attached.py`). It is the
  one home of that arithmetic. Data is read by join, keyed by its dimension
  columns, or by position, keyed by that position, where it is dense
  (`AttachedSources.dense_values`).

**Query builder**, **expression query**, **condition query** and **table join**
: `QueryBuilder` (`queries.py`) turns a program's expressions into polars
  lazy queries, as an expression's terms (`ExpressionTerms`). An expression
  query is one call of it: the builder, and where the expression stands —
  the context a message names, whether a product of two variables is
  admitted, whether a quotient is reported (`_ExpressionQuery`). A condition
  query turns one `where` into a boolean column of a table, joining each
  leaf's parameter or dimension table onto the table once (`_ConditionQuery`,
  `conditions.py`). A table join matches a table to a dimension table on the
  dimensions the call joins on, and trades them for the ones it adds
  (`tables.table_join`); join is mathspec's word.

**Term**, **presence** and **region**
: One additive term of an expression, over its own dimensions: linear,
  quadratic or constant; where the variable under it exists; the part of a
  `cases:` block it covers (`terms.py`). A presence is the coordinates of a
  few key dimensions that something exists at, and it stands for every
  coordinate of the other dimensions.

**Internal column**
: A column specsolve names itself, a member of `_names.InternalColumn`: a dimension
  table's label and position, the sink tables' columns, the archive's run,
  and every column a build adds for a while and drops. One of several is told
  apart by `InternalColumn.of`. The suite refuses such a name spelled, or built
  from the prefix, anywhere else. A caller sees one only in an archive: the
  run stamp, beside every table's dimensions there. Every other column a caller sees in a table shaped by a spec is
  a plain word, a member of `_names.PublicColumn`: `value`, which a caller
  writes in a source table and reads in every table an answer comes back as,
  and is the one name a dimension is refused, and a constraint row's
  `variable`, `coordinate` and `coefficient`, which a caller only reads.

**Admitted coordinates**
: The coordinates of some dimensions that a condition admits, read off the
  data once per build (`conditions.admitted`). An entry's index table, its
  presence and a `cases:` region under one condition are all cut to that one
  table.

**Placement**
: Where one entry sits in the solver's vectors (`Placement`,
  `conditions.py`): its index table, which gives the solver index of each
  coordinate the entry is built at, and the contiguous run of indices it
  takes, its share of a solver vector. A solver index is the position of a
  column or a row in the solver, never a label. An entry built at every
  coordinate of its dimensions is dense, and a term placed on it computes its
  index from its own coordinate; any other joins the index table.

**Gap** and **constant**
: A gap is a coordinate a table has no row for, or a row with no value. A gap
  in a divisor or a bound is refused, and a gap `missing:` covers reads as
  that value. The constant is what a constraint compares its variables to: its
  constant terms, moved to the right, one number per row
  (`assembly.constant_query`). The optimality gap of a solve is the other use
  of the word, and is written out in full.

**Build** and **standing build**
: A build turns the attached sources into the sink tables (`Assembly`,
  `assembly.py`), and a `BuiltModel` freezes it. The standing build is the
  `BuiltModel` an update starts from.

**Kept entry**
: An entry of the standing build that reads no source an update moved, and no
  variable that does (`Kept`, `assembly.py`; `EntryReads`, `reads.py`). It is the
  same part in the new build. Where an entry before it grew or shrank, its
  columns are numbered again and nothing else of it changes
  (`Assembly.run_again`). A moved source is one whose table is another table,
  so one given again as it was moves nothing.

**Share**
: What one entry adds to the sink tables: a constraint's rows, its part of
  the matrix and of the quadratic matrix; the objective's linear and
  quadratic parts and its constant (`_ConstraintShare`, `_ObjectiveShare`,
  `assembly.py`). A share is collapsed once its repeats are summed and its
  zeros dropped (`_CollapsedShare`).

**Update plan**, **formula** and **factor**
: An update plan is how the numbers of each entry follow from the parameters
  (`UpdatePlan`, `plans.py`). An entry gets its plan when an update first
  reaches it (`VariablePlan`, `ConstraintPlan`, `ObjectivePlan`, each a
  `VectorPlan` per vector), read off the query builder that built it. A
  formula is a run of numbers of one entry: a sum of products, and what stands
  beside them that no parameter moves (`Formula`, `Product`). A factor is a
  parameter, or a quotient or power of parameters, which no product gives
  (`Factor`). What an update reached is the entries that read a parameter that
  moved (`Reached`). A constraint's plan has a place for every coefficient some
  value could make nonzero, and the part it gives leaves the zeros out, as a
  build does. A full build answers where a number is infinite or has no value,
  or where a formula does not give the number that stands.

**Push** and **structure digest**
: A loaded solver keeps its load while the model's structure is the one it
  loaded, with each quadratic constraint's linear part within 1e-12 relative
  of the one it holds (`Solver.keeps`). It is then pushed the numbers that
  moved, and no others. An update that leaves every pattern as it was hands
  the same `ModelStructure` on, so nothing is compared. A model with entries
  built again is compared against the structure that was loaded, or, where no
  entry was kept, against the digest the solver kept of it, as the old build is
  released.

**Sink tables**
: Everything a sink reads of a built model, and nothing more: the tables, the
  column and row vectors, the matrix a chunk at a time (`SinkTables`,
  `tables.py`).

**Structure** and **numbers**
: The two halves of the sink tables. The structure is what a loaded solver
  cannot take in place: the counts, the sparsity pattern, each row's
  comparison, each column's type, every set and each quadratic constraint
  (`ModelStructure`). The numbers are the vectors an update may change: the
  bounds, costs, constants and coefficients (`ModelNumbers`).

**Part**
: One variable, constraint or the objective of a built model, with its own
  structure and numbers, its rows counted from its own first (`ModelParts`,
  `tables.py`). An update puts a new part in place of each one it works out again
  and hands the others on as the same objects, so what did not change is
  known without a comparison.

**Changes**
: The numbers that moved since the loaded solver last took any: for each
  vector, the indices that moved and their new values (`Changes`,
  `VectorChange`, `tables.py`). Only the arrays of a part made anew are
  compared to find them (`moved_since`).

**Answer** and **kind**
: What one solve answered, as plain data: its record, its metrics, its tables
  by kind and name, and the reason a table is not there (`Answer`,
  `_answer/`). A kind is one table family of an answer: `primal`, `dual`,
  `expression`, and each output `outputs=` asked for (`ENTRIES`, each output's an
  `OutputKind` in `OUTPUT_KINDS`). A `Result`
  reads an answer, a sweep keeps one per slice, and an archive's `answer/`
  holds one.

**Run stamp**
: The `specsolve_run` column an archive adds to every table. Names that start
  with `specsolve_` are reserved.

**Slice**, **horizon table** and **slice files**
: A slice is one model of a sweep (`Slice`, `_sweep/axes.py`). A
  window's horizon table names the labels each slice keeps, so a windowed
  table is put back over the dimension it cut. Slice files are a sweep's
  answer on disk, one file per slice and name, written as the fold goes
  (`SliceFiles`, `_sweep/sweep.py`).

**Carry**, **stitch** and **the wire**
: One slice's answer copied into the next slice's data, checked against the
  program before a slice is cut (`CarryRule`, `_sweep/axes.py`); the way from
  a windowed sweep's tables back to one answer over the dimension it cut
  (`Stitch`, `_sweep/axes.py`); how a slice's sources cross to a worker
  (`_sweep/solve_over.py`).

**Slicing**
: A sweep's sources sliced along its axis, with the spec, its program, the
  carry, the keys and the stitch checked on the way: what a sweep, a
  slice built alone and an archive read back all start from (`Slicing`,
  `_sweep/solve_over.py`).

**Collect engine** and **parquet backend**
: Which polars engine materialises a table: a build within
  `assembly.IN_MEMORY_REACH`
  columns and rows uses the in-memory engine (`_collect.py`). Which library
  reads and writes a parquet file: polars, or pyarrow where polars has none, as
  in the browser (`_parquet.py`).

### Words the code does not use

Each word on the left is a retired name for a part of the code.
`tests/test_words.py` refuses it as it refuses the words in
[the glossary's table](../reference/glossary.md#words-this-project-does-not-use).

| Not | Write |
| --- | --- |
| `wave` | batch, for variables built in one collect |
| `null constant`, `null constants` | undefined constant, for a value that is null or not finite |
| `positional term`, `positional terms` | a term read by position |
| `join path` | read by join |
| `parameter column`, `parameter columns` | a parameter read by position |
| `laid out`, `lays out` | by coordinate, for a vector's values beside their coordinates |
| `constant side`, `constant sides`, `right-hand side`, `right-hand sides` | constant, for what a constraint compares its variables to |
| `left-hand side`, `left-hand sides` | the row's terms; activity, for their value at the solution |
| `lhs` | the row's terms; `lhs` only for a constraint's left side as written |
| `rhs` | constant, for a row's number; `rhs` only for a constraint's right side as written |
| `walk`, `walked` | join, for reading a table through a dimension table (`table_join`) |

## Extension checklists

**Add a macro or named expression:** edit YAML.

**Add a sink:** a module in `_sinks/` named for it, with its class in
`SOLVERS`, or one line keyed by suffix in `WRITERS`. Its dependency
sits behind an extra, imported inside the function. The
[README](https://github.com/fluxopt/specsolve/blob/main/src/specsolve/_sinks/README.md)
is the full list.

**Add a tool that reads a spec:** a package of its own that depends on
`mathspec`, not on this one.

**Add an operator:** first
[in mathspec](https://mathspec.readthedocs.io/en/latest/contributing/#adding-an-operator),
landed and tagged. Then here: the linopy lane's call, the query builder's case, the
engine, and a differential test through a solver and the LP writer.
[The nightly canary](https://github.com/fluxopt/specsolve/blob/main/.github/workflows/canary.yml)
checks the two halves have not drifted.
