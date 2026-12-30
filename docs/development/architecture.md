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
_relational lane_ (`_engine/`, `_sinks/` and the modules both read), a program
built as tables a sink reads. The test suite's
is _the linopy lane_ (`tests/linopy_lane/`), a `linopy.Model`.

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
        READ["<b>read</b><br/>every parquet path and lazy table, at once"]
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
        ENTRIES["<b>variables</b> · <b>sos</b> · <b>constraints</b> · <b>objective</b> · one lap per entry<br/>an entry as lazy queries, collected, and given its solver indices<br/>a share whose terms have factors read at their values<br/><i>queries.py, conditions.py, terms.py, factored.py</i>"]
        MATRIX["<b>matrix</b><br/>every constraint's coefficients, stacked in row order"]
        SINKTABLES["<b>sink_tables</b><br/>cols · obj · rows · A · sos<br/><i>_sinks/tables.py</i>"]
        KEPT["<b>kept</b> · in an update, one lap per entry it leaves alone<br/>its share of the standing build, its rows and columns renumbered"]
        REVALUED["<b>revalued</b> · in an update, one lap per entry with new numbers<br/>its share of the standing build, its numbers read at the values attached now<br/><i>factored.py</i>"]
        ENTRIES --> MATRIX --> SINKTABLES
    end
    ATTACHED --> ENTRIES
    SINKTABLES --> BUILT(["BuiltModel, frozen<br/>the program, its data, the index tables and the sink tables"])

    subgraph HANDOFF["handoff · Model._handoff"]
        direction TB
        MATCH["<b>match</b><br/>a start= matched to this build<br/><i>readback.py, _encoding.py</i>"]
        CAPABILITY["<b>capability</b><br/>the sink can take this model<br/><i>_sinks/capabilities.py</i>"]
        LOADS["<b>solver_instance</b> or <b>push</b><br/>a solver loaded, or the new numbers pushed onto the loaded one"]
        GIVEN["<b>start</b><br/>the start given to the solver"]
        MATCH --> CAPABILITY --> LOADS --> GIVEN
    end
    BUILT --> MATCH
    GIVEN --> SOLVER(["the solver, holding the model"])

    subgraph SOLVE["solve · Model.solve"]
        RUN["Solver.run<br/><i>_sinks/: highs, gurobi, xpress</i>"]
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

**`Model.update` runs the phases again and decides, at three of them, what it
can keep.** A six-sided box is a fork. A bold word is the step the
branch laps, as in [the diagram of a build](#the-phases).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    accTitle: An update, fork by fork
    accDescr: An update passes through tidy and attach, build, and handoff. At each it asks what changed, and one branch keeps what the standing build or the loaded solver already holds. In the build, an entry whose structure stands is kept, or its numbers are read again at the values attached now, and any other entry is built.
    UPDATE["Model.update<br/>the names it is passed are the sources that changed"]

    subgraph READS["tidy and attach"]
        direction TB
        TOUCHED{{"for each parameter:<br/>was its own source replaced,<br/>or the labels of one of its dimensions?"}}
        LISTS{{"does its table list<br/>the coordinates it had,<br/>with finite numbers of the same type?"}}
        SWAPPED["its values put in place of the old<br/>a <b>shape</b> and an <b>encode</b> lap for it"]
        AGAIN["read and checked again<br/>a <b>shape</b>, an <b>encode</b> and a <b>content</b> lap for it"]
        KEPT["taken as the standing build read it<br/>no lap"]
        EVERY["every time: each dimension and mapping,<br/>then <b>fill</b>, <b>specialize</b> and <b>assumptions</b>"]
        TOUCHED -->|yes| LISTS
        TOUCHED -->|no| KEPT
        LISTS -->|yes| SWAPPED --> EVERY
        LISTS -->|no| AGAIN --> EVERY
        KEPT --> EVERY
    end
    UPDATE --> TOUCHED

    subgraph BUILDS["build"]
        direction TB
        STRUCTURE{{"for each entry:<br/>does its structure stand, its coordinates<br/>and what its coefficients are made from?"}}
        ARITHMETIC{{"did a parameter change<br/>that it does arithmetic with?"}}
        ROWS{{"are the values its factors read<br/>at the rows they were at?"}}
        TAKEN["taken from the standing build, renumbered:<br/>a <b>kept</b> lap"]
        READ["taken from the standing build, renumbered,<br/>its numbers read at the values attached now,<br/>of a factored share only those a changed value is in:<br/>a <b>revalued</b> lap, or a <b>kept</b> one where no number is new"]
        BUILT["built, its own lap"]
        STACKED["<b>matrix</b> and <b>sink_tables</b><br/>the shares of a table with a built one stacked,<br/>then the new numbers written into the tables"]
        STRUCTURE -->|yes| ARITHMETIC
        STRUCTURE -->|no| BUILT
        ARITHMETIC -->|no| TAKEN --> STACKED
        ARITHMETIC -->|yes| ROWS
        ROWS -->|yes| READ --> STACKED
        ROWS -->|no| BUILT --> STACKED
    end
    EVERY --> STRUCTURE
    STACKED --> SAME

    subgraph HANDS["handoff, at the next solve"]
        direction TB
        SAME{{"where a solver is loaded:<br/>the same options, rows and columns,<br/>the same coefficients at zero,<br/>and every quadratic row's coefficient as it was loaded?"}}
        PUSHED["<b>push</b><br/>the bounds, costs, constants and linear coefficients<br/>that changed, onto the loaded solver"]
        LOADED["<b>solver_instance</b><br/>the solver closed and loaded again,<br/>an LP started from the basis it ended on, if any"]
        SAME -->|yes| PUSHED
        SAME -->|no| LOADED
    end

    classDef fork stroke:#b7791f,stroke-width:2px
    class TOUCHED,LISTS,STRUCTURE,ARITHMETIC,ROWS,SAME fork
```

**What an update is passed decides the first forks** (`_api.attach_sources`): a
parameter's checks read its own source and the labels of each of its
dimensions, so a parameter is kept only where none of them was passed. One
whose new table lists the coordinates of the table before, in the same order,
with finite numbers of the same type, passes every check that table passed, so
its values alone are read, whether they come as a table, a list, an array or a
mapping (`_revalued_parameters`, `_sources.py`).
**A dimension with as many labels as before takes the new ones first**
(`relabelled`, `_engine/relabelling.py`). The build reads a label by its
place, so the standing build is put at the new labels, place by place, the
values of its factored shares with it, and what follows sees no change of
labels. The next time window of a rolling horizon is then an update of numbers,
and `solve_over` passes it the cut and the carried sources alone. A dimension
whose labels a condition compares is left out (`AttachPlan.compared`), and what
reads it is built again. So is what reads a dimension whose new labels have
members in other places.
**What changed is found once, in `attach`** (`Change`, `_attached.py`): the names
that read otherwise than they did, and those of them with other labels or rows
at other coordinates. A condition, an assumption and an entry are each decided
from it.
**What an entry reads decides the next two.** `Reads` (`assembly.py`) collects
every name found anywhere in an entry, in two sets: the parameters it only does
arithmetic with, and every other name, which may decide its structure. The
structure stands where no name of the second set changed and no parameter of the
first has a row at other coordinates than before.
**An `Assembly` given the standing build keeps, revalues or builds each entry**
(`assembly.py`), in the order a first build takes them. One whose structure
stands is kept, or revalued where a parameter it does arithmetic with changed.
Any other is built, and so is one whose factors read values that are not at the
rows they were at. A variable built at the coordinates it had counts as
unchanged for the entries that read it. So a changed mask builds its variable
and the entries that read that variable, and the rest are kept, whatever their
new indices. A changed mapping counts under its own name, so an entry that is
over its subject and does not read it is kept.
**A term keeps each value of the data it reads as a factor** (`Term.factors`,
`terms.py`). The coefficient of a term under a variable is the number the model
wrote. Each factor names, row by row, the row of the values that number is
multiplied or divided by (`Factor`, `Values`). Where such a value is zero the
coefficient is zero too, so the row leaves the share as a zero the model wrote
does. The values are a parameter's own
tidy table, or what a query derives, collected. A power is derived, and so is a
sum added up before it is multiplied or divided by. A constant term keeps its
factors beside its values through a sum, an `at`, a `cases:` condition, a named
expression and a shift without a fill.
**A build collects each share whose terms have factors once, as a factored
share** (`Factored`, `factored.py`), and keeps it (`BuiltModel.factored`). Beside
the row and column of each number, the share has the number the model wrote and
the place of each value that number reads. Its numbers are the numbers the model
wrote, multiplied and divided by the values at those places. Those of one row
and column add up. A first build makes the coefficients of such a share this
way and collapses them as it does any share, so a build and an update make a
number by one function. The query of a
build then reads no value. An entry has up to three factored shares: its
coefficients, its products of two variables and its constants. A build writes
the constants its constant query gives. It keeps the factored constants for an
update only where they are the same to 1e-9.
**A revalued entry gets its numbers from its factored shares, put at the values
attached now.** Values derived from no parameter that changed stand. Where every
other is a parameter's own table and the constants are among the shares, that
table is read and no query of the entry is formed. Otherwise a second query
builder forms the entry's terms again. It collects the values a query derives,
and reads the constants as a build reads them. A share of coefficients reads
again only those a changed value is in, and remembers which they are for the
next update of that value. A coefficient that becomes zero leaves the matrix.
All of the entry's are then read again, and a constraint's rows counted again.
A share of coefficients has no row at a value that was zero, so an entry one of
whose values stops being zero is built. A variable's bounds are read as a build
reads them. So every way
an entry does arithmetic with a parameter is revalued: a product of several
parameters, a divisor, a power.
**New numbers go into the sink tables in one step, once every entry is decided**
(`Assembly._revalued`). The tables are the standing build's own where no entry
was built, and one without a new number stays the same object, so the handoff
has nothing to compare there.
**The loaded solver decides the last** (`Solver.take`, `_sinks/solver.py`): it
has the tables it was last given, compares the new ones with them, and takes
only what is new. Where the structure is another, as with a row or a column
more, or with a coefficient that becomes zero or stops being zero, the solver is
loaded again, so its indices are always the model's. It starts from the basis the
last solve ended on, if that left one and the solver and its options are the
same. `readback.carried_basis` lays it onto the new model by coordinate, from the
two builds alone, whatever the updates between them did. A solver that stays
loaded has its basis by position, so it is laid on again where a dimension took
other labels in place, as a time window does.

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

_`tests/test_architecture.py` encodes these, and CI's bare-install job proves
the dependency claims._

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

| program node          | the file writes                                       | fan-in      | the relational query                                                                                                                                                                                                                                                                                                             |
| --------------------- | ----------------------------------------------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Constant`            | a number                                              | one-to-one  | a one-row constant term                                                                                                                                                                                                                                                                                                          |
| `ParameterReference`  | a declared name                                       | one-to-one  | its table as `(dims…, cval)`, read by row: the number one and one factor, the table its values                                                                                                                                                                                                                                   |
| `VariableReference`   | a declared name                                       | one-to-one  | `(dims…, col_index, coeff=1)`, plus where it exists; at a read, its primal as a constant term with the same presence, a zero at every absent coordinate under `missing: 0`                                                                                                                                                       |
| `Dual`                | `dual(c)`                                             | one-to-one  | at a read only: the constraint's rows beside its share of the dual vector, a constant term present exactly where a row stands                                                                                                                                                                                                    |
| `Negate`              | `-x`                                                  | one-to-one  | the value column negated                                                                                                                                                                                                                                                                                                         |
| `Add`                 | `x + y`, `x - y`                                      | one-to-one  | the two lists of terms concatenated                                                                                                                                                                                                                                                                                              |
| `Multiply`            | `x * y`                                               | one-to-one  | a join on the shared dimensions, a constant operand with a reduction under it added up to one value per coordinate first; two variable operands pair into a quadratic term; a value of the data beside a variable is not multiplied in, and stays a factor of the term                                                           |
| `Divide`              | `x / p`                                               | one-to-one  | a **left** join, so a divisor parameter with no row leaves a null to report; where the divisor is absent, so is the quotient; a divisor with a reduction under it is added up to one value per coordinate first; at a read, a divisor that is zero makes the quotient absent; a divisor under a variable is a factor of the term |
| `Power`               | `p ** q`                                              | one-to-one  | an inner join and `pow`, each side with a reduction under it added up to one value per coordinate first                                                                                                                                                                                                                          |
| `Sum`                 | `sum(x)`, `sum(x, over=d)`, `sum(x, over=c, by=t[m])` | many-to-one | the summed dimensions projected away — no aggregate; over the axes of a `Join` under it, one inner join with the dimension's table on the columns the join matches, the dropped dimensions traded for the added ones, and a dimension with members fans a label out to every group                                               |
| `Join`                | `at(x, by=t[m])`                                      | one-to-one  | the dimension's table joined on the columns read, the key coming back, fanning out; a `Join` that opens axes stands only under the `Sum` over them                                                                                                                                                                               |
| `Translate`           | `shift(x, along=d, offset=n)`                         | one-to-one  | a remap through the dimension's `POSITION`, modulo its size under `wrap`                                                                                                                                                                                                                                                         |
| `WindowSum`           | `sum_back(x, along=d, window=w)`                      | one-to-many | a row lands at every position whose window reaches it — no aggregate                                                                                                                                                                                                                                                             |
| `Cases`               | a named expression's `cases:` block                   | one-to-one  | each region's value cut to its own condition and the lists of terms concatenated                                                                                                                                                                                                                                                 |
| `ExpressionReference` | the name of an `expressions:` entry                   | one-to-one  | its body, queried where the name stands                                                                                                                                                                                                                                                                                          |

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
the same from run to run. `update` puts new bounds, costs and constants
onto a loaded solver by position. A loaded solver takes a linear row's changed
coefficients in place, where the same ones are zero. An update takes the
entries it does not change from the standing build, their indices moved by how far
their first one moved (`Assembly`).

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

| Module                    | Role                                                                                                                                                                          |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mathspec` (a dependency) | the whole language                                                                                                                                                            |
| `types.py`                | public: every type a call returns                                                                                                                                             |
| `errors.py`               | public: the error tree                                                                                                                                                        |
| `_api.py`                 | the functions that take a spec, `Model`, which holds a build and its solver and runs the lifecycle, and `Start`                                                               |
| `_clock.py`               | the clock a model's life is timed on: its laps, its runs, and the solves each run took                                                                                        |
| `_inputs.py`              | what every function takes (`SpecLike`, `Source`), the compile (`as_program`), and a caller's table read through the Arrow PyCapsule protocol                                  |
| `_sources.py`             | a caller's data read into tidy tables, each shaped to its declared columns (`tidy_sources`)                                                                                   |
| `_encoding.py`            | `encoded`: the tidy tables in their dimensions' own types, each checked against its labels and coordinates, and a start read against a build                                  |
| `_archive_layout.py`      | what an archive holds, and the writing of one                                                                                                                                 |
| `_archive.py`             | reads an archive back: `read_archive`, `scan_archive` and `read_inputs`                                                                                                       |
| `_collect.py`             | how polars materialises a lazy table                                                                                                                                          |
| `_parquet.py`             | every parquet file, through polars, or pyarrow where polars has none                                                                                                          |
| `_names.py`               | the columns specsolve writes beside a spec's own, and every internal column                                                                                                   |
| `_attached.py`            | the data a program is built against: `AttachedSources`, a `Dimension` per dimension, `Positions`, and the dense values read by position                                       |
| `_messages.py`            | a wording two modules raise                                                                                                                                                   |
| `_engine/scope.py`        | the program, its attached data, and the variables' index tables built so far                                                                                                  |
| `_engine/queries.py`      | program → lazy queries, as terms                                                                                                                                              |
| `_engine/terms.py`        | the terms an expression turns into: linear, quadratic or constant, where each is present, and the factors each keeps                                                          |
| `_engine/tables.py`       | a dimension table as a join reads it, and `shift` and `sum_back`                                                                                                              |
| `_engine/conditions.py`   | a `where:` condition as a boolean query, the coordinates it admits, and the placement each entry gets                                                                         |
| `_engine/attaching.py`    | what a model makes of its data: missing rows filled, the program specialized, assumptions checked                                                                             |
| `_engine/assembly.py`     | one build: every entry into its share of the sink tables, the checks that the data is there where it is read, and which entries an update keeps, revalues or builds           |
| `_engine/relabelling.py`  | the standing build at other labels, each in the place of an old one                                                                                                           |
| `_engine/factored.py`     | a share of an entry whose terms have factors: the place of each value its numbers read, and the numbers those give in a build and in an update                                |
| `_engine/readback.py`     | a row, a solve and a named expression, read back by coordinate, and a start laid onto a build                                                                                 |
| `_sinks/tables.py`        | what every sink reads                                                                                                                                                         |
| `_sinks/capabilities.py`  | what a sink can ingest                                                                                                                                                        |
| `_sinks/`                 | how a built model leaves: a solver by name, a writer by suffix ([README](https://github.com/fluxopt/specsolve/blob/main/src/specsolve/_sinks/README.md))                      |
| `_answer/`                | one solve's answer as plain data, `Answer`: its record, its metrics, its tables, why a table is not there, the outputs a solve is asked for, and the solve status on two axes |
| `_answer/records.py`      | the rows an answer records: `Record`, `Metrics` and `Provenance`, and the `SolverSettings` read back from one                                                                 |
| `_answer/layout.py`       | an answer on disk, written and read back, and the `ANSWER_LAYOUT` stamp                                                                                                       |
| `_answer/result.py`       | what a caller reads an answer through: `Result`, and what a build says of itself                                                                                              |
| `_sweep/axes.py`          | how a sweep cuts its sources, what each slice is built from, and the stitch back                                                                                              |
| `_sweep/solve_over.py`    | a sweep's driver: one plan per slice, folded                                                                                                                                  |
| `_sweep/sweep.py`         | `Sweep`, and its answer as an archive holds it, written slice by slice and read back                                                                                          |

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
table's label and position, the sink tables' columns, and every column a build
adds for a while and drops. One of several is told apart by
`InternalColumn.of`. The suite refuses such a name spelled, or built from the
prefix, anywhere else. No caller sees one. Every column a caller sees in a
table shaped by a spec is a plain word, a member of `_names.PublicColumn`:
`value`, which a caller writes in a source table and reads in every table an
answer comes back as, and is the one name a dimension is refused, and a
constraint row's `variable`, `coordinate` and `coefficient`, which a caller
only reads.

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

**Attach plan**
: What attaching data to a program takes, worked out from the program once: its
conditions and assumptions with the names in each, the parameters whose gaps
are filled with a zero, the dimensions whose labels are compared, the order
the variables build in, and the expressions read more than once
(`AttachPlan`, `_attached.py`).

**Share**
: What one entry adds to the sink tables: a constraint's rows, its part of
the matrix and of the quadratic matrix; the objective's linear and
quadratic parts and its constant (`_ConstraintShare`, `_ObjectiveShare`,
`assembly.py`). A share is collapsed once its repeats are summed and its
zeros dropped (`_CollapsedShare`).

**Kept**, **revalued** and **built** entry
: What an update does with each entry. The structure of an entry is the
coordinates it is built at and what its coefficients are made from. Where that
stands, the entry is taken from the standing build and renumbered: kept where
none of its numbers changed (the step `kept`), revalued where the values
attached now give it new ones (the step `revalued`). Any other entry is built
(`Assembly`).

**Factor** and **values**
: A factor is what the numbers of a term are multiplied or divided by, kept
beside the term and not in its numbers (`Factor`, `Term.factors`,
`terms.py`). It is a column of the term's table that names, for each row, the
row of the factor's values. The values are a collected table with one row per
coordinate (`Values`). They are a parameter's own tidy table, under that
parameter's name, or what a query derived, such as a power or a sum added up
before a product. Either names the parameters it reads, and stands through an
update that changes none of them.

**Read by row**
: How a number reads a value of the data it is multiplied or divided by: its
term names the row of the values. The rows stand while the structure of the
model does. So other values at the same coordinates are other numbers, and no
query of the term runs. A constant term read by row is the number one and
one factor, its own values, collected.

**Factored share** and **place**
: One part of an entry's share whose terms have factors, as a build collects it
once (`Factored`, `factored.py`). The parts are a constraint's coefficients,
its products of two variables and its constants, and the same three of the
objective. A build keeps each by entry and by what the part is keyed by
(`BuiltModel.factored`). A factored share has the row and column of each
number its terms gave, the number the model wrote, and the place of each
value that number reads. A place is the index of a value in the share's
values, which stand one after the other behind the number one. A number with
a factor fewer than another reads the number one there. The share's numbers
are the numbers the model wrote, multiplied and divided by the values at
their places. Those with one row and column add up.

**Push**
: A loaded solver takes the numbers that changed pushed, in place of a reload,
where the two models have one structure: everything a re-solve may not
change (`SinkTables.same_structure`, `Solver.take`).

**Carried basis**
: The basis a solver ended on (`Solver.basis`), laid onto the next model by
coordinate, as `start=` lays an answer's, where that model has to be loaded
again or a dimension of it has moved to other labels
(`readback.carried_basis`). A column only the new model has starts at a bound,
a row basic; where the two models have one size, each takes the status of the
one it replaces.

**Sink tables**
: Everything a sink reads of a built model, and nothing more: the tables, the
column and row vectors, the matrix a chunk at a time (`SinkTables`,
`tables.py`).

**Answer** and **kind**
: What one solve answered, as plain data: its record, its metrics, its tables
by kind and name, and the reason a table is not there (`Answer`,
`_answer/`). A kind is one table family of an answer: `primal`, `dual`,
`expression`, and each output `outputs=` asked for (`ENTRIES`, each output's an
`OutputKind` in `OUTPUT_KINDS`). A `Result`
reads an answer, a sweep keeps one per slice, and an archive's `answer/`
holds one.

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
: Which polars engine materialises a table: reading and attaching the
sources always uses the in-memory engine. Building an entry and evaluating an
expression use it where no table they read or write has more than
`_collect.IN_MEMORY_REACH` rows. Reading an answer and matching a start use it
where the model has no more columns and rows than that. Above the limit, polars
chooses (`_collect.py`). Which library
reads and writes a parquet file: polars, or pyarrow where polars has none, as
in the browser (`_parquet.py`).

### Words the code does not use

Each word on the left is a retired name for a part of the code.
`tests/test_words.py` refuses it as it refuses the words in
[the glossary's table](../reference/glossary.md#words-this-project-does-not-use).

| Not                                                                      | Write                                                                             |
| ------------------------------------------------------------------------ | --------------------------------------------------------------------------------- |
| `wave`                                                                   | batch, for variables built in one collect                                         |
| `null constant`, `null constants`                                        | undefined constant, for a value that is null or not finite                        |
| `positional term`, `positional terms`                                    | a term read by position                                                           |
| `join path`                                                              | read by join                                                                      |
| `parameter column`, `parameter columns`                                  | a parameter read by position                                                      |
| `laid out`, `lays out`                                                   | by coordinate, for a vector's values beside their coordinates                     |
| `constant side`, `constant sides`, `right-hand side`, `right-hand sides` | constant, for what a constraint compares its variables to                         |
| `left-hand side`, `left-hand sides`                                      | the row's terms; activity, for their value at the solution                        |
| `lhs`                                                                    | the row's terms; `lhs` only for a constraint's left side as written               |
| `rhs`                                                                    | constant, for a row's number; `rhs` only for a constraint's right side as written |
| `walk`, `walked`                                                         | join, for reading a table through a dimension table (`table_join`)                |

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
