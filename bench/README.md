# The performance harness

Not shipped in the wheel and not imported by `specsolve`. It exists so that
[docs/about/benchmarks.md](../docs/about/benchmarks.md) has a *provenance* — the last set of
published numbers came from a `scratch/` script that was deleted, and a claim
nobody can re-run is a claim with a shelf life.

**No measurement is taken in CI, but this directory is checked there.**
`pixi run test-bench` runs `test_harness.py` in the default environment on
every PR, and `codspeed.yml` runs `test_ladder.py` under its own instrument.
That gate is new because it was missing: four entry points here were broken by
`src/` refactors inside one week — a renamed parquet column (#1185) took
`bench/floor.py` down, a class that moved (#1245) took both profilers — and
every one of them was already covered by a test that nothing ran.

It is **one pytest suite** (`bench/test_ladder.py`), and every question below is
a selection out of it: `--cases / --sizes / --arms / --sinks`, plus `-k`.

```bash
# every rung docs/about/benchmarks.md publishes, then both writers. The size
# ladder and each sweep go to separate files: a run REPLACES its results file
# rather than adding to it, and the report takes as many files as you give it
pixi run refresh

# or a rung at a time — the same five tasks `refresh` depends on, in order
pixi run ladder        # --sizes 3xs 2xs 2xs5 xs xs5 … m5 l  -> bench/results/latest.json
pixi run density       # --sizes d100 d50 d25 d08  -> bench/results/density.json
pixi run declarations  # --sizes n002 … n128, n008m n128m n008e -> bench/results/declarations.json
pixi run report        # every results file       -> written into the page
pixi run plot          #                           -> the chart page

# anything narrower than the published ladder: send it somewhere else
pixi run -e bench pytest bench --cases dispatch --sizes m l --benchmark-json=/tmp/two.json
pixi run -e bench pytest bench --sinks highs --benchmark-json=/tmp/highs.json
```

The selections behind those five are in `pyproject.toml`, under
`[tool.pixi.feature.bench.tasks]`, and that is the only place they are written
down: a published number that came from a ladder somebody retyped is a number
whose fingerprint no longer describes it.

The committed `results/latest-<sink>-<case>.json` are the provenance of the
tables `docs/about/benchmarks.md` publishes *today*: Published benchmark run
38393347540, on `af1dac7d`. It finished the size ladder of `dispatch`, `nodal`,
`network` and `sector` on both sinks, `3xs` to `l`. The budget stopped pyomo
after `m`, or after `s` on `network`, and linopy and gurobipy-loop after `m` on
`network`. `results.records` still reads the
pre-pytest `.jsonl` shape, though no such file is committed any more.

**The published ladder measures what the page publishes**: `pixi run ladder`
selects `test_emit` and `test_rebuild`. The windows and the read-back are
measured where their history is kept — CodSpeed, below. The sweep and the fresh
process, which CodSpeed does not run, are measured by anyone who runs
`pytest bench` without the `-k`. Spending the box's hours on cells no table
renders would lengthen a run that took 2 h 7 min the last time (37986780225).

**The readers take the directory, not a list of names.** `bench.report` and
`bench.tidy` default to `bench/results` and read every file in it, `.jsonl`
first. They used to name three files, two of which no run had ever written, so
`pixi run report` failed on a clean checkout — and no written-out list can be
right both before a refresh and after one.

A bare `pytest bench` is **not** the committed ladder: `--sizes` defaults to
`xs s m`, so it stops below the rung every interesting claim lives at.
Narrowing the run and then committing the file leaves the published tables with
no provenance, and nothing about the file looks wrong afterwards.

**`bench.plot` writes `docs/about/benchmarks.json`** — one row per
model, sink, ladder, rung and library — and nothing else. The page that draws
them, `docs/about/benchmarks.md`, is a tracked source file: its prose, and the
JSON spec that says which field each chart draws, are reviewed in the diff like
any other code, and so is `docs/javascripts/benchmarks.js`, which draws them.
Only the rows are mechanical.

**A short run pointed at the committed results is refused**, not merely
discouraged — `refuse_to_overwrite_the_provenance` in `conftest.py` compares the
rungs asked for against the ones `pixi run ladder` defines and stops the session
before anything is measured. Narrower sinks or libraries are fine, and the
published run takes one sink at a time; leaving out *rungs* is what makes a run
a smoke test.

Worth knowing while poking at the task: **`pixi run ladder --help` does not
print help.** Pixi forwards unknown arguments to the task, so that starts a
three-hour measurement. `pixi task list -e bench` is the safe way to look.

**Point `--benchmark-json` somewhere else for every run that is not the full
ladder.** Aim it at the committed `results/latest.json` and the run *replaces*
it, so a one-rung smoke test overwrites the provenance of every published table
with four measurements — silently, and in a file whose diff nobody reads
closely. `git checkout` gets it back; noticing is the hard part.

## Taking the published run on a machine of your own

A hosted runner cannot take this ladder. `transport-w100-linopy-highs` peaks at
**14.26 GB** and `ubuntu-24.04` has 16, so the VM is reclaimed part-way and the
job reports `exit 143` with nothing about memory in it (#1399).

**32 GB is not enough either**, and two dead runs paid to find that out. A
measurement holds the model twice — the timed rounds in the pytest process, and
`benchmem(isolate=True)` again in a child, with glibc returning neither to the
OS in between — so that 14.26 GB cell wants about 28 GB of machine on top of
whatever the finished cases are still holding. The published numbers need
**64 GB and a dedicated CPU rather than a burst one**, with nothing else on the
box. `bench/memory-watchdog.sh` is the backstop for a cell that outgrows even
that: it kills the process the cell is in, where the harness' own budget can
only decline the *next* rung and so cannot see the one it is inside. A killed
process writes no file, so `ladder-ci` runs each ladder of a case in a process
and a file of its own (`bench/published.py`): a kill on the width rungs keeps
the case's size rungs.

**A platform change re-baselines the page.** The committed results were taken on
the dedicated Linux `x86_64` box, eight cores of an AMD EPYC, so a run anywhere
else does not continue that series — every absolute wall time and peak moves.
The cross-library *ratios* survive, because they compare arms measured against
each other on one machine, which is the page's actual claim. What it costs is
that the whole ladder has to be re-taken in one run rather than a rung at a
time, or the page mixes two machines.

**One server type is not one machine.** Each run draws a fresh `ccx33`, and two
of them measured the same code with specsolve 1.24x to 1.75x apart while linopy
stayed within 9% (#2168). The other libraries do not stand in for specsolve
here. Every result file records the host, its processor's `/proc/cpuinfo`
fields, its memory and polars' thread count, and the pull request comment warns
when the two runs it compares report a different clock, core layout or
microcode.

The workflow reads the repository variable `BENCH_RUNNER` for its label, so
pointing the run at a box is a settings change rather than a commit. Unset, it
falls back to a hosted runner, which is a fallback and not a place to take
numbers.

**Set the box up once, snapshot it, and let the workflow do the rest.** After
that a run is one dispatch: `provision` creates the server from the snapshot,
`benchmark` lands on the runner that snapshot already carries, and `teardown`
shuts it down and deletes it — `if: always()`, on a hosted runner, because
deleting is the only thing that stops the bill and a teardown running on the
machine it is deleting dies half way. The shutdown comes first because a
runner deleted while running keeps its session on GitHub, and the next box's
runner stops for good after four minutes of "a session for this runner
already exists". `reap-benchmark-box.yml` sweeps daily for a box that outlived
any believable run.

**A pull request labelled `trigger:published-bench` takes the same run** on its
branch, then comments: specsolve's wall time and peak at every rung, committed
against this run, the cells that moved by 5% or more first. The other libraries
do not change with a pull request, so the comment gives them one sentence: how
far their wall times moved between the two runs, which is how far the two
servers differ. A moved cell is a lead to check against that sentence, not a
verdict. `published-benchmark-label.yml` only dispatches
`published-benchmark.yml` with the pull request's number, from a hosted runner,
so the run on the box stays a `workflow_dispatch` that a fork cannot fire, and a
fork's pull request is not dispatched at all. `bench.comment` writes the
comment. It reads whatever the two runs hold, so a new case, other rungs or a
library added or dropped prints `—` where one side has nothing, and the job does
not fail. One comment per pull request, edited by each later run, and the label
comes off when the run ends, so adding it again re-runs. Runs wait for the one box, and GitHub keeps one waiting run:
a third replaces the second.

**A run that finished every case also opens a results pull request** from
`bench-results/pr-<n>` into the pull request's branch: the run's result files
and the two pages `report` and `plot` wrote on the box. Merge it to publish
those numbers with the change, or close it to only look; its docs preview
shows the page. A later run replaces that branch. The branch's code runs only
in `render`, under a read-only token. `post` holds the write token and runs no
code from the branch: it commits the artifact's `bench/results/*.json` and the
two pages, and nothing else. GitHub refuses the pull request until the
repository lets Actions open one (Settings → Actions → General); the comment
is posted either way.

The runner is installed as a *service* so a restored snapshot brings it up at
boot with nothing to log into, and it is not `--ephemeral`, which would
unregister it after its first job.

```bash
# on the box, as a non-root user
mkdir actions-runner && cd actions-runner
curl -o r.tar.gz -L https://github.com/actions/runner/releases/download/v2.330.0/actions-runner-linux-x64-2.330.0.tar.gz
tar xzf r.tar.gz

# TOKEN from Settings -> Actions -> Runners -> New self-hosted runner
./config.sh --url https://github.com/fluxopt/specsolve --token TOKEN \
    --labels bench-box --name bench-box --unattended
sudo ./svc.sh install runner && sudo ./svc.sh start   # comes up with the box
```

**Turn the distribution's housekeeping off before anything else.** A stock
Ubuntu image runs `unattended-upgrades` on timers keyed to boot, and an upgrade
that trips `needrestart` bounces services — the runner among them. A job whose
runner is restarted under it is reported as `The operation was canceled`, with
the log streaming until the moment it stops and the runner healthy again
afterwards, which is indistinguishable from a cancellation somebody made. Two
runs died that way with 29 GB of memory free, 23 and 54 minutes after their box
booted.

```bash
sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer
sudo systemctl mask unattended-upgrades
```

Then warm what a run would otherwise download, power off, snapshot, and delete
the server. What is worth warming is `~/.cache/rattler`, the gigabytes of
packages; the pixi binary must not survive, because `setup-pixi` downloads to
that same path each run and refuses to overwrite it — the workflow deletes it
first, and so does the last line here:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
git clone --depth 1 https://github.com/fluxopt/specsolve.git /tmp/warm
cd /tmp/warm && ~/.pixi/bin/pixi install -e bench && rm -rf /tmp/warm
rm -f ~/.pixi/bin/pixi
sudo shutdown -h now
```

Four settings make the workflow find it, all under Settings -> Secrets and
variables -> Actions:

| | |
|---|---|
| `BENCH_RUNNER` (variable) | the runner label and the server name, e.g. `bench-box` |
| `BENCH_SNAPSHOT` (variable) | the snapshot id, from `hcloud image list --type snapshot` |
| `BENCH_SERVER_TYPE` (variable, optional) | defaults to `ccx33`; not every type is offered in every location |
| `BENCH_LOCATION` (variable, optional) | defaults to `nbg1`; use the one the snapshot was built in |
| `BENCH_SSH_KEY` (variable, optional) | a key name from Hetzner's Security tab; without one the box's root password is set and expired, so logging in to debug is a password change first |
| `HCLOUD_TOKEN` (secret) | a Hetzner API token, Read & Write, scoped to that project |

Unset `BENCH_RUNNER` and the whole thing falls back to a hosted runner and
skips the provisioning, which is what a fork sees.

**Test the plumbing before paying for a ladder.** Dispatch with `mode: smoke`
and the run takes one rung, one sink, two arms — a couple of minutes of
measuring instead of hours — while exercising everything around it: the box
comes up, the runner claims the job, the environment solves, `report` and
`plot` render, the artifact lands and the teardown deletes the server. If the
label in `BENCH_RUNNER` does not match the runner's, this is where you find
out, for the price of a few minutes rather than a full run.

**On the bill.** Hetzner charges for what *exists*, not for what runs — a
powered-off server bills exactly as a running one does, so `teardown` deletes
rather than stops. What should be left between runs is the snapshot and nothing
else: `hcloud server list` and `hcloud primary-ip list` both empty. Do not
enable Backups on the box; it is deleted after every run.

Then set `BENCH_RUNNER` to `bench-box` once, under Settings -> Secrets and
variables -> Actions -> Variables.

**The repository is public, so this is the part to get right.** A self-hosted
runner reachable from a `pull_request` runs a contributor's code on your
machine — GitHub says not to do it, and the published benchmark is
`workflow_dispatch` only so that it cannot happen here.
`test_every_workflow_parses_names_real_files_and_no_fork_reaches_a_runner_we_own`
in `tests/test_repository.py` fails the moment a fork-reachable trigger is added
to a workflow that names an owned runner. On top of that, keep *Fork pull
request workflows* set to require approval for all outside collaborators, and
prefer a throwaway cloud box to a machine that holds anything.

Nothing else should run on it while the ladder does: the harness refuses to
start on a machine already under load, and a shared box makes the numbers
wrong in a way that still looks fine.

## Where a run's numbers come back

Nothing is committed by the run. The box is deleted seconds after it finishes,
so the artifacts are all that survive it — and there is **one per case**, not
one at the end:

```
results-<sink>-<case>-<run id>/     uploaded as each case finishes
  bench/results/…                   every case measured so far
published-benchmark-<run id>/       only if the run reaches the end
  bench/results/…
  docs/about/benchmarks.md           tables already rewritten
  docs/about/benchmarks.json chart rows already rewritten
```

**The per-case artifacts exist because a dying runner skips every step it has
left**, `if: always()` included — so a single upload at the end hands back
nothing at all when the box goes, however many cases were measured first. Each
carries the whole results directory rather than its own case's file, so the
newest one is the complete set and a reader needs only that.

One file per sink, because the job measures each in turn; `bench.report` and
`bench.plot` read the *directory*, so the pair needs no merging.

```bash
gh run download <run id> -R fluxopt/specsolve -D ./bench-out
```

Then commit it as a change somebody reviews. A scheduled job that pushes to a
docs page is a number nobody read.

**The first publish from a runner replaces `results/latest.json`** with the two
per-sink files. The readers do not care, but it is a rename in the diff rather
than an edit, and `test_the_report_renders_from_the_committed_results` renders
whatever is committed — so it is one deliberate PR, not a detail to meet in
review.

**A run on a runner is not a rung-at-a-time top-up.** The platform differs from
the machine the committed tables were taken on, so absolute wall times and peaks
move together; what carries across machines is the ratio between arms measured
against each other. Publish a whole ladder or none of it.

## What it measures

**Peak RSS and wall time**, per phase, for one model into five destinations:

| | `lp` / `mps` | `highs` | `gurobi` | `xpress` |
|---|---|---|---|---|
| `specsolve` | `sps.build(...)` then `model.write(...)` | `sps.build(...)` then `Highs(handoff)` | `sps.build(...)` then `Gurobi(handoff)` | `sps.build(...)` then `Xpress(handoff)` |
| `specsolve-in-memory` | as `specsolve`, inside `pl.Config(engine_affinity='in-memory')` | as `specsolve` | as `specsolve` | as `specsolve` |
| `linopy` | `Model.to_file(...)`, `io_api='lp-polars'` for LP | `Model.to_highspy(set_names=False)` | `Model.to_gurobipy(set_names=False)` | — |
| `pyomo` | `ConcreteModel.write(...)` | appsi `Highs().set_instance(...)` | appsi `Gurobi().set_instance(...)` | — |
| `gurobipy-loop` | — | — | `addVar` per entity, `addConstrs(quicksum(...))`, then `update()` | — |
| `gurobipy-matrix` | — | — | one `loadModel` over the same CSR, as CSC; the arrays are built in `prepare` | — |
| `highspy-matrix` | — | one `passModel` over the same CSR; the arrays are built in `prepare` | — | — |

**The two matrix arms build one matrix, not two.** Each case writes it once in
`bench/models/<case>/matrix.py`, which hands back an `Lp` — bounds, objective,
CSR, a sense and a constant per row — and the arm pushes that into its own
solver's bulk API. A second copy per arm is the copy that drifts, and it would
take a published floor down with it.

**The two matrix arms measure the handoff alone.** Every other arm reads the
parquet inside the clock. A matrix arm builds the finished arrays in `prepare`,
in the pytest process, and writes them beside the parquet as one `.npz` per
arm. Its `load_setup` reads them back in the spawned child, and `test_emit`
times its `load`: a new solver, one bulk call, and the teardown. So the
published floor is what handing a finished model to the solver costs, and
nothing before it. The same holds for its peak. The child never reads the
parquet or runs the formulation, so its peak holds the interpreter, the
arrays and the solver's copy of them, and no garbage from a build. Every array
is read in whole, so all of it is resident, as a caller's arrays would be. `test_fresh` skips both arms, because a
process launched for them has to build the arrays first. Their other verbs,
`build_only`, `objective` and `written`, still read and build inside the call.

`gurobi` is opt-in (`--sinks gurobi`): it needs the `[gurobi]` extra, where the
other two need nothing a contributor does not already have. So are `mps`, the
other file format every arm with a writer reaches, and `xpress`, which only
specsolve reaches — its wheel's Community licence refuses a solve over 5,000 rows
plus columns but not a load, so the handoff measures at every rung. A cell
whose solver package is not installed is skipped with the package's name. It is also the only
sink two of the three arms can reach, and a cell an arm cannot reach is skipped
with the reason rather than left to look like a measurement that failed.

**One framework, two dialects, on purpose.** `gurobipy-loop` and
`gurobipy-matrix` are the same library written the two ways people write it.
Publishing both is the answer to *"you wrote their arm badly"*: the gap between
them is how much of any result is the library and how much is the style, and
that is a question about our arm too — `gurobipy-matrix` reaches the same
`loadModel` handoff our own `Gurobi` constructor does, so what separates it from
`specsolve` is only where the matrix came from.

**`pyomo` is here because leaving it out would look chosen.** Slow is the
expected answer and not the point: it is the baseline most readers already
have, and appsi's `set_instance` reaches the same handoff our sinks do — the
solver's own model, populated, with nothing solved. Nothing of pyomo's is
switched off that pyomo does not switch off itself; `symbolic_solver_labels`
is already false by default, which is the cheap side of the same choice
`set_names=False` makes on the linopy arm.

**The `linopy` arm is hand-written, and its formulations are the gallery's.**
`bench/models/<case>/linopy.py` is `examples/ports/references/linopy/<case>.py`
against the ladder's parquet — scripts #681 reviewed for idiom and the docs
execute, which is what keeps this arm from being a strawman somebody wrote in
an afternoon. The linopy lane in `tests/linopy_lane` is not this arm and is
not measured.

**A hand-written arm is a model somebody typed twice**, and nothing structural
stops it being a *different* model that benchmarks beautifully. The linopy arm
never had that risk — it read the same YAML. So each dialect's `xs` rung is
solved against `specsolve`'s and the objectives compared, in
`test_the_hand_written_arm...` under `bench/test_harness.py`, which CI runs on
every pull request.

**The solver sinks stop at the handoff — `run()` / `optimize()` is never
called.** That is the whole discipline of it. HiGHS's simplex is the same work
whoever filled the model, so including it would swamp the phase this harness
exists to measure and publish a number about HiGHS under our name.

`highs` is the sink most callers actually reach for, and it is **not the lp sink
minus a file** — HiGHS's own dense model is resident in the process and narrows
every ratio drawn against it. Measuring only the LP path reports the wrong
number for the common case, which is why both run by default.

**What an arm's own defaults cost is the next arm's problem, and it is
load-bearing.** The retired linopy arm passed `set_names=False` because linopy
names every variable and constraint while our sinks name nothing, and naming is
**82% of linopy's HiGHS handoff** (0.11s against 0.02s at 200k variables) and
35% of its Gurobi one. Any arm added here answers the same question in its own
docstring: which defaults were switched off, and what each one cost.

Not measured, deliberately: solve time (that is the solver, identical either
way, and it would swamp the build), and anything about expressiveness.

**An arm stops climbing a ladder it cannot afford.** A library that builds per
entity costs about what the rung is wide, and each rung is two to five times
the one below — so one measurement settles the next one. After every cell
the harness projects the rung above it, and if that projection is over
`--budget` (120 s by default) the arm skips the rest of that ladder with a
sentence saying what it measured and what it projected. *That a library is far slower is the finding*; an hour spent
measuring it again to two decimal places is a machine kept busy for nothing.

The projection is never recorded as a measurement — it is arithmetic on one
rung, not a second rung — and a skipped cell leaves no row in the results file,
because a measurement nobody took is an absent row rather than a null. The
reasons print together under `over budget` when the run ends, which is the one
place a skipped cell can still say something. `--budget 0` measures everything,
which is what to pass when the slow number is the point.

**`test_rebuild` has no peak of its own.** It builds in the pytest process,
with no isolated pass, so the memory budget has nothing to project from. It
skips every rung above one where any sink of the same arm ran out of memory.
A rebuild too large for the box would otherwise be killed with the pytest
process, and every cell of its results file with it.

**A number the run cannot stand behind is marked, not dropped.** Every
measurement's distribution — `iqr`, `median`, `rounds` — is carried into the
result file beside the minimum the tables publish, and `bench.report` appends
`~` to any wall cell, and to the ratio beside it, whose IQR exceeds
`SPREAD_BUDGET` of its own median. That is the case `min` cannot survive: not
one wild round, which the minimum ignores by construction, but *every* round
slow, which leaves no clean one to fall back on — #797 is the cell that was
publication-ready at 2.33x wrong. A marked cell is one to re-take on an idle
machine, never one to quote.

**A cell gets nine rounds, or five where a round is slow, and the harness
decides.** `rounds_for` in `conftest.py` reads what the same cell took on the
last rung it measured, scales it by how much wider this rung is, and gives nine
rounds below a second and five above. The slow cells are where the run spends
its hours, and where a median moves least: on
[#2031](https://github.com/fluxopt/specsolve/pull/2031)'s results, the median
of the first five rounds of a cell over a second is within 1.2% of its
nine-round median in nine cells of ten, and 2.4% at worst. Five is the floor,
because with three the whisker's middle half is three quarters of the range.
The first rung of a ladder has nothing to go on and gets nine.
`--benchmark-min-rounds` gives every cell the count it names.

**Every round starts with a full garbage collection.** A round otherwise
inherits the last one's garbage, and on the gurobi sink that is a million
`Var` objects the collector's generation-1 pass walks on every second round —
0.45 s against 0.67 s in one distribution, and nine published comparisons
decided by which one the median fell on (#1288). What a round measures is one
build.

## Reading the published numbers

### Why the median

Every published number is the median of its rounds: nine, or five where a
round takes over a second. The median beats
the fastest round because a cell whose rounds all ran slow has no clean
round to pick. It beats the mean because one slow round moves a mean and
leaves a median where it was. On this run
([#2031](https://github.com/fluxopt/specsolve/pull/2031)) 41 of 218 published
cells have a mean above 1.10x their median, the worst at 13.32x: `dispatch/3xs`
on pyomo, on the `highs` [sink](../docs/reference/glossary.md#how-it-runs). In
25 of them the first round is the slowest of the nine, at 1.7 to 112.2 times the
median of the other eight, so the median does not move. The other 16 are
matrix-floor and gurobipy-loop cells from `2xs` to `m`, and one cell each of
linopy, pyomo and specsolve. In most of them the rounds fall into two groups,
the slow one up to about twice the fast one: `nodal/xs` on gurobipy-loop on
the `gurobi` sink takes either 17.8 to 19.4 ms or 37.1 to 39.3 ms.

The median decides specsolve against another library in four cells on this
run. In each, specsolve's fastest round is the faster one and its median is the
slower. Three are against pyomo: `dispatch/2xs` on the `gurobi` sink, 18.2 ms
against 19.1 ms fastest and 20.9 ms against 19.4 ms median, and `sector/2xs` on
both sinks. The fourth is against gurobipy-loop at `sector/xs` on the `gurobi`
sink: 31.4 ms against 32.9 ms fastest, 34.7 ms against 34.1 ms median.

### Peak memory

**Peak carries an allocator cost that only the polars arms pay.** polars
ships its own jemalloc settings, so a peak measured through it holds pages
freed and not yet returned. An arm on the system allocator never enters
jemalloc. Our peak moves 12–27% with the decay clock on and off, where
linopy's does not move at three digits
([#896](https://github.com/fluxopt/specsolve/issues/896)). It runs against us and
is left in.

**memray never times anything.** Its tracker slows an allocation-heavy
engine several-fold and overcounts reserved arenas. Peak RSS is the metric;
memray is for attribution.

## Why it is built this way

**One process per measurement.** Peak RSS is a property of a process: a second
arm in the same interpreter inherits the first's high-water mark and its warm
allocator. `@pytest.mark.benchmem(isolate=True)` is what gives each pass its own
interpreter, and it is the same declaration that makes whole-process `rss`
available at all.

**`rss`, not the memray peak, for anything published.** pytest-benchmem records
both. `rss` is the whole-process high-water mark — the number `/usr/bin/time -l`
agrees with — and it is the only one honest across two libraries; the memray
peak is deterministic and attributable to a call stack, which is what makes it
right for comparing specsolve to itself. Both are in every result file, and which
one a table reads is a decision, not an accident. The measured reason is below.

**The harness is pytest, and deliberately nothing more.** Selection, the
ragged parametrization, per-pass isolation, the JSON, the repeats and the
minimum are all things pytest and its plugins already do and have tested. What
is left in this directory is what is specific to specsolve: the cases and the
verbs.

**There is no parity gate while there is one arm.** It solved each case's
smallest rung on every arm and compared the objectives to 1e-9 relative — a
check with one counterparty, which with one arm it has none of. It comes back
with the second arm, where it means something again. Until then the same-model
guards are `test_ladder._record`, which checks every measurement's counts
against the rung it claims, and `bench/floor.py --check`, which solves
`transport` two ways and compares.

## Where the clock starts and stops

The easiest way to publish a wrong number is to time something in one arm that
another never does. The boundaries are therefore explicit, and a new arm is
written against this table:

| | specsolve |
|---|---|
| **before the clock** | `prepare` — splitting parquet paths into parameters vs dimensions (harness bookkeeping: it re-parses the YAML only because the *runner* decides which file is which) |
| `import` | `import specsolve` |
| `build` | `sps.build(...)` — the engine scans the parquet itself |
| `emit` | `model.write(path)` / `Highs(_tables(model))` |
| `teardown` | `model.close()` — releases the built model |
| **after the clock** | row, column and nonzero counts off the built frames |

Two of those are deliberate calls rather than defaults:

- **Import is excluded from `wall_seconds`**, and `test_fresh` measures it
  apart. It is fixed, paid once per process, and a modelling library's import
  can exceed specsolve's entire build at the `xs` rung — including it would make
  the small end meaningless.
- **Teardown is included, and it is now near-free.** It was there to charge the
  arm holding a scratch database for releasing it. There is no scratch database
  any more — `close()` drops frames this process owns — so the phase is kept as
  a tripwire rather than a cost: if it ever stops reading ~0, something
  acquired a lifetime again.
Every arm starts from the same parquet files and stops at the same handoff, so
each pays for its own data ingestion. That is the honest unit. The *phases* are
not comparable one-for-one across arms — a library that defers coefficient
materialisation to its writer spends nothing in `build` that another spends
there. Compare totals, and read the phases as attribution within an arm.

**Peak RSS is the whole cost, because nothing spills to disk.** An engine that
traded RAM for a workdir could show a peak-RSS win while holding a
multi-gigabyte temp file, and the harness once recorded `workdir_bytes` to stop
that. Nothing writes anything but the LP file now, so that field is gone rather
than left reading zero — a column that is always 0 reads as "measured and
fine", which is the same failure in the other direction. Restore it in
`bench/arms/` if a sink ever spills again.

**Failures are results.** A run that dies is written to the JSONL with the
exception line that killed it, and the report renders it as a cell. An OOM is
the single most informative thing this harness can find — and this is where a
cost claim is settled, because cost is not one of the architecture's rules.

**Repeats collapse by minimum.** Noise only ever adds.

**Comparing two versions of the same arm? Alternate them.** Repeats inside one
invocation collapse noise *within* a few seconds; they do nothing about drift
across a session, and this machine has drifted 2x on wall time between the
start of a session and the end of one. Check out A, measure, check out B,
measure, and go back — not A once and B once an hour later. A second arm used
to be the tell — if it moved too, the machine moved, because nothing in
the engine can reach it — and `bench/floor.py` is that tell now. Peak RSS is far steadier than
wall time and is usually the honest half of a before/after claim.

## The cases

Chosen so each stresses a *different* SQL shape (docs/development/architecture.md, "read the
verdict off the SQL"), not to cover the language:

| case | shape | why |
|---|---|---|
| `dispatch` | pointwise bounds + one `sum` per row | raw throughput, and the case a dense eager broadcast is best at — so our worst ratio |
| `nodal` | `(snapshot, node, tech)`, `where: installed > 0` | sparsity as it actually occurs — see below |
| `transport` | three `sum(by=)` joins per row | the mapping-table path, where the linopy lane must materialise a bus x generator product |
| `sector` | dense snapshots x dense carriers x sparse portfolio | mixed density in one model — the shape a sector-coupled model actually has, and where the sparsity claim is visible |
| `storage` | a cyclic `shift` recurrence | the self-join, and the only locality class with no linopy cost analogue: xarray shifts an array, we join a term stream against itself on `snapshot.ord - 1` |
| `commitment` | dispatch gated by a binary `u`, `p <= p_max * u` | the MILP of the comparison, so integrality reaches every sink at scale |
| `curves` | dispatch with each unit's cost bounded below by its own convex piecewise curve, five breakpoints, `method: lp` | a `shift` along `bp` in every segment row, and the curve's assumptions: PyPSA's spec declares 27 curves. specsolve builds the expansion of `piecewise.yaml`, linopy `add_piecewise_formulation(method='lp')`. The two agree on counts and objective, not row by row: linopy divides each segment row by its step in `p`, the expansion multiplies by it |
| `milp` | the A/B grid's `milp` shape over `(snapshot, node, tech)`: a binary `u` that switches dispatch `p` (`p <= ub * u`), a row mask on a mapping's label, a `sum(by=)` into regions | the constructs in one model, as specsolve alone: no other arm has a formulation, so CodSpeed keeps its history and the comparison tables have no row for it |

**`nodal` is the case worth explaining.** It is dispatch over nodes and
technologies, and a technology only generates at a node where it is installed:
no offshore wind inland, no hydro without a river. PyPSA spells that by
attaching generators to buses, Calliope by declaring techs at nodes; in YAML it
is a `where` over the capacity table. 50 nodes x 12 technologies is 600
coordinates per snapshot, of which 3 per node — a quarter — exist. That gap is
the comparison: relationally an absent pair is an absent row, eagerly it is a
NaN that still costs eight bytes and a broadcast.

The sparsity is *structural and time-invariant*, which is not incidental —
`installed` carries node and tech but not snapshot. A random Bernoulli mask
would sweep the same densities while misrepresenting the shape, and the shape is
what an engine can exploit.

**Measured, this sweep alone does not show it** — at a 1.2M coordinate product
a dense array over it is ~10 MB and the fixed cost of the process dominates.
`sector` runs the same quarter portfolio against five carriers, so its
`sum(p * produces, over=tech)` spans a coordinate product five times
`nodal`'s. The page publishes `nodal`'s size ladder at a quarter. No published
run has taken either sweep yet
([not measured yet](../docs/about/benchmarks.md#not-measured-yet)).

`Shape.density` (technologies per node: 12 / 6 / 3 / 1) is swept at one model
size, because sweeping size and density together leaves no way to tell one
effect from the other. Run the full ladder with `--sizes all`.

**The declaration count is the third swept axis.** Every size rung grows
`snapshot` and holds its case's declaration count fixed, so a cost paid *per
declaration* — an indexed frame each, a stack at the end — is sampled at
whatever counts the cases happen to have. The `declarations` case splits a
fixed pool of 512 units per snapshot into 2 / 8 / 32 / 128 variable
declarations (rungs `n002`…`n128`), each with its own capacity constraint and
objective term and one balance over all of them, at one model size for the
density sweep's reason. The balance and the objective bracket their terms in
halves rather than writing a flat chain, because a chain of N terms parses to a
tree N deep and the language admits 100 levels; bracketing makes it log2(N) and
leaves the terms and the rows they cover alone. Its model YAML varies per rung,
so it is generated — `_declarations_spec` in `bench/cases.py` — and cached
beside the rung's data.

**Two of its rungs are paired rather than swept.** `n008m` and `n128m` are
`n008` and `n128` with a `where:` on every declaration, and nothing else
changed: same units, same snapshots, same parquet, one keyword apart. They are
there because *how many declarations carry a mask* is an axis of its own — the
engine builds the query for a predicate and decides a semi-join per masked
declaration, before it pays anything per row — and no other case reaches past
two. The mask is `dispatch`'s vacuous one (`p_max > 0`, drawn strictly
positive), so the pair builds the identical model and the difference is the
price of the `where:` alone, with no row-count change mixed into it. The density
sweep answers the other half of the question, how much a mask *keeps*, and
cannot answer this one: the mask that isolates the per-declaration cost is the
one that keeps everything.

**A third pairing prices declarations that hold no row.** `n008e` is `n008`
plus 60 declarations of each kind that holds no row in PyPSA's spec: a variable
and its constraint over `store`, a dimension without a label; a variable and
its constraint whose `where:` admits nothing (`p_max > 1000`, drawn below 150);
and an assumption that counts along `store`. PyPSA's spec declares every
component and a network has rows for few of them, so most of its declarations
are of these kinds. None of the 300 reaches the matrix, and the rung draws its
twin's numbers, so the pair writes one LP file and the difference is what the
empty declarations cost, with nothing else mixed in. No other case has a
declaration that holds no row.

**The report measures what survived rather than trusting the declaration.**
`dispatch` declares `where: p_max > 0` against a p_max that is always positive,
so its mask removes nothing and the engine pays for it anyway; the `live` column
says `100%` and makes that visible instead of leaving it as a trap. Keeping that
vacuous mask is itself a measurement, which is why `nodal` is a separate case
rather than a fix to `dispatch`'s data.

Data is generated deterministically (a blake2b digest of the shape seeds the
RNG — `hash()` is salted per process and would give the two arms different
numbers), cached under `bench/.cache/`, and feasible by construction.

**`commitment` is a MILP, and the gate still costs one cheap solve.** The gate
solves only the `xs` rung of a case, once per arm, and the measured pass
never solves at all — so the `l`/`xl` rungs of a MILP ladder cost the gate
nothing. What the case has to guarantee is that its `xs` rung solves to
proven optimality: `GATE_RTOL` is 1e-9 and HiGHS's default `mip_rel_gap` is
1e-4, so a rung where branch and bound stops at a gap could hand the two arms
different incumbents. The `xs` rung is therefore deliberately tiny, with
every cost a distinct float — there is no MIP-aware tolerance, and that is a
decision rather than an omission.

## The speed-of-light floor

**This is the ladder's only denominator now.** A wall time on its own says
nothing about how much headroom is left in it. `bench/floor.py` is what a
number is read against: it hand-writes **one** model — `transport` — from the
case's cached parquet straight into numpy arrays and a CSR matrix, no specsolve
and no expression engine anywhere in the path, and ends at the same handoff as
the `highs` sink: a populated `highspy.Highs` with `run()` never called. What
it costs is the irreducible price of emitting the coefficients, and with it
the sentence becomes *"we are at Nx the floor"* — a claim about engineering
rather than a ranking.

```bash
pixi run -e bench python -m bench.floor l            # phase minima + peak RSS
pixi run -e bench python -m bench.floor xs --check   # one solve each way, objectives compared
```

It is **not a fourth arm**: it hardcodes one model, so it has no place in the
`case x size x sink x arm` product, and its numbers are quoted beside the
ladder's rather than inside it. `--check` solves the `xs` rung through the
floor and through specsolve and compares objectives at the gate's tolerance;
`bench/test_harness.py` pins the cheaper fingerprint — the floor's column, row
and nonzero counts against specsolve's — on every bare `pytest bench`.

## The second window

`test_window` prices what `model.update(x).solve()` costs before the solver
runs — the rebuild, the digest a loaded solver is checked against, and then
either a push of bounds, costs and constants or a load from scratch.
Which of those two an update takes is decided by the data, so the test is
parametrized by what the window moves:

| change | the window | path |
|---|---|---|
| `values` | re-attaches the same sources | push |
| `shape` | attaches the rung one snapshot shorter (`cases.shortened`) | load |
| `one` | updates the first declared parameter alone, as `update` is usually called | push |
| `coefficient` | updates the case's `coefficient`, a parameter inside the matrix, one percent up (`cases.rescaled`) | push |
| `cold` | re-attaches the same sources after dropping the loaded solver | load |

Values are not varied, because a push sends whole vectors whatever they hold.
`one` reads that parameter again and, where it changes only numbers at the
coordinates it had, rebuilds only the entries it feeds; anything else
builds in full. `coefficient` is
the case a model predictive controller meets when an efficiency or a COP
multiplies a variable: the matrix's coefficients change, and the loaded solver
takes them in place. Only `commitment` (`p_max`), `sector` (`produces`) and `storage` (`eta`)
name one; the other cases skip it. A `start=` changes only what the solver
begins from, which moves the solve and not anything timed here.

The clock stops at `Model._handoff`, the half of `Model.solve` before the run, so
nothing about the solver's own work lands in the wall time or the peak. The
arm reports whether its window reloaded and the test holds that to the change,
so a rung cannot quietly measure the other path; `test_harness.py` checks the
same on every case's `2xs` and `xs` rungs on every pull request. The phases are
`window`, `window-reshaped`, `window-one`, `window-coefficient` and
`window-cold`, and only `bench.tidy` renders them.

`test_sweep` is `solve_over` across four scenarios of one rung, each with the
same values, folded in order on one model: the first slice loads and the rest
push, which the test asserts. A sweep cannot be timed short of its solves, so
the solver runs on every slice, and the sweep's own per-slice clocks are summed
into the result's
phases — `solve_seconds` is what the wall time owes the solver, and the rest is
the sweep's. Its phase is `sweep`. It is taken at `2xs`, `xs` and `s` only
(`SWEPT_SIZES`), where the solver is not yet the whole cost. It never runs under
CodSpeed (`NOT_UNDER_CODSPEED` in `conftest.py`): its memory instrument tracks
the solver's own allocations, and `commitment` swept at `s` ran that job's 20
minutes out on its own. So a sweep keeps no history: it is measured where someone
runs `pytest bench -k test_sweep`.

## Reading an answer back

`test_read` prices what a solve costs after the solver returns: the answer by
coordinate of the build, as a `Result`, with what `solve` attaches to it
(`Model._with_record_fields`), then every value read back — `frames`
collects each variable's primal and each constraint's dual and activity,
`parquet` writes the answer as an archive holds it. The answer is built before the clock rather than
solved for (`read_setup`): every column and row zero, reported optimal, and no
duals for a model with an integer variable, which is what a real solve leaves.
The cost is set by how many values are set by coordinate, not what they are, so no
solver runs and every rung is affordable. It is sink-free and specsolve-only —
the other libraries read their answer back inside their solve — and its phases
are `read-frames` and `read-parquet`, rendered by `bench.tidy` alone.

## A fresh process

`test_fresh` prices the first window of a process started for one solve, from
launch to exit: the interpreter, the library's import, the build and the
handoff. Every other test runs in a process that has imported its library
already. The test pickles what `prepare` returns and runs `python -m
bench.fresh` on it; the child times the arm's own `build_and_emit` as the phase
`first_window`, so `wall_seconds` less `first_window` is the interpreter and the
harness, and `first_window` less `test_emit`'s wall time is the import. Nothing
the child loads before its clock imports a modelling library, which
`test_harness.py` checks for every arm. The peak is the child's own high-water
mark, `peak_rss_bytes`: `benchmem` would measure the parent. It is taken at
`2xs` and `xs` only (`FRESH_SIZES`), where starting is a share of the cost
worth knowing, and never under CodSpeed, whose instruments do not follow a
child process. Its phase is `fresh`. `bench.report` prints it as the `fresh`
table, and the page carries no fence for it, so the page publishes only the
warm charts.

## The other question: regressions

*Did this change make it worse?* is answered by the same A/B that proves a
speed-up ([`ab/`](#proving-a-speed-up-ab)): it exits 1 on any cell that is
slower or builds another model, and `--memory` asks the same of peak memory.
Run it at the sizes the change reaches. No pull request runs it in CI, because
a shared runner's clock is noise.

To chase a memory regression to a call stack, the memray peak is the
instrument. It is the same suite, run twice:

```bash
pixi run -e bench pytest bench/test_ladder.py --sizes s m -k "not test_sweep and not test_fresh" --benchmark-memory --benchmark-autosave   # base
pixi run -e bench pytest bench/test_ladder.py --sizes s m -k "not test_sweep and not test_fresh" --benchmark-memory --benchmark-autosave   # head
pixi run -e bench benchmem compare .benchmarks/*/0001_*.json .benchmarks/*/0002_*.json --columns peak
```

The sweep is left out because it solves, and `test_fresh` because its work is
in a child process that memray does not follow.

**Why the metric changes with the question.** Measured on `dispatch/m`:

| arm | `ru_maxrss` | memray peak |
|---|---|---|
| specsolve | 309 MB | 211 MB |
| the retired linopy arm | 604 MB | **2967 MB** |

memray counts polars' reserved arenas as allocated and does not count the
interpreter or mapped libraries at all, so the bias points in *opposite*
directions in the two lanes: the peak ratio is 0.51x by RSS and 0.07x by memray.
A published cross-library claim built on that would be false the moment a reader
ran `/usr/bin/time`. Within one lane the same bias sits on both sides of a diff
and cancels, leaving a metric that is deterministic and attributable to a call
stack — which RSS, sensitive to machine load, is not.

So: `rss` for the comparison we publish, the memray peak for the regressions we
chase. Both come out of the same run — the choice is which column a table reads.

## Proving a speed-up: `ab/`

*Is this change faster, and is it faster everywhere?* A perf PR answers with an
A/B of its base and its head over one grid of models:

```bash
pixi run -e bench ab perf/placement perf/ordering            # the build, every cell
pixi run -e bench ab perf/ordering perf/bounds \
    --focus specsolve._attached:AttachedSources.dense_values      # one function
pixi run -e bench ab origin/main perf/stream-build --op solve   # the solve, where HiGHS can
pixi run -e bench ab HEAD HEAD -k tiny                         # an A/A, to see the noise
pixi run -e bench ab origin/main perf/append-rows --op update  # the updates a loop makes, alone
pixi run -e bench ab HEAD HEAD --op update -k add-row          # one kind of update, as plain numbers
```

Each ref is checked out as a detached worktree. Each round starts one worker
process per side, with that checkout's `src/` first on `PYTHONPATH`, and
measures every cell in it, so a round's two processes fall in that round only
and the rounds stay independent, as the t-test needs. Nothing is
installed, and the worker refuses to run if it imported `specsolve` from
anywhere else. The base is the PR's own base branch, so a stacked PR proves its
own change. A claim about memory takes `--memory`: the verdict is on the
peak resident memory of a fresh process per measurement, at the cost of a second
of imports each time. That process runs the cell once: its peak is the highest
it ever stood, so a warm run would be counted in it.

**The grid** (`ab/grid.py`) is one model with an axis for each thing a change
may assume: the dimension count, terms per row, a term over fewer dimensions,
parameter rows sorted, shuffled or reversed, a dimension's own labels shuffled,
`int` or `str` labels, four kinds of upper bound, a wrapped `shift`, a
quadratic row, a binary or integer variable, a binary that switches a variable
on and off (`p <= ub * u`), a sum through a mapping into a coarser dimension, a row that sums one dimension away, and seven masks: on the
row (one that keeps every row, half, 1%, or a mapping's label), on a variable
(half, or where a sparse parameter has a row), and on both. `milp` combines a
binary that switches `p`, a mapping's mask and a grouped sum. The names follow
the ladder's: dimensions `snapshot`, `node` and `tech`, dispatch `p`, status `u`. Each cell moves one axis
from the baseline, and `worst` moves all of them. The sizes `below` and `above`
put the model either side of 250,000 columns. The ladder's own cases come after
the grid, at each size of the run that is also one of their rungs: `s` or `l`. Last come the 43 referenced
models of `examples/ports` as `port-<name>`, at their published size: real
formulations, as a check on a grid this harness chose.

**`--op update` times what a loop pays between two solves**, and nothing
else: it runs the update cells of `ab/updates.py` instead of the grid. A cell
is one change to one model at one size. Its model is built and solved once per
worker, then each measurement takes a few steps of the change: `update`,
`solve` on one thread, and a read of the objective and one variable. Its
milliseconds are per step. The eight changes are the kinds a user makes to a
model between solves: a row's constant (`rhs`), the objective's coefficients
(`cost`), a column's bound (`bound`), a coefficient inside the matrix
(`coefficient`), a row added (`add-row`) or removed (`drop-row`), a column
added (`add-column`), and a coordinate a `where` drops (`presence`). Two models
take all eight, at `tiny` and `s` unless `--sizes` names others: `plain`, whose
sums are plain ones, and `linked`, whose cut is labelled by its future and its
step and reads its variable through `at`, whose column enters a sum grouped
through a mapping, and whose `where` compares a mapping's label. A new cut's
row lands before `within`'s in `plain` and after every other row in `linked`,
since rows come in the order of their constraints' names, so `add-row` times
both places a loop adds a row. Every grid model HiGHS solves takes
`rhs`, `cost` and `bound` at `tiny` too, so a change that slows an update down
under one construct shows in that construct's cell. At `below`, a step that
loads a new solver solves from cold and takes seconds, so the solver is that
cell's cost. The table's last column is the share of steps that loaded a new
solver rather than pushing onto the loaded one, on each side, so a change that
moves an update from one path to the other shows there. Its phase table splits
a step into the tidy, the attach, the build, the handoff, the solve and the
readback, so what specsolve costs a step is the total less the solve.

**`ab/bare.py` times the same steps against a script that skips specsolve**,
and answers how much slower an update through specsolve is than one made
straight through the solver:

```bash
pixi run -e bench python -m bench.ab.bare claude/solver-keeps-shape --rounds 6 --out bare.md
```

It takes one ref, and runs the update cells of `plain` and `linked` two ways in
two workers a round: through specsolve at the ref, as `--op update` does, and by a
script that holds the solver and changes it in place. The script plans with the
specsolve of this checkout, so every ref is priced against the same script. On HiGHS the script calls
`deleteRows`, `deleteCols`, `addCols`, `addRows`, `changeCoeff` per
coefficient, and `changeColsCost`, `changeColsBounds` and `changeRowsBounds`
for the ones that moved. On Gurobi it calls `remove`, `addMVar`, `addMConstr`,
`chgCoeff`, `setAttr` on the variables and constraints it changes, and one
`update`. Both then solve and read the primal and the duals. **The script is
given its numbers**: each step's arrays are computed off the clock from the two
builds specsolve makes of the step's data, before and after. So it knows which
rows and columns come and go and every new number before its step starts,
which a real script has to work out itself. A cell is `<update cell>:<solver>`:
HiGHS at `tiny` and `s`, and at `below` and `l` where `--sizes` names them, and
Gurobi at `tiny`, since its restricted licence
stops at 2000 rows and columns. The verdict is on the time outside the solve:
specsolve's laps without its `solve` phase, and the script's calls before
`run` or `optimize`. The rounds, their order and the verdicts are `compare`'s,
with the script as base and specsolve as head. The first round checks both
reached the same objective, to `SAME_OBJECTIVE`. The table gives each side's
milliseconds, their difference and ratio, each side's simplex iterations per
step, so a cell where specsolve's solver starts colder shows, and how much of
specsolve's `solve` phase is not the library's.

**`--sizes pypsa` adds PyPSA's own `carbon_management`** as
`pypsa-carbon_management`: 2,131,927 columns, 4,418,981 rows and 9,787,131
nonzeros, #2130's count. It is the spec and data PyPSA hands specsolve,
captured once into `ab/carbon_management/`, whose `README.md` names the source,
its CC-BY-4.0 license and what is changed; `capture.py` there writes them again.
`pypsa-carbon_management_unified` builds the same LP from a spec written by
hand, in `ab/carbon_management_unified/`: every component under one dimension,
`name`, and only what that network builds. It shows what the same model costs
in another shape; `derive.py` there writes its tables from the capture.

**A cell's verdict** is a two-sided t-test on the logs of its paired ratios,
and Benjamini and Hochberg's step-up over every cell of the run decides which
p-values pass. That holds the false discovery rate at 5%: of the cells a run
calls *faster* or *slower*, about one in twenty may be chance, however many
cells it has. A t-test needs three rounds to estimate their spread, and
`compare` refuses fewer. Every timed build is warm and starts after a full
garbage collection, so a pass over earlier cells' garbage is billed to neither
side. The sides alternate ABBA.
The first round also saves each side's built model, or a solve's objective. A
difference beyond the last bits fails the cell as *differs*, so a speed-up that
changes the model is caught. Floats that differ only within `LAST_BITS` of
themselves, or of the largest number of their array, are one number summed in
another order: the cell keeps its verdict, marked *last bits*. The second bound
holds a sum that cancels to near zero, which carries the last bits of its terms. With `--focus`, the clock counts only the time inside that function,
and a cell that never calls it reads *not reached*. The run exits 1 on any
cell that is *slower*, *differs* or fails.

The report counts the verdicts and how many of those that moved chance may
have made. A cell left at *no change* may still have moved by less than its
rounds can tell: re-run it with `-k` and more `--rounds`. The run takes the machine lock
that `pytest bench` takes, and refuses a busy machine.

Paste the table into the PR's `<details>` with its header: the header names
both commits, what the clock counts, and the machine. `--raw ab.parquet` keeps
every round's numbers as one long table, one row per number, which the medians
are taken from:

```python
pl.read_parquet('ab.parquet').filter(phase='build', metric='seconds')  # each round's build, both sides
pl.concat([pl.read_parquet(p) for p in ('ab.parquet', 'more.parquet')])  # a re-run pooled with the first
```

## The same suite, a third instrument: CodSpeed

`bench/` is a plain `pytest-benchmark` suite, so the fixture its tests ask for
is whichever plugin is loaded. That is not a detail — it is why there is no
second set of benchmarks in this repository:

```bash
pixi run -e bench pytest bench --benchmark-memory   # memray peak + rss + timing
pixi run -e codspeed pytest bench --codspeed           # what CI measures
```

`--benchmark-memory` patches the stock fixture and reads the `benchmem` marker;
`--codspeed` replaces the fixture outright and the marker goes inert. Same
tests, same workloads, same rungs — a different instrument. The workloads
cannot drift between them, because there is one of them.

[CodSpeed](https://codspeed.io) (`.github/workflows/codspeed.yml`) is where
the history is kept: it stores a number per benchmark for every commit on
`main`, which is what a regression found months later is bisected against.
What it adds over an A/B is not the metric but **the baseline**: an A/B
measures a base it checks out itself, while CodSpeed holds a number for every
commit. It runs on `main` only. Two jobs:

| job | instrument | runner | rungs | runs on |
|---|---|---|---|---|
| Memory (heap) | `memory` | free, one polars thread | `s` | every push to `main` |
| Wall time | `walltime` | CodSpeed's metered bare metal (`codspeed-macro`) | `2xs` `m` `l` | every push to `main` |

`walltime` runs only on the metered runner because a shared runner's clock says
nothing, and `simulation` — CodSpeed's default — runs the workload under an
emulator, which suits neither multi-threaded native code nor these rungs. The
`l` rung is there because #520 measured the instrument's overhead at -5..-10%
at `m` and ±4% at `l`. The `2xs` rung is there for the opposite end: a build of
a thousand variables, where the fixed cost of each query is most of the wall
time and a regression in it shows first. Every benchmark in `test_ladder.py`
runs under both jobs except the three `NOT_UNDER_CODSPEED` in `conftest.py`
names: `test_rebuild`, which pedantic rounds make meaningless there,
`test_sweep`, which solves, and `test_fresh`, whose work is in a child process.

**It gates nothing.** Both jobs are `continue-on-error` and no ruleset names
them.

## Two ladders

Every case grows `snapshot` and holds its entity counts fixed. `transport` and
`storage` also carry a **width ladder** — entity counts x N with the snapshots
frozen — because one axis is not scaling and the omission was not neutral:
`transport`'s bus x generator incidence is 20 x 100 at *every* rung of its size
ladder, so the join the case exists to expose never grew.

The multipliers are chosen so each width rung matches a size rung variable for
variable: `w1` is `xs`, `w10` is `s`, `w100` is `m`, `w1000` is `l`. Same
model, same size, different shape — which is what makes the two tables readable
against each other, and what `test_a_width_rung_matches_its_size_twin...` holds
them to. They render as their own table: sorting `w10` and `s` into one column
would read as a single curve that is really two shapes.

No published case carries a width ladder: the page publishes `dispatch`,
`nodal`, `network` and `sector`, and `pixi run ladder` takes no width rung. Ask for one
with `--sizes w1 w10 …` and a results file of your own.

## Adding a case

Add `bench/models/<case>/spec.yaml`, and a data generator and a ladder to
`CASES` in `bench/cases.py`. Nothing else: the parametrization reads `CASES`,
and the report is case-agnostic.

## Reproducing a published number

`bench/reproduce.py` is a PEP 723 script and `bench/reproduce.py.lock` beside it
freezes every version it runs on, git commits included:

```bash
uv run --locked bench/reproduce.py
```

**Why it exists.** `pixi.lock` pins the versions of the tree it is committed
in, and the tree moves on after a run is published. This lock pins the run's
own versions, specsolve's commit among them, so a later checkout can install
them again. The models, rungs and ladder selection still come from that
checkout. Without it, "the versions that produced
this number" existed only inside a results file, in a form nobody could
install. `--locked` refuses
to run if the resolution has drifted, `test_the_lock_pins_every_library...`
refuses a merge where an arm was added and the lock forgot it, and
`test_the_lock_installs_what_the_published_numbers_were_taken_on` refuses one
that installs a version no published file was measured on.

It **drives** the harness rather than repeating it: the models and rungs live
here, and a standalone script that rebuilt them would be a second definition of
every model, free to disagree with the one being measured. Re-lock with
`uv lock --script bench/reproduce.py` whenever an arm or a pin changes, and
whenever a run is published: what it pins is the commit that produced the
numbers, which is not in general the release nearest to it.

## Adding an arm

Two files, because an arm is two different kinds of knowledge:

- **`bench/arms/<arm>.py`** — everything true of the library whatever the model
  is: what its `prepare` needs before the clock, how it builds and emits, which
  `SINKS` it can reach, how a solution comes back, and which of its defaults are
  switched off with what each one costs. Register it in `ARMS`.
- **`bench/models/<case>/<arm>.py`** — the model itself, one per case, listed in
  that case's `FORMULATIONS`. Modelling only: no timing, no sink, no counts, no
  specsolve import. That is what lets the dialects of one case be read side by
  side, which is how a reader judges whether the comparison is fair.

A case an arm cannot express ships no module and prints its reason. Write the
model the way that library's own community writes it, and expect the objective
check above to be the first thing that fails.

A case whose YAML has to vary per rung sets `generate_spec` instead of
`spec` — `declarations` is the template — and `Case.spec_path(shape)` hands
every consumer whichever of the two the case has.

## The map

| file | |
|---|---|
| `cases.py` | the models, the data generators, the ladders |
| `models/<case>/` | one directory per case: `spec.yaml`, and the same model in each hand-written dialect |
| `arms/` | one module per arm — `prepare` before the clock, then build-and-emit, build-only, objective. Picklable, and the library imported inside the verb |
| `conftest.py` | selection flags, the ragged parametrization, the data fixture, the machine interlock |
| `test_ladder.py` | the benchmarks: build-and-emit, the second window up to its solve, reading an answer back, and rebuild-in-one-process |
| `results.py` | pytest-benchmark JSON -> the flat records the report and the plot read |
| `tidy.py` | the same records as one long CSV — a row per number, dims in columns, no nulls. What a plot nobody planned for is built from |
| `floor.py` | the speed-of-light floor — `transport` hand-written into a populated `Highs`, no engine involved |
| `report.py` / `plot.py` | the published tables, and the chart page's data literal |
| `ab/` | the A/B of two refs over a grid of models: does this change make the code faster, and does it build the same model |
| `profile_build.py` | which *query* inside one build spends the time — a profiler, not a benchmark. Wraps every collect, so read its shares and not its seconds |
