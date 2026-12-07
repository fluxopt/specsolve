# Benchmarks

Time and memory to build each model and hand it to the solver, in specsolve and
four other libraries. Nothing is solved, and CI checks that every library builds
the same model
([`bench/models/`](https://github.com/fluxopt/specsolve/blob/main/bench/models)).

<div id="benchmark-charts" class="bench">
<div class="bench-controls" role="group" aria-label="Controls for the charts and the table">
<div class="bench-row">
<span class="bench-label">Solver</span>
<span class="bench-seg" data-key="sink"><button data-value="highs" aria-pressed="true">HiGHS</button><button data-value="gurobi" aria-pressed="false">Gurobi</button></span>
<span class="bench-label">Show</span>
<span class="bench-seg" data-key="metric"><button data-value="wall" aria-pressed="true">wall time</button><button data-value="peak" aria-pressed="false">peak RSS</button></span>
<span class="bench-label">As</span>
<span class="bench-seg" data-key="view"><button data-value="absolute" aria-pressed="true">measured</button><button data-value="relative" aria-pressed="false">÷ specsolve</button></span>
<span class="bench-label">Axes</span>
<span class="bench-seg" data-key="scale"><button data-value="log" aria-pressed="true">log–log</button><button data-value="linear" aria-pressed="false">linear–linear</button></span>
</div>
<div class="bench-row">
<span class="bench-label">Libraries</span>
<div id="bench-legend"></div>
<span class="bench-hint">click to hide</span>
</div>
</div>
<div class="bench-zoombar"><span class="bench-hint">drag on a chart to zoom every chart</span><button data-zoom-reset disabled>Reset zoom</button></div>
<div id="bench-facets"></div>
<div id="bench-scale" class="bench-scale"></div>
<div class="bench-table"><table id="bench-heat" class="bench-heat"></table></div>
<script type="application/json" id="bench-spec">
{
  "data": "../benchmarks.json",
  "facet": ["model"],
  "filter": { "ladder": "length", "sink": "highs" },
  "x": { "field": "variables", "label": "columns", "format": "count" },
  "metrics": {
    "wall": { "label": "wall time", "y": "wall_s", "band": ["wall_q1_s", "wall_q3_s"], "format": "seconds" },
    "peak": { "label": "peak RSS", "y": "peak_gb", "format": "gigabytes" }
  },
  "series": {
    "field": "library",
    "refused": "refused",
    "highlight": "specsolve",
    "floor": { "label": "matrix floor", "members": ["gurobipy-matrix", "highspy-matrix"] },
    "internal": ["specsolve-in-memory"],
    "domain": ["specsolve", "linopy", "pyomo", "gurobipy-loop", "specsolve-in-memory", "gurobipy-matrix", "highspy-matrix"],
    "ink": ["var(--s1)", "var(--s3)", "var(--s2)", "var(--s4)", "var(--s1)", "var(--floor)", "var(--floor)"],
    "paint": ["var(--s1)", "var(--p3)", "var(--p2)", "var(--p4)", "var(--p1)", "var(--floor)", "var(--floor)"]
  }
}
</script>
</div>

## Reading the charts

One panel per model, one line per library. The x axis counts columns: the
variables that reach the solver. **Solver** picks the solver for every panel
and the table.

- **specsolve is the thick violet line.**
- **The grey line is the matrix floor**: a finished matrix handed to the solver
  in one call, `passModel` for HiGHS and `loadModel` for Gurobi. Its gap to
  specsolve is everything specsolve does before the solver holds the model.
  Its memory includes its own copy of the arrays.
- **A point is a median, and its whisker is the middle half of the rounds.**
  Overlapping whiskers are a tie
  ([why the median](https://github.com/fluxopt/specsolve/blob/main/bench/README.md#why-the-median)).
- **A shaded funnel is a projection** past the 30 s or 16 GB budget. A wide
  funnel is a guess.
- **÷ specsolve puts specsolve at 1×**, so a line at 3× is three times slower
  or larger. A point outside the window is named at the edge it crosses.
- **Drag a box on any chart to zoom them all**, and the table with them. A drag
  along one side zooms one axis. Double-click or **Reset zoom** to see
  everything.
- **The table divides by specsolve.** Purple is where specsolve is faster,
  orange where the other library is, and grey within 10%. `>30 s` and `>16 GB`
  are sizes the budget refused.

## The models

Columns and rows count the variables and the constraints that reach the solver,
one per value that exists. Every variable and constraint also runs over
`snapshot`, and a model grows by its snapshots alone.

<!-- bench:models -->

| | dispatch | network | nodal | sector |
| --- | --- | --- | --- | --- |
| for | bounds and one balance: the shape an array library suits best | a small PyPSA model: lines, stores, solar and wind, and pooled caps | dispatch at nodes, where a technology exists only where it is installed | each technology delivers one of five carriers, such as heat or hydrogen |
| variables | p[generator] | p[bus, tech], f[line], charge[store], discharge[store], soc[store] | p[node, tech] | p[node, tech] |
| constraints | power_balance | balance[bus], soc_balance[store], pool_cap[pool] | balance[node] | balance[node, carrier] |
| grouped sums | — | line → bus, store → bus, bus × tech → pool | — | — |
| dimensions | generator 100 | bus 50, tech 12, line 100, store 50 | node 50, tech 12 | node 50, tech 12, carrier 5 |
| density | 100% | 25% | 25% | 25% |
| snapshots | 2–100k | 2–25k | 2–20k | 2–20k |
| columns per snapshot | 100 | 400 | 150 | 150 |
| rows per snapshot | 1 | 150 | 50 | 125 |
| nonzeros per snapshot | 100 | 800 | 150 | 150 |

<!-- bench:/models -->

From 100k columns up, linopy's peak memory stays within 1.4× of specsolve's
on HiGHS, except on `network`, the one model that sums through a grouping.
There it is 2.7× at 1M columns, 1.80 GB against 0.67 GB, and the memory
budget stops linopy at that size
([#2242](https://github.com/fluxopt/specsolve/pull/2242)).

## A script that builds one model

The charts leave out what a script pays to start: the interpreter, the import
and the first build. This table times a new process from launch to exit. The
process builds the model, hands it to HiGHS and exits, without a solve.

<!-- bench:fresh -->

<div class="bench"><div class="bench-table"><table class="bench-heat">
<thead><tr><th>launch to exit</th><th>dispatch<br>10k columns</th><th>network<br>10k columns</th><th>nodal<br>3k columns</th><th>sector<br>3k columns</th></tr></thead>
<tbody>
<tr><td>specsolve</td><td class="own">0.48 s</td><td class="own">0.50 s</td><td class="own">0.48 s</td><td class="own">0.50 s</td></tr>
<tr><td>specsolve-in-memory</td><td data-ratio="0.993">0.47 s · 1.0x</td><td data-ratio="1.045">0.53 s · 1.0x</td><td data-ratio="1.003">0.48 s · 1.0x</td><td data-ratio="0.973">0.49 s · 1.0x</td></tr>
<tr><td>linopy</td><td data-ratio="1.952">0.93 s · 2.0x</td><td data-ratio="2.365">1.19 s · 2.4x</td><td data-ratio="1.999">0.96 s · 2.0x</td><td data-ratio="2.045">1.03 s · 2.0x</td></tr>
<tr><td>pyomo</td><td data-ratio="1.483">0.71 s · 1.5x</td><td data-ratio="1.787">0.90 s · 1.8x</td><td data-ratio="1.434">0.69 s · 1.4x</td><td data-ratio="1.480">0.75 s · 1.5x</td></tr>
</tbody></table></div></div>

<!-- bench:/fresh -->

A script that builds one small model with specsolve and hands it to the solver
finishes in about half a second, about half of linopy's time
([#2031](https://github.com/fluxopt/specsolve/pull/2031)).

## Where specsolve's build spends its time

Each table follows one model up its size ladder and splits specsolve's time
into the [phases](../reference/api.md#specsolve.types.Metrics) its engine
clocks. A phase that grows faster than the model is where a build slows down
first. A phase a run did not clock reads `—`.

<!-- bench:phases -->

<details markdown="1">
<summary><b>dispatch</b> — specsolve's phases on the highs sink</summary>

| phase | 200 columns | 1k columns | 5k columns | 10k columns | 50k columns | 100k columns | 500k columns | 1M columns | 5M columns | 10M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 0.876 ms | 1.04 ms | 1.01 ms | 0.927 ms | 0.915 ms | 1.03 ms | 0.966 ms | 0.978 ms | 1.02 ms | 1.04 ms |
| tidy | 2.8 ms | 3.06 ms | 3.27 ms | 3.07 ms | 3.23 ms | 3.46 ms | 3.7 ms | 4.01 ms | 5.06 ms | 10.6 ms |
| attach | 1.63 ms | 1.27 ms | 1.11 ms | 1.14 ms | 1.25 ms | 1.25 ms | 1.35 ms | 1.64 ms | 1.99 ms | 3.02 ms |
| build | 5.84 ms | 5.79 ms | 5.5 ms | 6.93 ms | 9.85 ms | 11.6 ms | 22.7 ms | 39.8 ms | 117 ms | 206 ms |

</details>

<details markdown="1">
<summary><b>network</b> — specsolve's phases on the highs sink</summary>

| phase | 800 columns | 4k columns | 10k columns | 50k columns | 100k columns | 500k columns | 1M columns | 5M columns | 10M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 1.82 ms | 2.12 ms | 2.05 ms | 2.1 ms | 2.04 ms | 1.93 ms | 2.03 ms | 2.01 ms | 1.93 ms |
| tidy | 7.78 ms | 7.24 ms | 7.71 ms | 9.69 ms | 8.63 ms | 12.9 ms | 15.5 ms | 15.1 ms | 22.6 ms |
| attach | 4.83 ms | 5.15 ms | 4.96 ms | 6.36 ms | 6.83 ms | 13.2 ms | 21.9 ms | 64.5 ms | 86.2 ms |
| build | 25.4 ms | 25 ms | 26.7 ms | 30.9 ms | 36.1 ms | 90.9 ms | 136 ms | 490 ms | 946 ms |

</details>

<details markdown="1">
<summary><b>nodal</b> — specsolve's phases on the highs sink</summary>

| phase | 300 columns | 1.5k columns | 3k columns | 15k columns | 30k columns | 150k columns | 300k columns | 1.5M columns | 3M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 0.922 ms | 1.1 ms | 1.1 ms | 1.07 ms | 1.07 ms | 0.991 ms | 1.06 ms | 1 ms | 1.08 ms |
| tidy | 3.3 ms | 5.31 ms | 3.93 ms | 3.95 ms | 3.73 ms | 4.33 ms | 5.94 ms | 12.7 ms | 13.7 ms |
| attach | 1.51 ms | 1.66 ms | 1.69 ms | 1.84 ms | 2.07 ms | 3.43 ms | 3.91 ms | 12.9 ms | 28.1 ms |
| build | 11.1 ms | 9.38 ms | 11.6 ms | 13.8 ms | 12 ms | 21.8 ms | 32.5 ms | 91.9 ms | 171 ms |

</details>

<details markdown="1">
<summary><b>sector</b> — specsolve's phases on the highs sink</summary>

| phase | 300 columns | 1.5k columns | 3k columns | 15k columns | 30k columns | 150k columns | 300k columns | 1.5M columns | 3M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 1.09 ms | 1.11 ms | 1.12 ms | 1.03 ms | 1.18 ms | 1.1 ms | 1.08 ms | 1.11 ms | 1.09 ms |
| tidy | 4.26 ms | 4.09 ms | 4.06 ms | 4.86 ms | 4.37 ms | 8.17 ms | 9.75 ms | 8.64 ms | 15.4 ms |
| attach | 1.8 ms | 2.36 ms | 2.05 ms | 2.77 ms | 3.71 ms | 7.18 ms | 7.83 ms | 37.4 ms | 47.6 ms |
| build | 12.3 ms | 12.6 ms | 13.4 ms | 16.4 ms | 20.8 ms | 47.8 ms | 63 ms | 219 ms | 403 ms |

</details>

<!-- bench:/phases -->

## Not measured yet

- **Sparsity other than a quarter.** `nodal`, `network` and `sector` are
  sparse at one density, a quarter of the node and technology pairs.
  `pixi run density` sweeps `nodal` from dense to one pair in twelve, and no
  published run has taken that sweep.
- **Solve time.** Every number stops when the model reaches the solver.

## Method

Each measurement runs in its own process, with import excluded and teardown
included, on an idle machine. A point is the median of nine rounds, or of five
where a round takes over a second. Peak memory is `ru_maxrss`. A projection's
two edges carry the last measured step forward, one at its cost per column and
one at its growth rate.
`uv run --locked bench/reproduce.py` runs it again with every version pinned,
and [the harness](https://github.com/fluxopt/specsolve/blob/main/bench/README.md)
has every flag and caveat, such as the allocator cost on polars' peak
([#896](https://github.com/fluxopt/specsolve/issues/896)).
