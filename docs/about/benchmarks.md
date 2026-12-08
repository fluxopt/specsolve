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
([#2349](https://github.com/fluxopt/specsolve/pull/2349)).

## A script that builds one model

The charts leave out what a script pays to start: the interpreter, the import
and the first build. This table times a new process from launch to exit. The
process builds the model, hands it to HiGHS and exits, without a solve.

<!-- bench:fresh -->

<div class="bench"><div class="bench-table"><table class="bench-heat">
<thead><tr><th>launch to exit</th><th>dispatch<br>10k columns</th><th>network<br>10k columns</th><th>nodal<br>3k columns</th><th>sector<br>3k columns</th></tr></thead>
<tbody>
<tr><td>specsolve</td><td class="own">0.49 s</td><td class="own">0.53 s</td><td class="own">0.49 s</td><td class="own">0.49 s</td></tr>
<tr><td>specsolve-in-memory</td><td data-ratio="0.990">0.49 s · 1.0x</td><td data-ratio="1.008">0.54 s · 1.0x</td><td data-ratio="0.977">0.48 s · 1.0x</td><td data-ratio="1.066">0.52 s · 1.1x</td></tr>
<tr><td>linopy</td><td data-ratio="1.929">0.95 s · 1.9x</td><td data-ratio="2.121">1.13 s · 2.1x</td><td data-ratio="1.927">0.94 s · 1.9x</td><td data-ratio="1.935">0.95 s · 1.9x</td></tr>
<tr><td>pyomo</td><td data-ratio="1.349">0.66 s · 1.3x</td><td data-ratio="1.697">0.91 s · 1.7x</td><td data-ratio="1.332">0.65 s · 1.3x</td><td data-ratio="1.657">0.81 s · 1.7x</td></tr>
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
| load | 0.835 ms | 0.86 ms | 0.841 ms | 0.802 ms | 0.855 ms | 0.827 ms | 0.931 ms | 0.916 ms | 0.954 ms | 0.888 ms |
| tidy | 4.63 ms | 4.9 ms | 4.9 ms | 4.64 ms | 4.94 ms | 3.61 ms | 5.56 ms | 6.02 ms | 6.84 ms | 18.7 ms |
| attach | 2.48 ms | 2.74 ms | 2.62 ms | 2.64 ms | 2.48 ms | 1.35 ms | 3.41 ms | 3.41 ms | 3.81 ms | 8.12 ms |
| build | 12.7 ms | 10.3 ms | 10.3 ms | 11.1 ms | 14.5 ms | 17.2 ms | 48.3 ms | 45.9 ms | 232 ms | 295 ms |

</details>

<details markdown="1">
<summary><b>network</b> — specsolve's phases on the highs sink</summary>

| phase | 800 columns | 4k columns | 10k columns | 50k columns | 100k columns | 500k columns | 1M columns | 5M columns | 10M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 1.82 ms | 1.84 ms | 1.85 ms | 1.85 ms | 1.82 ms | 1.92 ms | 1.91 ms | 1.89 ms | 2.06 ms |
| tidy | 11.5 ms | 15 ms | 10.2 ms | 17.1 ms | 17.3 ms | 21.8 ms | 26.8 ms | 33.6 ms | 37.7 ms |
| attach | 8.81 ms | 13.4 ms | 10.5 ms | 15.7 ms | 15.7 ms | 27.2 ms | 47.3 ms | 127 ms | 181 ms |
| build | 44.3 ms | 36.6 ms | 45.8 ms | 49.7 ms | 79.8 ms | 215 ms | 294 ms | 516 ms | 993 ms |

</details>

<details markdown="1">
<summary><b>nodal</b> — specsolve's phases on the highs sink</summary>

| phase | 300 columns | 1.5k columns | 3k columns | 15k columns | 30k columns | 150k columns | 300k columns | 1.5M columns | 3M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 0.888 ms | 0.976 ms | 0.913 ms | 0.855 ms | 0.872 ms | 0.911 ms | 0.87 ms | 0.898 ms | 0.898 ms |
| tidy | 6.19 ms | 4.29 ms | 6.85 ms | 4.74 ms | 6.33 ms | 5.28 ms | 9.67 ms | 16.4 ms | 26.7 ms |
| attach | 2.92 ms | 1.86 ms | 3.56 ms | 2.42 ms | 4.57 ms | 5.08 ms | 10.2 ms | 18.2 ms | 69.6 ms |
| build | 17.3 ms | 15.9 ms | 19.1 ms | 23.9 ms | 20.3 ms | 45.6 ms | 74.4 ms | 168 ms | 278 ms |

</details>

<details markdown="1">
<summary><b>sector</b> — specsolve's phases on the highs sink</summary>

| phase | 300 columns | 1.5k columns | 3k columns | 15k columns | 30k columns | 150k columns | 300k columns | 1.5M columns | 3M columns |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| load | 0.994 ms | 0.981 ms | 1.04 ms | 0.969 ms | 1.05 ms | 1.03 ms | 1.04 ms | 1.06 ms | 1.31 ms |
| tidy | 7.98 ms | 4.59 ms | 5.1 ms | 6.73 ms | 5.24 ms | 5.88 ms | 11.1 ms | 15.8 ms | 31.8 ms |
| attach | 4.87 ms | 4.23 ms | 4.71 ms | 4.49 ms | 5.4 ms | 12.1 ms | 17.7 ms | 84.3 ms | 117 ms |
| build | 24 ms | 17.8 ms | 22.5 ms | 26.4 ms | 39.7 ms | 97 ms | 138 ms | 297 ms | 568 ms |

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
