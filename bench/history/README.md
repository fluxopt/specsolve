# Build time across main

Every model the A/B harness in [`bench/ab`](../ab) builds, timed at every
fifth of 100 consecutive commits on `main` and at #2199: 115 models at 22
commits. Each build runs against that commit's own `src/`, on the same input,
and nothing is solved. Open [`dashboard.html`](dashboard.html) in a browser
for a timeline per model and a heatmap of every model against the oldest
commit that builds it. It loads d3 from jsdelivr and carries its numbers
inline.

| File             | Holds                                                                        |
| ---------------- | ---------------------------------------------------------------------------- |
| `commits.csv`    | The commits timed, with their PR, subject and mathspec pin                   |
| `builds.parquet` | One row per timed build: seconds, peak memory, phases, load average          |
| `summary.csv`    | One row per commit and model: the median, fastest and slowest of four builds |
| `host.json`      | The machine, the polars version and the commit the harness came from         |
| `dashboard.html` | The dashboard, with `summary.csv` and `commits.csv` inline                   |

The machine is a 4-core cloud container, not the dedicated benchmark box, so
absolute times differ from [the published page](../../docs/about/benchmarks.md).
The trend between commits is the claim. Commits before #2199 pin mathspec 0.4
and run with it, and the four models that need mathspec 0.5 do not build there.

## Taking it again

```bash
pixi run -e bench python bench/history/materialize.py   # every cell's spec and sources to files, once
pip install --no-deps --target bench/.cache/history/mathspec-0.4.0 mathspec==0.4.0
pixi run -e bench python bench/history/run.py           # two passes in shuffled order; resumable
pixi run -e bench python bench/history/summarize.py     # builds.parquet, summary.csv, host.json
pixi run -e bench python bench/history/dashboard.py     # the numbers into dashboard.html
```

`materialize.py` writes the cells as this checkout's harness defines them,
so every commit builds the same input. `run.py` starts one
[`worker.py`](worker.py) per commit, which builds each model once off the clock
and then twice on it. Everything but the committed files stays under
`bench/.cache/history/`. Edit `commits.csv` to time other commits.
