# #2342, #2308 and #2300, A/B by model and size

The build time of every A/B model on each of #2342, #2308 and #2300 against
its base, and on the three together against `main` at #2349. The page that
draws it is
[`docs/development/ab-2342-2308-2300.html`](../../../docs/development/ab-2342-2308-2300.html).

- `reports/<run>.md`, `reports/<run>.parquet`: the report and the `--raw`
  rounds of each `python -m bench.ab.compare <base> <head>`, 6 rounds per side,
  build time. `together` is `eaf6312` against `6a33679`.
- `reports/rerun/<base>-<cell>.md`: each model the first pass called slower,
  re-run alone with `-k <cell> --rounds 12`.
- `page.py` fills `page.html` with every model of every run (its verdict, its
  median time per build phase and its six paired rounds) and writes the page:

  ```bash
  pixi run -e bench python bench/ab/2342-2308-2300/page.py
  ```

The harness was `bench/ab` as on #2300's `6a33679`. `together` and #2342's run
have a side before #2356, whose rows still name the constant `rhs`; there its
model check read that column in a local patch that is not committed. Measured on
a 4-core cloud container at load 0.6 to 2.1, not an idle box.
