# The December engine stack, A/B by PR

The build time of every A/B model, measured PR by PR along the stack of #2350,
#2344, #2352, #2342, #2355, #2356, #2308 and #2300, and the whole stack against
`main` at #2349. The page that draws it is
[`docs/development/ab-stack-2026-12-08.html`](../../../docs/development/ab-stack-2026-12-08.html).

- `reports/`: the report of each `python -m bench.ab.compare <base> <head>`,
  6 rounds per side, build time. #2350, #2344 and #2352 were measured together,
  and #2355 not on its own.
- `reports/rerun/`, `reports/*-unit-commitment.md`: each cell the first pass
  called slower, re-run alone with `-k <cell> --rounds 12`.
- `page.py` fills `page.html` with every cell of every report and writes the
  page:

  ```bash
  pixi run -e bench python bench/ab/stack-2026-12-08/page.py
  ```

The harness was `bench/ab` as on #2300's `6a33679`. For a side before #2356,
whose rows still name the constant `rhs`, its model check read that column in a
local patch that is not committed. Measured on a 4-core cloud container at load
0.6 to 2.4, not an idle box.
