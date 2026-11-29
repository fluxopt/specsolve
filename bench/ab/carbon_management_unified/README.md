# carbon_management_unified

The model of [`../carbon_management/`](../carbon_management/README.md), with
every component under one dimension, `name`. It is PyPSA's whole spec, not
only what this network builds: every entry is kept, and every row of the
data. Both cells build one LP, up to the order of its rows and columns and the
last bits of a sum. `bench/test_harness.py` holds them to that with
`specsolve.testing.assert_build_equal`.

`convert.py` writes `spec.yaml` and `sources/` from `../carbon_management/`, so
it needs no PyPSA. Neither file is edited by hand:

```bash
pixi run python -m bench.ab.carbon_management_unified.convert
```

The source, its license and its citation are those of
[`../carbon_management/`](../carbon_management/README.md#source-and-license).

## Changes from `../carbon_management/`

- Every component is one dimension, `name`. A label is its component and its
  PyPSA name, `Generator AL1 0 solid biomass`, as 450 names are used by two
  components. A marker is 1 for a name of its components and absent for
  every other name: `in_Generator` for one, `in_Generator_Link_Process` for
  each set of components an entry stands for.
- A family of entries, one per component, is one entry where its members
  read the same once so rewritten: `Generator_p`, `Link_p`, `Process_p` and
  `Store_p` are `p`, and `Generator_fix_p_upper`, `Link_fix_p_upper` and
  `Process_fix_p_upper` are `fix_p_upper`. A member that reads otherwise keeps
  its entry, as `Store_fix_p_upper` does. `bus_of` and `carrier_of` are the
  relations PyPSA names `<Component>_bus` and `<Component>_carrier`, as `bus`
  and `carrier` are dimensions.
- A family of sums, one per component, is one sum over their components
  where they read the same and every entry that reads one adds them all:
  `Line_injection` and `Transformer_injection` are `injection`, so
  `Bus_injection` adds 7 terms where PyPSA adds 9.
- An entry keeps to its components through their marker in its `where:`. A
  `sum` or `count` over a component multiplies its operand by the marker,
  unless nothing the operand reads has a row for another component.
- A relation that refused a missing row reads one as absent, since the names
  of other components have no row there, and an assumption
  `<name>_has_a_row` refuses one for its own components, as before. A
  parameter needs none: its `where:` keeps it to its components.

PyPSA names an attribute differently on some components: a branch's power is
`s` where a generator's is `p`. Where those should be one entry, rename them
in PyPSA's spec with `mathspec.rename` before converting, and the families
that then read the same merge.

| Section | PyPSA | Here |
|---|---|---|
| dimensions | 20 | 13 |
| parameters | 321 | 166, 24 markers among them |
| relations | 28 | 13 |
| conditions | 57 | 30 |
| variables | 70 | 33 |
| expressions | 155 | 103 |
| constraints | 247 | 133 |
| piecewise | 27 | 27 |
| assumptions | 50 | 29 |
| macros | 5 | 5 |

## What is checked

`assert_build_equal` checks only the rows a network builds, and
`carbon_management` builds 14 of the 100 variables and 40 of the 376
constraints of PyPSA's spec, its curves expanded. `coverage.py` runs the
converter on each rung of the PyPSA ladder in `differential/pypsa/rungs/`,
with the rung's own `OPTIMIZE` and `BRANCH_OUTAGES`, and holds each to PyPSA's
LP. Its docstring gives the two commands. Every rung builds PyPSA's LP, and
between them and `carbon_management` the networks build 328 of the 488
variables and constraints (#2264). The 160 that none builds are all rows of
an expanded curve: a `capital_cost` curve on any component, a `marginal_cost`
curve on any but a generator, and an `efficiency` curve on any. No rung gives
a component one of those curves.
