# carbon_management_unified

The model of [`../carbon_management/`](../carbon_management/README.md), in
another shape: every component is one dimension, `name`. Both cells build one
LP, up to the order of its rows and columns and the last bits of a sum.
`spec.yaml` is written by hand, and `derive.py` writes `sources/` from the
tables `../carbon_management/` holds, so it needs no PyPSA.

The source, its license and its citation are those of
[`../carbon_management/`](../carbon_management/README.md#source-and-license).

## Changes from `../carbon_management/`

- `spec.yaml` holds only what this network builds: 5 variables and 13
  constraints, of PyPSA's 100 and 376. A parameter that holds one value
  everywhere is that value in the spec, and a term it zeroes is gone: every
  snapshot weighting is `3`, the KVL scale is `100000`, no generator has a
  minimum output, and no store splits its dispatch.
- Every component is one dimension, `name`. A label is its component and its
  PyPSA name, `Generator AL1 0 solid biomass`, as 450 names are used by two
  components. `component` holds which one each is.
- An attribute is one table for every component that has it, named for what
  it holds: `Generator_p_nom`, `Line_s_nom` and `Store_e_nom` are
  `given_capacity`, and `Load_p_set` is `demand`. `ATTRIBUTES` and `KEPT` in
  `derive.py` list what each table holds.
- Each bus an asset meets is a `port`: `0` is `bus` or `bus0`, `k` is `bus<k>`.
  `connection` lists the ports, `connection.bus` names the bus of each, and
  `sign` holds the sign at it: -1 where a line or link draws its `p`, 1 where
  a line delivers it, and the component's own `sign` elsewhere.
- The `scenario` and `period` dimensions are dropped from every table, as each
  has one label.
- Only the 35 tables `spec.yaml` reads are written, of the 366 there.
