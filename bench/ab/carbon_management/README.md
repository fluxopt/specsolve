# carbon_management

PyPSA's `carbon_management` example network, as PyPSA hands it to specsolve.
`spec.yaml` is written by hand, and `capture.py` writes `sources/` from what PyPSA
hands over.

## Source and license

The network is 20 days of the hybrid scenario of Hofmann, F., Tries, C.,
Neumann, F. et al. H2 and CO2 network strategies for the European energy
system. *Nat Energy* 10, 715–724 (2025),
[doi:10.1038/s41560-025-01752-6](https://doi.org/10.1038/s41560-025-01752-6),
built with PyPSA-Eur. PyPSA distributes it as
`pypsa.examples.carbon_management()`, from `data.pypsa.org`.

PyPSA licenses its example network data under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), copyright PyPSA
contributors ([PyPSA's `REUSE.toml`](https://github.com/PyPSA/PyPSA/blob/master/REUSE.toml)).
The data here is under the same license. `spec.yaml` is cut down from the spec
PyPSA's code writes, which is MIT.

## Changes from the source

- `spec.yaml` holds only what this network builds. It builds the model PyPSA's
  full spec builds, up to the order of the rows and columns and the last bits of
  a sum. A parameter that holds one value everywhere is that value in the spec,
  and a term it zeroes is gone: every snapshot weighting is `3`, the KVL scale
  is `100000`, no generator has a minimum output, and no store splits its
  dispatch.
- Every component is one dimension, `name`. A label is its component and its
  PyPSA name, `Generator AL1 0 solid biomass`, as 450 names are used by two
  components. `component` holds which one each is.
- An attribute is one table for every component that has it, named for what
  it holds: `Generator_p_nom`, `Line_s_nom` and `Store_e_nom` are
  `given_capacity`, and `Load_p_set` is `demand`. `ATTRIBUTES` and `KEPT` in
  `capture.py` list what each table holds.
- Each bus an asset meets is a `port`: `0` is `bus` or `bus0`, `k` is `bus<k>`.
  `port_bus` names the bus, and `sign` holds the sign at it: -1 where a line or
  link draws its `p`, 1 where a line delivers it, and the component's own
  `sign` elsewhere.
- The `scenario` and `period` dimensions are dropped from every table, as each
  has one label.
- Each source is a table: an array as one row per cell, its NaN cells dropped.
- A label column is a string, a datetime written `YYYY-MM-DD HH:MM:SS`, and
  `port` is `Int64`.
- Every table is written as zstd-compressed parquet.
