# carbon_management

PyPSA's `carbon_management` example network, as PyPSA hands it to specsolve.
`capture.py` writes `spec.yaml`, `sources/` and `scalars.json` from it.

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
The data here is under the same license. `spec.yaml` is written by PyPSA's
code, which is MIT.

## Changes from the source

- Each source is a table: an array as one row per cell, its NaN and infinite
  cells dropped.
- A label column is cast to its dimension's `dtype`: a datetime under a `str`
  dimension is written `YYYY-MM-DD HH:MM:SS`, an `int` dimension is `Int64`.
- Every build cap `*_nom_max`, every energy sum `*_e_sum_min` and
  `*_e_sum_max`, and `Line_x_pu_eff` read a dropped row as `missing: absent`,
  as `ABSENT` in `capture.py` lists.
- Every table is written as zstd-compressed parquet.
- PyPSA hands its tables over as relations, which mathspec has replaced with
  mappings and dimensions with members. Each one-to-one relation is a mapping
  of its key, named for its column: `Generator_bus` is `Generator[bus]`,
  `Line_bus0` is `Line[bus0]`. A unit's ports are the dimension `Link_port`
  over `[Link, port]` with the mappings `bus` and `owner`, a delayed port's
  source is `Link_delayed[source]` over `[Link, port, snapshot]`, and a
  maintenance cover is a dimension over `[Generator, scenario, snapshot, start]`,
  `start` an alias of `snapshot`; `Process` likewise. `capture.py` still writes
  PyPSA's own relations, so this is a hand edit on top of its output.
- PyPSA's spec compares a nominal capacity and a cap with `inf`, which the
  language does not have. A test that a cap is finite is the cap's bare name,
  a test that a nominal capacity is finite is gone, and each `*_nom_rated`,
  the nominal capacity but zero where it is infinite, is the nominal capacity
  itself. This is a hand edit on top of `capture.py`'s output too.
- The assumption that counts the scenarios counts `scenario_weight > 0`, as
  the PyPSA example in mathspec does: a bare name that refuses a missing row is
  true everywhere, so mathspec refuses it. A hand edit too.
