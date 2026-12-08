A/B: base `eaf6312` (`eaf6312a`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 20 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.66 before, 2.18 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | 24 | 12 | 25.4 | 20.1 | -17.6% | 17/20 | faster |
| `grid-baseline-s` | 24000 | 12000 | 35.9 | 30.3 | -11.7% | 19/20 | faster |
| `grid-baseline-below` | 240000 | 120000 | 99.9 | 83.1 | -20.8% | 20/20 | faster |
| `grid-baseline-above` | 260000 | 130000 | 102 | 81.5 | -19.4% | 19/20 | faster |
| `grid-dims-1-tiny` | 24 | 12 | 19.5 | 16.6 | -16.2% | 18/20 | faster |
| `grid-dims-1-s` | 24000 | 12000 | 29.3 | 24.6 | -15.9% | 19/20 | faster |
| `grid-dims-1-below` | 240000 | 120000 | 90.6 | 71.1 | -21.7% | 20/20 | faster |
| `grid-dims-1-above` | 260000 | 130000 | 98.2 | 77.9 | -18.4% | 19/20 | faster |
| `grid-dims-3-tiny` | 48 | 24 | 26.7 | 24.4 | -10.0% | 18/20 | faster |
| `grid-dims-3-s` | 24000 | 12000 | 41 | 32.3 | -21.1% | 19/20 | faster |
| `grid-dims-3-below` | 240000 | 120000 | 105 | 90.8 | -17.4% | 20/20 | faster |
| `grid-dims-3-above` | 259992 | 129996 | 115 | 96 | -16.7% | 19/20 | faster |
| `grid-terms-1-tiny` | 24 | 24 | 18.9 | 18.4 | -3.9% | 12/20 | no change |
| `grid-terms-1-s` | 24000 | 24000 | 35.9 | 31.7 | -7.7% | 16/20 | faster |
| `grid-terms-1-below` | 240000 | 240000 | 131 | 104 | -21.3% | 20/20 | faster |
| `grid-terms-1-above` | 260000 | 260000 | 123 | 103 | -20.1% | 20/20 | faster |
| `grid-terms-4-tiny` | 32 | 8 | 32.9 | 24.5 | -30.9% | 19/20 | faster |
| `grid-terms-4-s` | 24000 | 6000 | 41.6 | 32.8 | -24.3% | 19/20 | faster |
| `grid-terms-4-below` | 240000 | 60000 | 91.5 | 70.8 | -20.5% | 20/20 | faster |
| `grid-terms-4-above` | 260000 | 65000 | 150 | 83.7 | -42.5% | 20/20 | faster |
| `grid-broadcast-tiny` | 27 | 12 | 27.2 | 23 | -15.7% | 20/20 | faster |
| `grid-broadcast-s` | 27000 | 12000 | 38.5 | 30.7 | -17.3% | 18/20 | faster |
| `grid-broadcast-below` | 270000 | 120000 | 117 | 88.8 | -20.3% | 20/20 | faster |
| `grid-broadcast-above` | 292500 | 130000 | 118 | 90.1 | -24.5% | 20/20 | faster |
| `grid-mask-constraint-all-tiny` | 24 | 12 | 26.6 | 25 | -3.9% | 13/20 | no change |
| `grid-mask-constraint-all-s` | 24000 | 12000 | 37.4 | 31.5 | -17.1% | 19/20 | faster |
| `grid-mask-constraint-all-below` | 240000 | 120000 | 104 | 89 | -17.1% | 19/20 | faster |
| `grid-mask-constraint-all-above` | 260000 | 130000 | 103 | 87.6 | -16.1% | 19/20 | faster |
| `grid-mask-constraint-half-tiny` | 24 | 7 | 26.5 | 24.4 | -8.6% | 15/20 | faster |
| `grid-mask-constraint-half-s` | 24000 | 5984 | 38.1 | 32.2 | -16.4% | 19/20 | faster |
| `grid-mask-constraint-half-below` | 240000 | 59741 | 109 | 85.3 | -22.8% | 20/20 | faster |
| `grid-mask-constraint-half-above` | 260000 | 64763 | 114 | 84.2 | -28.9% | 20/20 | faster |
| `grid-mask-constraint-sparse-tiny` | 24 |  | 19.4 | 18.4 | -6.5% | 15/20 | no change |
| `grid-mask-constraint-sparse-s` | 24000 | 132 | 37.5 | 32.9 | -15.9% | 15/20 | faster |
| `grid-mask-constraint-sparse-below` | 240000 | 1200 | 91.1 | 79.6 | -15.7% | 16/20 | faster |
| `grid-mask-constraint-sparse-above` | 260000 | 1315 | 98.2 | 78 | -17.1% | 18/20 | faster |
| `grid-mask-constraint-relation-tiny` | 24 |  | 24 | 23.7 | -3.9% | 13/20 | no change |
| `grid-mask-constraint-relation-s` | 24000 | 6060 | 44.1 | 37.5 | -12.5% | 16/20 | faster |
| `grid-mask-constraint-relation-below` | 240000 | 59612 | 117 | 93.5 | -20.3% | 19/20 | faster |
| `grid-mask-constraint-relation-above` | 260000 | 65036 | 120 | 97.3 | -17.6% | 20/20 | faster |
| `grid-mask-variable-half-tiny` | 18 | 6 | 29.3 | 27.6 | -4.9% | 14/20 | faster |
| `grid-mask-variable-half-s` | 18050 | 6050 | 43.5 | 41.3 | -7.0% | 15/20 | no change |
| `grid-mask-variable-half-below` | 179694 | 59694 | 128 | 107 | -17.1% | 20/20 | faster |
| `grid-mask-variable-half-above` | 194781 | 64781 | 142 | 117 | -20.1% | 20/20 | faster |
| `grid-mask-variable-presence-tiny` | 16 | 4 | 28.5 | 29.1 | +3.2% | 9/20 | no change |
| `grid-mask-variable-presence-s` | 15572 | 3572 | 41.3 | 38.6 | -5.2% | 16/20 | no change |
| `grid-mask-variable-presence-below` | 156037 | 36037 | 115 | 89.5 | -18.3% | 20/20 | faster |
| `grid-mask-variable-presence-above` | 168957 | 38957 | 128 | 102 | -17.0% | 20/20 | faster |
| `grid-mask-both-tiny` | 18 | 5 | 30.6 | 30.6 | -1.6% | 13/20 | no change |
| `grid-mask-both-s` | 18050 | 3046 | 45 | 41.9 | -3.9% | 14/20 | faster |
| `grid-mask-both-below` | 179694 | 29765 | 128 | 102 | -18.5% | 20/20 | faster |
| `grid-mask-both-above` | 194781 | 32171 | 136 | 107 | -18.1% | 20/20 | faster |
| `grid-order-shuffled-tiny` | 24 | 12 | 24.3 | 21.6 | -11.0% | 15/20 | faster |
| `grid-order-shuffled-s` | 24000 | 12000 | 38.4 | 31.4 | -20.8% | 20/20 | faster |
| `grid-order-shuffled-below` | 240000 | 120000 | 108 | 86.1 | -18.9% | 20/20 | faster |
| `grid-order-shuffled-above` | 260000 | 130000 | 106 | 91.3 | -16.2% | 19/20 | faster |
| `grid-order-reversed-tiny` | 24 | 12 | 26.1 | 22.4 | -15.9% | 17/20 | faster |
| `grid-order-reversed-s` | 24000 | 12000 | 37 | 31.5 | -14.0% | 18/20 | faster |
| `grid-order-reversed-below` | 240000 | 120000 | 99.7 | 84.9 | -17.9% | 19/20 | faster |
| `grid-order-reversed-above` | 260000 | 130000 | 103 | 88.2 | -14.0% | 20/20 | faster |
| `grid-index-shuffled-tiny` | 24 | 12 | 26.9 | 23.7 | -16.1% | 15/20 | faster |
| `grid-index-shuffled-s` | 24000 | 12000 | 40.8 | 32.2 | -17.7% | 19/20 | faster |
| `grid-index-shuffled-below` | 240000 | 120000 | 148 | 115 | -22.2% | 20/20 | faster |
| `grid-index-shuffled-above` | 260000 | 130000 | 148 | 122 | -18.6% | 18/20 | faster |
| `grid-labels-str-tiny` | 24 | 12 | 24.7 | 21.3 | -9.7% | 19/20 | faster |
| `grid-labels-str-s` | 24000 | 12000 | 36.7 | 32.4 | -14.2% | 19/20 | faster |
| `grid-labels-str-below` | 240000 | 120000 | 126 | 107 | -14.6% | 20/20 | faster |
| `grid-labels-str-above` | 260000 | 130000 | 129 | 113 | -8.9% | 20/20 | faster |
| `grid-bounds-none-tiny` | 24 | 12 | 20.2 | 18.8 | -5.7% | 15/20 | faster |
| `grid-bounds-none-s` | 24000 | 12000 | 31.3 | 27.5 | -12.5% | 17/20 | faster |
| `grid-bounds-none-below` | 240000 | 120000 | 91.8 | 75 | -17.2% | 20/20 | faster |
| `grid-bounds-none-above` | 260000 | 130000 | 86.8 | 73.2 | -16.1% | 18/20 | faster |
| `grid-bounds-scalar-tiny` | 24 | 12 | 21.7 | 20.3 | -10.8% | 15/20 | no change |
| `grid-bounds-scalar-s` | 24000 | 12000 | 31.7 | 27.3 | -14.8% | 17/20 | faster |
| `grid-bounds-scalar-below` | 240000 | 120000 | 88.2 | 73.2 | -16.7% | 20/20 | faster |
| `grid-bounds-scalar-above` | 260000 | 130000 | 87.5 | 71.5 | -19.1% | 20/20 | faster |
| `grid-bounds-first-tiny` | 24 | 12 | 23.7 | 21.6 | -9.6% | 14/20 | faster |
| `grid-bounds-first-s` | 24000 | 12000 | 36.2 | 30.4 | -16.5% | 19/20 | faster |
| `grid-bounds-first-below` | 240000 | 120000 | 101 | 81.5 | -19.9% | 20/20 | faster |
| `grid-bounds-first-above` | 260000 | 130000 | 101 | 82.2 | -15.6% | 19/20 | faster |
| `grid-shift-tiny` | 24 | 12 | 26.3 | 24 | -11.2% | 17/20 | faster |
| `grid-shift-s` | 24000 | 12000 | 38.8 | 33.4 | -14.2% | 18/20 | faster |
| `grid-shift-below` | 240000 | 120000 | 118 | 102 | -12.3% | 20/20 | faster |
| `grid-shift-above` | 260000 | 130000 | 121 | 105 | -12.6% | 20/20 | faster |
| `grid-quadratic-tiny` | 24 | 24 | 31.3 | 25 | -21.3% | 17/20 | faster |
| `grid-quadratic-s` | 24000 | 24000 | 46.1 | 37.6 | -19.3% | 19/20 | faster |
| `grid-quadratic-below` | 240000 | 240000 | 126 | 99.7 | -20.9% | 20/20 | faster |
| `grid-quadratic-above` | 260000 | 260000 | 133 | 115 | -11.9% | 18/20 | faster |
| `grid-domain-binary-tiny` | 24 | 12 | 24.8 | 22.4 | -9.3% | 13/20 | faster |
| `grid-domain-binary-s` | 24000 | 12000 | 35.6 | 31.7 | -9.3% | 17/20 | faster |
| `grid-domain-binary-below` | 240000 | 120000 | 101 | 83.6 | -15.2% | 20/20 | faster |
| `grid-domain-binary-above` | 260000 | 130000 | 98.6 | 88.4 | -13.4% | 18/20 | faster |
| `grid-domain-integer-tiny` | 24 | 12 | 24.1 | 22.9 | -6.7% | 14/20 | faster |
| `grid-domain-integer-s` | 24000 | 12000 | 36.2 | 30.2 | -15.4% | 19/20 | faster |
| `grid-domain-integer-below` | 240000 | 120000 | 108 | 88.1 | -19.2% | 19/20 | faster |
| `grid-domain-integer-above` | 260000 | 130000 | 102 | 88.3 | -15.5% | 20/20 | faster |
| `grid-grouped-tiny` | 24 | 16 | 34.1 | 27.9 | -17.5% | 20/20 | faster |
| `grid-grouped-s` | 24000 | 13200 | 48.5 | 39.2 | -21.5% | 18/20 | faster |
| `grid-grouped-below` | 240000 | 132000 | 131 | 102 | -21.0% | 20/20 | faster |
| `grid-grouped-above` | 260000 | 143000 | 128 | 110 | -14.7% | 19/20 | faster |
| `grid-aggregate-tiny` | 24 | 15 | 27.3 | 23.2 | -14.1% | 20/20 | faster |
| `grid-aggregate-s` | 24000 | 15000 | 40.1 | 32.1 | -18.4% | 17/20 | faster |
| `grid-aggregate-below` | 240000 | 150000 | 109 | 87.8 | -17.0% | 20/20 | faster |
| `grid-aggregate-above` | 260000 | 162500 | 114 | 89.1 | -21.2% | 19/20 | faster |
| `grid-domain-binary-gated-tiny` | 24 | 24 | 29 | 22.8 | -19.9% | 20/20 | faster |
| `grid-domain-binary-gated-s` | 24000 | 24000 | 43.4 | 33.7 | -23.3% | 19/20 | faster |
| `grid-domain-binary-gated-below` | 240000 | 240000 | 126 | 94.6 | -23.1% | 20/20 | faster |
| `grid-domain-binary-gated-above` | 260000 | 260000 | 128 | 103 | -20.2% | 19/20 | faster |
| `grid-milp-tiny` | 48 | 36 | 41.8 | 35 | -13.9% | 18/20 | faster |
| `grid-milp-s` | 24000 | 19464 | 64.4 | 45.6 | -29.0% | 20/20 | faster |
| `grid-milp-below` | 240000 | 191580 | 172 | 133 | -23.1% | 20/20 | faster |
| `grid-milp-above` | 259992 | 207432 | 177 | 137 | -24.0% | 18/20 | faster |
| `grid-worst-tiny` | 84 | 62 | 68.8 | 51 | -25.3% | 20/20 | faster |
| `grid-worst-s` | 21536 | 13160 | 86.5 | 64.4 | -24.2% | 20/20 | faster |
| `grid-worst-below` | 215115 | 131067 | 164 | 121 | -27.3% | 20/20 | faster |
| `grid-worst-above` | 233011 | 141973 | 210 | 185 | -11.2% | 19/20 | faster |
| `case-dispatch-s` | 100000 | 1000 | 29.4 | 23.7 | -17.4% | 19/20 | faster |
| `case-nodal-s` | 30000 | 10000 | 33.7 | 29 | -8.0% | 17/20 | faster |
| `case-transport-s` | 98000 | 14000 | 55.2 | 48.9 | -12.8% | 16/20 | faster |
| `case-storage-s` | 100000 | 21000 | 55.9 | 43 | -28.0% | 20/20 | faster |
| `case-fleet-s` | 120000 | 60200 | 105 | 47.1 | -54.7% | 20/20 | faster |
| `case-profiled-s` | 120000 | 10000 | 52.4 | 44.6 | -15.7% | 19/20 | faster |
| `port-dispatch` | 8 | 4 | 15.5 | 14.4 | -9.4% | 16/20 | faster |
| `port-facility_location` | 816 | 850 | 20.8 | 16.8 | -22.3% | 20/20 | faster |
| `port-genx_piecewise_fuel` | 531 | 697 | 158 | 109 | -28.8% | 20/20 | faster |
| `port-monthly_budget` | 12 | 10 | 25.4 | 22 | -11.9% | 18/20 | faster |
| `port-multi_period` | 16 | 18 | 25.4 | 21.8 | -8.5% | 18/20 | faster |
| `port-osemosys_utopia` | 5733 | 5124 | 97.9 | 71.5 | -23.6% | 20/20 | faster |
| `port-piecewise` | 30 | 21 | 95.8 | 86.2 | -8.9% | 16/20 | faster |
| `port-piecewise_conversion` | 57 | 54 | 62 | 42.8 | -33.6% | 20/20 | faster |
| `port-piecewise_lp` | 12 | 27 | 101 | 86.7 | -10.8% | 16/20 | faster |
| `port-piecewise_ragged` | 45 | 30 | 116 | 110 | -10.0% | 15/20 | faster |
| `port-pypsa_ac_dc` | 187 | 391 | 86.5 | 59.2 | -28.4% | 20/20 | faster |
| `port-pypsa_committable_extendable` | 14 | 20 | 42.7 | 32.5 | -24.8% | 20/20 | faster |
| `port-pypsa_cvar` | 25 | 31 | 41.1 | 28 | -31.8% | 20/20 | faster |
| `port-pypsa_cyclic_storage` | 32 | 34 | 73.6 | 51.8 | -28.2% | 19/20 | faster |
| `port-pypsa_energy_sum` | 12 | 6 | 36.8 | 27.9 | -26.3% | 19/20 | faster |
| `port-pypsa_fixed` | 15 | 20 | 47 | 32.3 | -30.5% | 20/20 | faster |
| `port-pypsa_global_limits` | 30 | 40 | 74.8 | 50.1 | -36.1% | 20/20 | faster |
| `port-pypsa_growth_limit` | 28 | 33 | 44.5 | 37.4 | -15.5% | 18/20 | faster |
| `port-pypsa_kvl` | 24 | 16 | 39.3 | 28.9 | -24.3% | 20/20 | faster |
| `port-pypsa_linearized_uc` | 32 | 34 | 49.5 | 32.7 | -36.1% | 20/20 | faster |
| `port-pypsa_link_delay` | 24 | 12 | 30.1 | 26.4 | -16.1% | 18/20 | faster |
| `port-pypsa_losses` | 48 | 132 | 74.6 | 51.7 | -26.8% | 20/20 | faster |
| `port-pypsa_min_up_down` | 96 | 143 | 67.7 | 45.5 | -32.4% | 20/20 | faster |
| `port-pypsa_mixed_cycling` | 32 | 12 | 59.2 | 45.6 | -26.9% | 19/20 | faster |
| `port-pypsa_modular` | 18 | 19 | 35.6 | 26.4 | -25.2% | 20/20 | faster |
| `port-pypsa_multi_period` | 15 | 16 | 29.4 | 25.4 | -12.6% | 18/20 | faster |
| `port-pypsa_multilink` | 4 | 3 | 21.4 | 18.6 | -13.6% | 16/20 | faster |
| `port-pypsa_ramp` | 20 | 30 | 49 | 37.6 | -21.7% | 17/20 | faster |
| `port-pypsa_spill` | 48 | 18 | 58.2 | 44.8 | -22.4% | 20/20 | faster |
| `port-pypsa_stochastic` | 20 | 27 | 23.6 | 18.6 | -16.7% | 17/20 | faster |
| `port-pypsa_storage` | 32 | 34 | 83.4 | 62.7 | -25.8% | 19/20 | faster |
| `port-pypsa_store` | 25 | 18 | 50.7 | 37.1 | -24.7% | 20/20 | faster |
| `port-pypsa_transport` | 20 | 12 | 27.8 | 25.9 | -11.7% | 15/20 | faster |
| `port-pypsa_unit_commitment` | 32 | 36 | 66.4 | 92.1 | +43.5% | 2/20 | slower |
| `port-reserves` | 12 | 18 | 64.9 | 47.7 | -26.5% | 20/20 | faster |
| `port-stigler_diet` | 77 | 9 | 13.7 | 11.9 | -16.7% | 16/20 | faster |
| `port-storage` | 20 | 8 | 26.6 | 19.8 | -29.7% | 20/20 | faster |
| `port-telephone_routing` | 17 | 11 | 24.6 | 17.3 | -27.2% | 19/20 | faster |
| `port-transport` | 6 | 4 | 29.5 | 23.6 | -14.3% | 16/20 | faster |
| `port-transport_dantzig` | 6 | 5 | 18.1 | 15.5 | -11.6% | 17/20 | faster |
| `port-transport_modes` | 11 | 5 | 21.7 | 19 | -20.1% | 18/20 | faster |
| `port-transport_pwl` | 108 | 77 | 56.2 | 34.4 | -37.5% | 20/20 | faster |
| `port-tsp_mtz` | 289 | 274 | 39.5 | 30.6 | -23.7% | 19/20 | faster |

155 faster, 9 no change, 1 slower. The verdicts hold the false discovery rate at 5% over these 165 cells: of the 156 that moved, about 7.8 may be chance. A cell left at *no change* may still have moved less than its rounds can tell: re-run it with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | load | 0.741 | 0.692 | +1.2% | 9/20 | no change |
| `grid-baseline-tiny` | tidy | 5.28 | 4.59 | -7.6% | 14/20 | no change |
| `grid-baseline-tiny` | attach | 2.22 | 1.88 | -10.5% | 12/20 | no change |
| `grid-baseline-tiny` | build | 15.6 | 12.5 | -25.0% | 17/20 | faster |
| `grid-baseline-s` | load | 0.717 | 0.676 | -9.3% | 13/20 | no change |
| `grid-baseline-s` | tidy | 5.86 | 5.75 | +6.6% | 8/20 | no change |
| `grid-baseline-s` | attach | 5.35 | 4.91 | -4.8% | 15/20 | no change |
| `grid-baseline-s` | build | 23.5 | 19 | -19.9% | 18/20 | faster |
| `grid-baseline-below` | load | 0.721 | 0.69 | -8.3% | 12/20 | no change |
| `grid-baseline-below` | tidy | 13.4 | 12.5 | -3.8% | 11/20 | no change |
| `grid-baseline-below` | attach | 17.1 | 16.5 | -2.0% | 11/20 | no change |
| `grid-baseline-below` | build | 67.6 | 50.7 | -30.2% | 20/20 | faster |
| `grid-baseline-above` | load | 0.78 | 0.742 | -7.9% | 14/20 | no change |
| `grid-baseline-above` | tidy | 13.9 | 12.3 | -10.6% | 13/20 | no change |
| `grid-baseline-above` | attach | 19.1 | 18.6 | -6.2% | 12/20 | no change |
| `grid-baseline-above` | build | 68.1 | 50.2 | -24.6% | 19/20 | faster |
| `grid-dims-1-tiny` | load | 0.652 | 0.618 | -3.5% | 11/20 | no change |
| `grid-dims-1-tiny` | tidy | 3.59 | 3.43 | -5.8% | 11/20 | no change |
| `grid-dims-1-tiny` | attach | 1.33 | 1.38 | +10.7% | 7/20 | no change |
| `grid-dims-1-tiny` | build | 13.9 | 11 | -18.7% | 20/20 | faster |
| `grid-dims-1-s` | load | 0.648 | 0.711 | +10.5% | 9/20 | no change |
| `grid-dims-1-s` | tidy | 5.11 | 5.18 | +6.0% | 10/20 | no change |
| `grid-dims-1-s` | attach | 3.47 | 3.43 | -0.2% | 10/20 | no change |
| `grid-dims-1-s` | build | 19.6 | 15 | -25.3% | 19/20 | faster |
| `grid-dims-1-below` | load | 0.705 | 0.647 | -12.7% | 14/20 | no change |
| `grid-dims-1-below` | tidy | 19.8 | 17.1 | -4.4% | 13/20 | no change |
| `grid-dims-1-below` | attach | 13.7 | 12.9 | -6.9% | 13/20 | no change |
| `grid-dims-1-below` | build | 54.2 | 37.4 | -29.0% | 20/20 | faster |
| `grid-dims-1-above` | load | 0.815 | 0.738 | -8.2% | 13/20 | no change |
| `grid-dims-1-above` | tidy | 21.5 | 19.6 | -6.3% | 12/20 | no change |
| `grid-dims-1-above` | attach | 14.1 | 14.1 | -1.5% | 11/20 | no change |
| `grid-dims-1-above` | build | 58.3 | 43 | -27.8% | 20/20 | faster |
| `grid-dims-3-tiny` | load | 0.743 | 0.666 | -7.2% | 13/20 | no change |
| `grid-dims-3-tiny` | tidy | 5.58 | 5.25 | -5.0% | 12/20 | no change |
| `grid-dims-3-tiny` | attach | 3.14 | 3.12 | -0.4% | 10/20 | no change |
| `grid-dims-3-tiny` | build | 17.2 | 14.5 | -15.9% | 20/20 | faster |
| `grid-dims-3-s` | load | 0.689 | 0.673 | +2.0% | 9/20 | no change |
| `grid-dims-3-s` | tidy | 6.62 | 5.79 | -2.6% | 12/20 | no change |
| `grid-dims-3-s` | attach | 6.28 | 6.5 | -0.8% | 11/20 | no change |
| `grid-dims-3-s` | build | 26.2 | 19 | -30.3% | 20/20 | faster |
| `grid-dims-3-below` | load | 0.706 | 0.769 | +10.8% | 7/20 | no change |
| `grid-dims-3-below` | tidy | 11.9 | 12.6 | +6.9% | 5/20 | no change |
| `grid-dims-3-below` | attach | 20.2 | 20.5 | +4.1% | 8/20 | no change |
| `grid-dims-3-below` | build | 72.3 | 54.3 | -27.4% | 20/20 | faster |
| `grid-dims-3-above` | load | 0.809 | 0.677 | -4.6% | 15/20 | no change |
| `grid-dims-3-above` | tidy | 12.9 | 12.1 | -2.9% | 11/20 | no change |
| `grid-dims-3-above` | attach | 22.8 | 22.8 | +0.1% | 10/20 | no change |
| `grid-dims-3-above` | build | 77.9 | 61.4 | -22.5% | 20/20 | faster |
| `grid-terms-1-tiny` | load | 0.599 | 0.786 | +16.6% | 7/20 | slower |
| `grid-terms-1-tiny` | tidy | 4.88 | 4.39 | -4.0% | 12/20 | no change |
| `grid-terms-1-tiny` | attach | 2.28 | 2.11 | -4.9% | 13/20 | no change |
| `grid-terms-1-tiny` | build | 11.5 | 10.8 | -8.0% | 13/20 | no change |
| `grid-terms-1-s` | load | 0.674 | 0.645 | -0.7% | 11/20 | no change |
| `grid-terms-1-s` | tidy | 6.42 | 6.23 | -6.7% | 12/20 | no change |
| `grid-terms-1-s` | attach | 6.88 | 7.58 | +3.5% | 8/20 | no change |
| `grid-terms-1-s` | build | 22.1 | 18.2 | -18.3% | 18/20 | faster |
| `grid-terms-1-below` | load | 0.672 | 0.664 | -3.3% | 11/20 | no change |
| `grid-terms-1-below` | tidy | 17.7 | 19.7 | +10.2% | 8/20 | no change |
| `grid-terms-1-below` | attach | 26.4 | 27 | +0.5% | 9/20 | no change |
| `grid-terms-1-below` | build | 86.1 | 56 | -34.3% | 20/20 | faster |
| `grid-terms-1-above` | load | 0.67 | 0.674 | -0.7% | 10/20 | no change |
| `grid-terms-1-above` | tidy | 18.2 | 17.6 | -0.1% | 10/20 | no change |
| `grid-terms-1-above` | attach | 27.6 | 28.3 | +2.6% | 8/20 | no change |
| `grid-terms-1-above` | build | 76.4 | 52.9 | -30.0% | 20/20 | faster |
| `grid-terms-4-tiny` | load | 1.9 | 0.911 | -49.1% | 19/20 | faster |
| `grid-terms-4-tiny` | tidy | 4.75 | 4.53 | -8.2% | 14/20 | no change |
| `grid-terms-4-tiny` | attach | 2.44 | 2.42 | -5.8% | 11/20 | no change |
| `grid-terms-4-tiny` | build | 23.2 | 16.4 | -33.5% | 18/20 | faster |
| `grid-terms-4-s` | load | 0.904 | 0.801 | +2.4% | 9/20 | no change |
| `grid-terms-4-s` | tidy | 5.39 | 5.33 | -3.1% | 14/20 | no change |
| `grid-terms-4-s` | attach | 4.11 | 4.09 | +3.6% | 8/20 | no change |
| `grid-terms-4-s` | build | 31 | 21.4 | -28.0% | 20/20 | faster |
| `grid-terms-4-below` | load | 0.847 | 0.909 | +4.9% | 7/20 | no change |
| `grid-terms-4-below` | tidy | 8.4 | 9.27 | +12.1% | 6/20 | no change |
| `grid-terms-4-below` | attach | 10.4 | 11.6 | +10.0% | 3/20 | slower |
| `grid-terms-4-below` | build | 70 | 48.7 | -31.1% | 20/20 | faster |
| `grid-terms-4-above` | load | 0.997 | 0.816 | -9.7% | 13/20 | no change |
| `grid-terms-4-above` | tidy | 8.74 | 9.28 | +2.9% | 9/20 | no change |
| `grid-terms-4-above` | attach | 11.5 | 11.1 | +1.8% | 8/20 | no change |
| `grid-terms-4-above` | build | 128 | 62.7 | -49.0% | 20/20 | faster |
| `grid-broadcast-tiny` | load | 0.73 | 0.786 | +17.0% | 7/20 | no change |
| `grid-broadcast-tiny` | tidy | 4.84 | 4.73 | -1.1% | 11/20 | no change |
| `grid-broadcast-tiny` | attach | 2.4 | 2.3 | -0.5% | 10/20 | no change |
| `grid-broadcast-tiny` | build | 18.7 | 15.2 | -19.0% | 19/20 | faster |
| `grid-broadcast-s` | load | 0.771 | 0.629 | -17.1% | 16/20 | no change |
| `grid-broadcast-s` | tidy | 5.47 | 5.3 | +3.0% | 10/20 | no change |
| `grid-broadcast-s` | attach | 5.06 | 5.18 | +3.2% | 9/20 | no change |
| `grid-broadcast-s` | build | 27 | 20.1 | -25.8% | 19/20 | faster |
| `grid-broadcast-below` | load | 0.758 | 0.883 | +12.8% | 7/20 | no change |
| `grid-broadcast-below` | tidy | 12.7 | 12.6 | -0.3% | 10/20 | no change |
| `grid-broadcast-below` | attach | 18.2 | 18 | +1.7% | 8/20 | no change |
| `grid-broadcast-below` | build | 82 | 58 | -29.4% | 20/20 | faster |
| `grid-broadcast-above` | load | 0.754 | 0.804 | -2.3% | 11/20 | no change |
| `grid-broadcast-above` | tidy | 12.8 | 12.9 | +1.6% | 10/20 | no change |
| `grid-broadcast-above` | attach | 19.5 | 19.1 | -1.8% | 14/20 | no change |
| `grid-broadcast-above` | build | 85.6 | 57.2 | -33.0% | 20/20 | faster |
| `grid-mask-constraint-all-tiny` | load | 0.739 | 0.742 | +2.1% | 9/20 | no change |
| `grid-mask-constraint-all-tiny` | tidy | 4.4 | 6.01 | +31.1% | 4/20 | slower |
| `grid-mask-constraint-all-tiny` | attach | 3.07 | 3.24 | +8.0% | 7/20 | no change |
| `grid-mask-constraint-all-tiny` | build | 18 | 14.6 | -18.3% | 16/20 | faster |
| `grid-mask-constraint-all-s` | load | 0.863 | 0.761 | -15.9% | 12/20 | no change |
| `grid-mask-constraint-all-s` | tidy | 5.73 | 5.13 | -8.3% | 13/20 | no change |
| `grid-mask-constraint-all-s` | attach | 6.06 | 5.84 | -6.9% | 12/20 | no change |
| `grid-mask-constraint-all-s` | build | 25.1 | 19.2 | -24.2% | 20/20 | faster |
| `grid-mask-constraint-all-below` | load | 0.857 | 0.805 | -6.9% | 13/20 | no change |
| `grid-mask-constraint-all-below` | tidy | 12.4 | 12.8 | -2.1% | 11/20 | no change |
| `grid-mask-constraint-all-below` | attach | 19 | 19.7 | -1.6% | 11/20 | no change |
| `grid-mask-constraint-all-below` | build | 70.2 | 53.7 | -22.1% | 20/20 | faster |
| `grid-mask-constraint-all-above` | load | 0.858 | 0.762 | -7.5% | 13/20 | no change |
| `grid-mask-constraint-all-above` | tidy | 13.7 | 14.1 | +2.2% | 10/20 | no change |
| `grid-mask-constraint-all-above` | attach | 19.3 | 19.1 | -4.3% | 13/20 | no change |
| `grid-mask-constraint-all-above` | build | 67.5 | 53.3 | -23.3% | 20/20 | faster |
| `grid-mask-constraint-half-tiny` | load | 0.721 | 0.713 | -0.3% | 10/20 | no change |
| `grid-mask-constraint-half-tiny` | tidy | 4.52 | 4.96 | +2.3% | 10/20 | no change |
| `grid-mask-constraint-half-tiny` | attach | 2.78 | 2.66 | -8.6% | 11/20 | no change |
| `grid-mask-constraint-half-tiny` | build | 17.4 | 15.4 | -14.0% | 17/20 | faster |
| `grid-mask-constraint-half-s` | load | 0.707 | 0.74 | -3.3% | 11/20 | no change |
| `grid-mask-constraint-half-s` | tidy | 5.23 | 5.33 | -0.1% | 10/20 | no change |
| `grid-mask-constraint-half-s` | attach | 5.83 | 5.38 | -5.4% | 13/20 | no change |
| `grid-mask-constraint-half-s` | build | 26.4 | 20.8 | -23.0% | 20/20 | faster |
| `grid-mask-constraint-half-below` | load | 0.748 | 0.761 | +9.2% | 7/20 | no change |
| `grid-mask-constraint-half-below` | tidy | 13.3 | 12.7 | +1.5% | 10/20 | no change |
| `grid-mask-constraint-half-below` | attach | 18.3 | 18.4 | +0.2% | 10/20 | no change |
| `grid-mask-constraint-half-below` | build | 78.1 | 52.9 | -33.2% | 20/20 | faster |
| `grid-mask-constraint-half-above` | load | 0.793 | 0.828 | -0.9% | 11/20 | no change |
| `grid-mask-constraint-half-above` | tidy | 13 | 13.5 | +1.7% | 8/20 | no change |
| `grid-mask-constraint-half-above` | attach | 19.1 | 19.6 | -1.6% | 11/20 | no change |
| `grid-mask-constraint-half-above` | build | 82 | 49.5 | -40.5% | 20/20 | faster |
| `grid-mask-constraint-sparse-tiny` | load | 0.776 | 0.754 | -3.7% | 11/20 | no change |
| `grid-mask-constraint-sparse-tiny` | tidy | 4.48 | 4.57 | -3.7% | 12/20 | no change |
| `grid-mask-constraint-sparse-tiny` | attach | 2.95 | 3.05 | -2.1% | 12/20 | no change |
| `grid-mask-constraint-sparse-tiny` | build | 11.3 | 9.49 | -12.0% | 17/20 | faster |
| `grid-mask-constraint-sparse-s` | load | 0.799 | 0.77 | -7.3% | 12/20 | no change |
| `grid-mask-constraint-sparse-s` | tidy | 5.87 | 5.77 | -1.4% | 12/20 | no change |
| `grid-mask-constraint-sparse-s` | attach | 5.66 | 5.64 | -3.3% | 11/20 | no change |
| `grid-mask-constraint-sparse-s` | build | 24.2 | 20.3 | -19.9% | 17/20 | faster |
| `grid-mask-constraint-sparse-below` | load | 0.757 | 0.802 | +13.3% | 8/20 | no change |
| `grid-mask-constraint-sparse-below` | tidy | 12.7 | 13.3 | +2.9% | 9/20 | no change |
| `grid-mask-constraint-sparse-below` | attach | 18.1 | 19.1 | +7.2% | 6/20 | no change |
| `grid-mask-constraint-sparse-below` | build | 60.3 | 46.5 | -23.9% | 18/20 | faster |
| `grid-mask-constraint-sparse-above` | load | 0.742 | 0.813 | +6.4% | 8/20 | no change |
| `grid-mask-constraint-sparse-above` | tidy | 13.9 | 12.7 | +0.6% | 10/20 | no change |
| `grid-mask-constraint-sparse-above` | attach | 18.9 | 18.9 | +1.1% | 9/20 | no change |
| `grid-mask-constraint-sparse-above` | build | 62.1 | 45.7 | -26.3% | 20/20 | faster |
| `grid-mask-constraint-relation-tiny` | load | 0.903 | 0.873 | -1.0% | 10/20 | no change |
| `grid-mask-constraint-relation-tiny` | tidy | 6.29 | 6.71 | +8.9% | 6/20 | no change |
| `grid-mask-constraint-relation-tiny` | attach | 3.36 | 3.64 | +1.8% | 10/20 | no change |
| `grid-mask-constraint-relation-tiny` | build | 12.9 | 12 | -9.6% | 15/20 | no change |
| `grid-mask-constraint-relation-s` | load | 0.803 | 0.832 | +2.2% | 9/20 | no change |
| `grid-mask-constraint-relation-s` | tidy | 7.55 | 7.55 | -2.9% | 11/20 | no change |
| `grid-mask-constraint-relation-s` | attach | 7.44 | 7.23 | -4.2% | 12/20 | no change |
| `grid-mask-constraint-relation-s` | build | 27.9 | 22.4 | -21.5% | 20/20 | faster |
| `grid-mask-constraint-relation-below` | load | 0.877 | 0.889 | +8.3% | 8/20 | no change |
| `grid-mask-constraint-relation-below` | tidy | 15.8 | 15.9 | -6.9% | 11/20 | no change |
| `grid-mask-constraint-relation-below` | attach | 22.6 | 21.6 | -3.5% | 12/20 | no change |
| `grid-mask-constraint-relation-below` | build | 77.5 | 54.5 | -29.7% | 19/20 | faster |
| `grid-mask-constraint-relation-above` | load | 0.959 | 0.872 | -2.9% | 12/20 | no change |
| `grid-mask-constraint-relation-above` | tidy | 15.8 | 15.4 | +3.2% | 10/20 | no change |
| `grid-mask-constraint-relation-above` | attach | 22.1 | 23.6 | +3.6% | 6/20 | no change |
| `grid-mask-constraint-relation-above` | build | 80.2 | 57.7 | -29.2% | 20/20 | faster |
| `grid-mask-variable-half-tiny` | load | 0.729 | 0.763 | +5.4% | 9/20 | no change |
| `grid-mask-variable-half-tiny` | tidy | 5.05 | 4.91 | +1.2% | 9/20 | no change |
| `grid-mask-variable-half-tiny` | attach | 3.91 | 3.37 | -14.1% | 13/20 | no change |
| `grid-mask-variable-half-tiny` | build | 19.5 | 18.6 | -5.1% | 13/20 | no change |
| `grid-mask-variable-half-s` | load | 0.729 | 0.86 | +6.7% | 6/20 | no change |
| `grid-mask-variable-half-s` | tidy | 5.73 | 6.32 | +11.7% | 6/20 | no change |
| `grid-mask-variable-half-s` | attach | 7.91 | 7.84 | -1.7% | 11/20 | no change |
| `grid-mask-variable-half-s` | build | 28.9 | 25.7 | -11.8% | 17/20 | no change |
| `grid-mask-variable-half-below` | load | 0.823 | 0.842 | -4.5% | 12/20 | no change |
| `grid-mask-variable-half-below` | tidy | 13.7 | 13.9 | -6.1% | 13/20 | no change |
| `grid-mask-variable-half-below` | attach | 24.8 | 25.9 | +2.0% | 9/20 | no change |
| `grid-mask-variable-half-below` | build | 88.1 | 65.3 | -25.1% | 20/20 | faster |
| `grid-mask-variable-half-above` | load | 0.861 | 0.867 | +4.1% | 9/20 | no change |
| `grid-mask-variable-half-above` | tidy | 15.8 | 15.7 | +5.4% | 9/20 | no change |
| `grid-mask-variable-half-above` | attach | 26.6 | 26.3 | -0.9% | 11/20 | no change |
| `grid-mask-variable-half-above` | build | 100 | 72.6 | -27.6% | 20/20 | faster |
| `grid-mask-variable-presence-tiny` | load | 0.787 | 0.815 | -3.1% | 11/20 | no change |
| `grid-mask-variable-presence-tiny` | tidy | 5.07 | 6.14 | +12.3% | 6/20 | slower |
| `grid-mask-variable-presence-tiny` | attach | 3.4 | 3.84 | +6.8% | 9/20 | no change |
| `grid-mask-variable-presence-tiny` | build | 18.8 | 18 | -3.6% | 12/20 | no change |
| `grid-mask-variable-presence-s` | load | 0.808 | 0.82 | +5.6% | 8/20 | no change |
| `grid-mask-variable-presence-s` | tidy | 6.48 | 6.16 | -2.3% | 11/20 | no change |
| `grid-mask-variable-presence-s` | attach | 6.91 | 7.18 | +3.9% | 9/20 | no change |
| `grid-mask-variable-presence-s` | build | 26.3 | 24 | -7.3% | 17/20 | no change |
| `grid-mask-variable-presence-below` | load | 0.735 | 0.788 | -2.1% | 11/20 | no change |
| `grid-mask-variable-presence-below` | tidy | 13.8 | 14.3 | -2.6% | 12/20 | no change |
| `grid-mask-variable-presence-below` | attach | 22.6 | 20.3 | -7.9% | 12/20 | no change |
| `grid-mask-variable-presence-below` | build | 77.4 | 54.8 | -27.1% | 20/20 | faster |
| `grid-mask-variable-presence-above` | load | 0.736 | 0.88 | -2.3% | 11/20 | no change |
| `grid-mask-variable-presence-above` | tidy | 14.7 | 14.8 | +0.6% | 9/20 | no change |
| `grid-mask-variable-presence-above` | attach | 22.5 | 22.9 | +3.0% | 10/20 | no change |
| `grid-mask-variable-presence-above` | build | 88.1 | 63.4 | -26.4% | 20/20 | faster |
| `grid-mask-both-tiny` | load | 0.746 | 0.8 | +0.9% | 10/20 | no change |
| `grid-mask-both-tiny` | tidy | 4.92 | 4.92 | -0.6% | 11/20 | no change |
| `grid-mask-both-tiny` | attach | 3.6 | 3.97 | -2.5% | 11/20 | no change |
| `grid-mask-both-tiny` | build | 20.6 | 20.4 | -2.1% | 13/20 | no change |
| `grid-mask-both-s` | load | 0.768 | 0.806 | +6.2% | 8/20 | no change |
| `grid-mask-both-s` | tidy | 6.01 | 6.16 | +5.4% | 9/20 | no change |
| `grid-mask-both-s` | attach | 7.73 | 7.52 | -4.0% | 11/20 | no change |
| `grid-mask-both-s` | build | 29.8 | 27 | -6.7% | 17/20 | faster |
| `grid-mask-both-below` | load | 0.871 | 0.774 | -9.6% | 16/20 | no change |
| `grid-mask-both-below` | tidy | 14.1 | 13.2 | -2.9% | 11/20 | no change |
| `grid-mask-both-below` | attach | 24.8 | 24.1 | +3.6% | 8/20 | no change |
| `grid-mask-both-below` | build | 86.6 | 64.1 | -26.5% | 20/20 | faster |
| `grid-mask-both-above` | load | 0.96 | 0.989 | +2.9% | 9/20 | no change |
| `grid-mask-both-above` | tidy | 14.1 | 15.3 | +10.5% | 8/20 | no change |
| `grid-mask-both-above` | attach | 25 | 25.8 | +7.5% | 8/20 | no change |
| `grid-mask-both-above` | build | 97.8 | 69.1 | -28.4% | 20/20 | faster |
| `grid-order-shuffled-tiny` | load | 0.748 | 0.768 | +2.5% | 8/20 | no change |
| `grid-order-shuffled-tiny` | tidy | 4.93 | 5.04 | +0.7% | 8/20 | no change |
| `grid-order-shuffled-tiny` | attach | 2.4 | 2.38 | +6.2% | 9/20 | no change |
| `grid-order-shuffled-tiny` | build | 16.8 | 13.9 | -18.6% | 19/20 | faster |
| `grid-order-shuffled-s` | load | 0.767 | 0.714 | -2.6% | 11/20 | no change |
| `grid-order-shuffled-s` | tidy | 6.11 | 5.48 | -10.2% | 13/20 | no change |
| `grid-order-shuffled-s` | attach | 5.53 | 5.37 | -9.1% | 14/20 | no change |
| `grid-order-shuffled-s` | build | 26.2 | 19.1 | -24.9% | 20/20 | faster |
| `grid-order-shuffled-below` | load | 0.777 | 0.808 | +2.8% | 9/20 | no change |
| `grid-order-shuffled-below` | tidy | 12.8 | 12.8 | -5.5% | 13/20 | no change |
| `grid-order-shuffled-below` | attach | 18.8 | 19.2 | +0.4% | 10/20 | no change |
| `grid-order-shuffled-below` | build | 74.4 | 52.9 | -27.3% | 20/20 | faster |
| `grid-order-shuffled-above` | load | 0.682 | 0.815 | +14.4% | 5/20 | no change |
| `grid-order-shuffled-above` | tidy | 13.2 | 12.7 | -0.3% | 10/20 | no change |
| `grid-order-shuffled-above` | attach | 20.2 | 19.5 | -4.0% | 11/20 | no change |
| `grid-order-shuffled-above` | build | 71.6 | 58.2 | -21.0% | 20/20 | faster |
| `grid-order-reversed-tiny` | load | 0.681 | 0.825 | +14.8% | 2/20 | slower |
| `grid-order-reversed-tiny` | tidy | 4.81 | 5.02 | +3.1% | 8/20 | no change |
| `grid-order-reversed-tiny` | attach | 2.26 | 2.58 | +8.7% | 5/20 | no change |
| `grid-order-reversed-tiny` | build | 18.2 | 13.2 | -26.0% | 18/20 | faster |
| `grid-order-reversed-s` | load | 0.725 | 0.711 | +4.5% | 9/20 | no change |
| `grid-order-reversed-s` | tidy | 5.6 | 5.79 | -4.4% | 12/20 | no change |
| `grid-order-reversed-s` | attach | 5.18 | 5.43 | +2.7% | 9/20 | no change |
| `grid-order-reversed-s` | build | 24.5 | 20.1 | -18.4% | 20/20 | faster |
| `grid-order-reversed-below` | load | 0.756 | 0.754 | +2.3% | 9/20 | no change |
| `grid-order-reversed-below` | tidy | 12.1 | 14 | -2.0% | 11/20 | no change |
| `grid-order-reversed-below` | attach | 17.9 | 16.9 | -4.8% | 13/20 | no change |
| `grid-order-reversed-below` | build | 67.7 | 50.5 | -26.0% | 20/20 | faster |
| `grid-order-reversed-above` | load | 0.77 | 0.721 | -10.0% | 14/20 | no change |
| `grid-order-reversed-above` | tidy | 13.1 | 13 | +0.8% | 9/20 | no change |
| `grid-order-reversed-above` | attach | 17.9 | 18.3 | +2.8% | 9/20 | no change |
| `grid-order-reversed-above` | build | 70.5 | 54 | -23.3% | 20/20 | faster |
| `grid-index-shuffled-tiny` | load | 0.841 | 0.747 | -7.1% | 11/20 | no change |
| `grid-index-shuffled-tiny` | tidy | 5.08 | 5 | +2.1% | 9/20 | no change |
| `grid-index-shuffled-tiny` | attach | 2.56 | 2.53 | +1.7% | 9/20 | no change |
| `grid-index-shuffled-tiny` | build | 17.8 | 14.1 | -19.6% | 16/20 | faster |
| `grid-index-shuffled-s` | load | 0.789 | 0.673 | -5.3% | 15/20 | no change |
| `grid-index-shuffled-s` | tidy | 6.22 | 5.66 | -6.8% | 13/20 | no change |
| `grid-index-shuffled-s` | attach | 5.81 | 5.36 | -7.7% | 13/20 | no change |
| `grid-index-shuffled-s` | build | 28 | 20.8 | -23.7% | 20/20 | faster |
| `grid-index-shuffled-below` | load | 0.775 | 0.716 | -3.8% | 12/20 | no change |
| `grid-index-shuffled-below` | tidy | 13.5 | 12.9 | +0.6% | 10/20 | no change |
| `grid-index-shuffled-below` | attach | 32.8 | 32.6 | -2.7% | 11/20 | no change |
| `grid-index-shuffled-below` | build | 99.3 | 65.7 | -33.6% | 20/20 | faster |
| `grid-index-shuffled-above` | load | 0.701 | 0.685 | +1.1% | 9/20 | no change |
| `grid-index-shuffled-above` | tidy | 12.5 | 13.2 | +8.9% | 8/20 | no change |
| `grid-index-shuffled-above` | attach | 35.1 | 34.7 | +6.3% | 9/20 | no change |
| `grid-index-shuffled-above` | build | 99.3 | 69.8 | -30.6% | 20/20 | faster |
| `grid-labels-str-tiny` | load | 0.787 | 0.756 | -2.9% | 11/20 | no change |
| `grid-labels-str-tiny` | tidy | 4.87 | 4.88 | +4.4% | 7/20 | no change |
| `grid-labels-str-tiny` | attach | 1.93 | 2.04 | +14.6% | 6/20 | no change |
| `grid-labels-str-tiny` | build | 16.5 | 13.2 | -18.1% | 20/20 | faster |
| `grid-labels-str-s` | load | 0.758 | 0.72 | +0.1% | 10/20 | no change |
| `grid-labels-str-s` | tidy | 5.36 | 5.9 | +7.1% | 6/20 | no change |
| `grid-labels-str-s` | attach | 6.56 | 5.92 | -5.9% | 13/20 | no change |
| `grid-labels-str-s` | build | 23.8 | 19.5 | -19.7% | 20/20 | faster |
| `grid-labels-str-below` | load | 0.743 | 0.718 | +5.5% | 8/20 | no change |
| `grid-labels-str-below` | tidy | 14.7 | 14.7 | +3.5% | 9/20 | no change |
| `grid-labels-str-below` | attach | 40.3 | 39.2 | -5.8% | 13/20 | no change |
| `grid-labels-str-below` | build | 69 | 51.7 | -23.8% | 20/20 | faster |
| `grid-labels-str-above` | load | 0.786 | 0.733 | -3.8% | 11/20 | no change |
| `grid-labels-str-above` | tidy | 14.8 | 15.7 | +9.7% | 9/20 | no change |
| `grid-labels-str-above` | attach | 43.7 | 44.3 | -4.4% | 11/20 | no change |
| `grid-labels-str-above` | build | 67.3 | 50.2 | -26.7% | 20/20 | faster |
| `grid-bounds-none-tiny` | load | 0.661 | 0.73 | +5.0% | 8/20 | no change |
| `grid-bounds-none-tiny` | tidy | 4.15 | 4.03 | -4.2% | 11/20 | no change |
| `grid-bounds-none-tiny` | attach | 1.5 | 1.71 | +7.9% | 8/20 | no change |
| `grid-bounds-none-tiny` | build | 14.1 | 12.1 | -14.4% | 16/20 | faster |
| `grid-bounds-none-s` | load | 0.726 | 0.651 | -6.7% | 14/20 | no change |
| `grid-bounds-none-s` | tidy | 4.88 | 5.24 | -0.9% | 10/20 | no change |
| `grid-bounds-none-s` | attach | 3.64 | 3.73 | -1.0% | 10/20 | no change |
| `grid-bounds-none-s` | build | 21.2 | 17.8 | -17.1% | 17/20 | faster |
| `grid-bounds-none-below` | load | 0.702 | 0.679 | +3.1% | 9/20 | no change |
| `grid-bounds-none-below` | tidy | 12.3 | 12.2 | +0.2% | 10/20 | no change |
| `grid-bounds-none-below` | attach | 12.2 | 12.3 | +3.9% | 9/20 | no change |
| `grid-bounds-none-below` | build | 65.6 | 49.1 | -24.6% | 20/20 | faster |
| `grid-bounds-none-above` | load | 0.692 | 0.752 | +2.3% | 8/20 | no change |
| `grid-bounds-none-above` | tidy | 12.1 | 12.2 | -2.9% | 10/20 | no change |
| `grid-bounds-none-above` | attach | 13 | 13 | -0.5% | 11/20 | no change |
| `grid-bounds-none-above` | build | 60.4 | 47.2 | -22.3% | 18/20 | faster |
| `grid-bounds-scalar-tiny` | load | 0.714 | 0.733 | +5.1% | 9/20 | no change |
| `grid-bounds-scalar-tiny` | tidy | 4.44 | 4.22 | -5.9% | 14/20 | no change |
| `grid-bounds-scalar-tiny` | attach | 1.58 | 1.66 | +1.1% | 10/20 | no change |
| `grid-bounds-scalar-tiny` | build | 15.1 | 13.3 | -14.3% | 15/20 | no change |
| `grid-bounds-scalar-s` | load | 0.742 | 0.783 | +2.0% | 10/20 | no change |
| `grid-bounds-scalar-s` | tidy | 4.92 | 5.3 | +8.4% | 8/20 | no change |
| `grid-bounds-scalar-s` | attach | 3.51 | 3.53 | +0.1% | 10/20 | no change |
| `grid-bounds-scalar-s` | build | 22.1 | 17.3 | -20.6% | 18/20 | faster |
| `grid-bounds-scalar-below` | load | 0.676 | 0.675 | -5.1% | 11/20 | no change |
| `grid-bounds-scalar-below` | tidy | 11.9 | 11.8 | +2.5% | 7/20 | no change |
| `grid-bounds-scalar-below` | attach | 12.5 | 12 | -0.1% | 10/20 | no change |
| `grid-bounds-scalar-below` | build | 62.2 | 47.6 | -21.7% | 20/20 | faster |
| `grid-bounds-scalar-above` | load | 0.663 | 0.67 | -3.7% | 12/20 | no change |
| `grid-bounds-scalar-above` | tidy | 12 | 11.6 | -1.7% | 11/20 | no change |
| `grid-bounds-scalar-above` | attach | 12.8 | 12.4 | -2.6% | 11/20 | no change |
| `grid-bounds-scalar-above` | build | 61.5 | 47.7 | -22.6% | 20/20 | faster |
| `grid-bounds-first-tiny` | load | 0.704 | 0.713 | +7.3% | 7/20 | no change |
| `grid-bounds-first-tiny` | tidy | 4.31 | 4.7 | +9.6% | 8/20 | no change |
| `grid-bounds-first-tiny` | attach | 2.05 | 2.03 | +12.0% | 6/20 | no change |
| `grid-bounds-first-tiny` | build | 16.2 | 13.5 | -14.3% | 19/20 | faster |
| `grid-bounds-first-s` | load | 0.689 | 0.725 | +7.0% | 7/20 | no change |
| `grid-bounds-first-s` | tidy | 5.47 | 5.87 | +4.5% | 8/20 | no change |
| `grid-bounds-first-s` | attach | 4.69 | 4.47 | -1.6% | 11/20 | no change |
| `grid-bounds-first-s` | build | 24.9 | 18.7 | -26.6% | 20/20 | faster |
| `grid-bounds-first-below` | load | 0.67 | 0.855 | +23.9% | 6/20 | slower |
| `grid-bounds-first-below` | tidy | 13.1 | 11.9 | -6.1% | 13/20 | no change |
| `grid-bounds-first-below` | attach | 14.3 | 13.4 | -2.2% | 11/20 | no change |
| `grid-bounds-first-below` | build | 72.4 | 55.5 | -25.7% | 20/20 | faster |
| `grid-bounds-first-above` | load | 0.684 | 0.692 | +3.1% | 9/20 | no change |
| `grid-bounds-first-above` | tidy | 12.6 | 12 | +7.7% | 9/20 | no change |
| `grid-bounds-first-above` | attach | 14 | 14.7 | -0.5% | 11/20 | no change |
| `grid-bounds-first-above` | build | 73.4 | 55.3 | -23.5% | 19/20 | faster |
| `grid-shift-tiny` | load | 1.01 | 1.01 | -1.3% | 10/20 | no change |
| `grid-shift-tiny` | tidy | 4.94 | 4.72 | -2.4% | 10/20 | no change |
| `grid-shift-tiny` | attach | 2.35 | 2.36 | +2.8% | 10/20 | no change |
| `grid-shift-tiny` | build | 18 | 15.5 | -15.4% | 18/20 | faster |
| `grid-shift-s` | load | 0.738 | 0.762 | +4.2% | 6/20 | no change |
| `grid-shift-s` | tidy | 5.24 | 5.5 | +2.0% | 6/20 | no change |
| `grid-shift-s` | attach | 5.1 | 5.05 | +3.2% | 8/20 | no change |
| `grid-shift-s` | build | 27.5 | 21.8 | -18.1% | 20/20 | faster |
| `grid-shift-below` | load | 0.784 | 0.78 | +1.1% | 10/20 | no change |
| `grid-shift-below` | tidy | 13 | 13 | +7.3% | 8/20 | no change |
| `grid-shift-below` | attach | 17.9 | 17.1 | -2.7% | 12/20 | no change |
| `grid-shift-below` | build | 85.5 | 68.9 | -19.7% | 20/20 | faster |
| `grid-shift-above` | load | 0.871 | 0.889 | +0.7% | 9/20 | no change |
| `grid-shift-above` | tidy | 13.3 | 13.9 | -0.2% | 10/20 | no change |
| `grid-shift-above` | attach | 19 | 18.2 | -4.3% | 14/20 | no change |
| `grid-shift-above` | build | 86.7 | 73.1 | -17.6% | 20/20 | faster |
| `grid-quadratic-tiny` | load | 0.716 | 0.83 | +11.3% | 7/20 | no change |
| `grid-quadratic-tiny` | tidy | 4.53 | 4.92 | +5.0% | 9/20 | no change |
| `grid-quadratic-tiny` | attach | 2.45 | 2.19 | -15.8% | 13/20 | no change |
| `grid-quadratic-tiny` | build | 23.5 | 16.8 | -27.0% | 19/20 | faster |
| `grid-quadratic-s` | load | 0.89 | 0.885 | -3.3% | 12/20 | no change |
| `grid-quadratic-s` | tidy | 5.6 | 6.11 | +3.3% | 8/20 | no change |
| `grid-quadratic-s` | attach | 5.71 | 5.42 | -7.8% | 13/20 | no change |
| `grid-quadratic-s` | build | 33.4 | 24.4 | -28.9% | 19/20 | faster |
| `grid-quadratic-below` | load | 0.842 | 0.883 | +2.7% | 8/20 | no change |
| `grid-quadratic-below` | tidy | 13.1 | 13.1 | +4.6% | 7/20 | no change |
| `grid-quadratic-below` | attach | 17.6 | 17.5 | +1.0% | 10/20 | no change |
| `grid-quadratic-below` | build | 93.8 | 66 | -28.2% | 20/20 | faster |
| `grid-quadratic-above` | load | 0.815 | 0.763 | -8.4% | 12/20 | no change |
| `grid-quadratic-above` | tidy | 13 | 12.7 | -6.4% | 11/20 | no change |
| `grid-quadratic-above` | attach | 19 | 18.3 | -9.4% | 12/20 | no change |
| `grid-quadratic-above` | build | 97.9 | 82.8 | -15.1% | 18/20 | faster |
| `grid-domain-binary-tiny` | load | 0.711 | 0.665 | -9.9% | 11/20 | no change |
| `grid-domain-binary-tiny` | tidy | 4.63 | 4.74 | +4.6% | 9/20 | no change |
| `grid-domain-binary-tiny` | attach | 2.21 | 2.28 | +11.5% | 7/20 | no change |
| `grid-domain-binary-tiny` | build | 16.4 | 14.8 | -8.2% | 15/20 | faster |
| `grid-domain-binary-s` | load | 0.64 | 0.706 | +9.9% | 7/20 | no change |
| `grid-domain-binary-s` | tidy | 4.94 | 5.77 | +9.6% | 6/20 | no change |
| `grid-domain-binary-s` | attach | 5.3 | 5.36 | +6.9% | 7/20 | no change |
| `grid-domain-binary-s` | build | 24.4 | 20 | -19.8% | 20/20 | faster |
| `grid-domain-binary-below` | load | 0.711 | 0.783 | +3.4% | 7/20 | no change |
| `grid-domain-binary-below` | tidy | 13 | 13.2 | -2.9% | 11/20 | no change |
| `grid-domain-binary-below` | attach | 17.7 | 17.1 | -0.7% | 11/20 | no change |
| `grid-domain-binary-below` | build | 67.3 | 51.5 | -23.4% | 20/20 | faster |
| `grid-domain-binary-above` | load | 0.864 | 0.854 | +3.2% | 8/20 | no change |
| `grid-domain-binary-above` | tidy | 13.2 | 13.4 | +4.5% | 8/20 | no change |
| `grid-domain-binary-above` | attach | 19.4 | 19.8 | +2.1% | 10/20 | no change |
| `grid-domain-binary-above` | build | 65.2 | 53.5 | -17.4% | 19/20 | faster |
| `grid-domain-integer-tiny` | load | 0.694 | 0.699 | -0.7% | 11/20 | no change |
| `grid-domain-integer-tiny` | tidy | 4.49 | 4.88 | +5.8% | 7/20 | no change |
| `grid-domain-integer-tiny` | attach | 2.04 | 2.39 | +15.1% | 6/20 | no change |
| `grid-domain-integer-tiny` | build | 17.1 | 14.3 | -15.8% | 19/20 | faster |
| `grid-domain-integer-s` | load | 0.705 | 0.666 | +0.6% | 10/20 | no change |
| `grid-domain-integer-s` | tidy | 5.28 | 5.34 | -4.2% | 13/20 | no change |
| `grid-domain-integer-s` | attach | 5.3 | 5.1 | +2.6% | 9/20 | no change |
| `grid-domain-integer-s` | build | 24.4 | 19.1 | -23.9% | 20/20 | faster |
| `grid-domain-integer-below` | load | 0.797 | 0.693 | -4.8% | 12/20 | no change |
| `grid-domain-integer-below` | tidy | 13.2 | 13.4 | -4.2% | 11/20 | no change |
| `grid-domain-integer-below` | attach | 19.2 | 18 | -7.4% | 11/20 | no change |
| `grid-domain-integer-below` | build | 73.5 | 55.7 | -24.6% | 20/20 | faster |
| `grid-domain-integer-above` | load | 0.744 | 0.787 | +7.3% | 9/20 | no change |
| `grid-domain-integer-above` | tidy | 13.1 | 13.8 | +1.1% | 9/20 | no change |
| `grid-domain-integer-above` | attach | 18.2 | 19 | +0.1% | 10/20 | no change |
| `grid-domain-integer-above` | build | 68.6 | 53.2 | -22.4% | 20/20 | faster |
| `grid-grouped-tiny` | load | 0.926 | 0.922 | +2.1% | 9/20 | no change |
| `grid-grouped-tiny` | tidy | 6.24 | 6.46 | -0.5% | 11/20 | no change |
| `grid-grouped-tiny` | attach | 3.48 | 3.37 | -6.2% | 12/20 | no change |
| `grid-grouped-tiny` | build | 22.5 | 16.5 | -29.8% | 19/20 | faster |
| `grid-grouped-s` | load | 0.95 | 0.913 | +3.6% | 9/20 | no change |
| `grid-grouped-s` | tidy | 7.84 | 7.31 | -2.9% | 11/20 | no change |
| `grid-grouped-s` | attach | 7.67 | 7.37 | -9.4% | 12/20 | no change |
| `grid-grouped-s` | build | 32.3 | 23.2 | -27.5% | 19/20 | faster |
| `grid-grouped-below` | load | 0.945 | 1.12 | +5.0% | 10/20 | no change |
| `grid-grouped-below` | tidy | 16.6 | 15.3 | -1.9% | 11/20 | no change |
| `grid-grouped-below` | attach | 24 | 22.4 | -7.4% | 13/20 | no change |
| `grid-grouped-below` | build | 88.8 | 61.8 | -29.7% | 20/20 | faster |
| `grid-grouped-above` | load | 0.898 | 1.2 | +14.1% | 5/20 | no change |
| `grid-grouped-above` | tidy | 16.3 | 15.6 | -1.1% | 10/20 | no change |
| `grid-grouped-above` | attach | 22.5 | 23.4 | +5.6% | 9/20 | no change |
| `grid-grouped-above` | build | 86.9 | 68 | -21.0% | 20/20 | faster |
| `grid-aggregate-tiny` | load | 0.729 | 0.72 | +2.1% | 9/20 | no change |
| `grid-aggregate-tiny` | tidy | 4.64 | 4.09 | -3.6% | 12/20 | no change |
| `grid-aggregate-tiny` | attach | 2.26 | 2.08 | -6.7% | 14/20 | no change |
| `grid-aggregate-tiny` | build | 19.6 | 15.5 | -17.9% | 19/20 | faster |
| `grid-aggregate-s` | load | 0.839 | 0.832 | -2.1% | 11/20 | no change |
| `grid-aggregate-s` | tidy | 5.62 | 5.82 | -0.3% | 10/20 | no change |
| `grid-aggregate-s` | attach | 5.13 | 4.95 | -5.8% | 13/20 | no change |
| `grid-aggregate-s` | build | 27.2 | 20.1 | -27.6% | 20/20 | faster |
| `grid-aggregate-below` | load | 0.792 | 0.776 | -3.4% | 11/20 | no change |
| `grid-aggregate-below` | tidy | 12.3 | 12.9 | -1.1% | 11/20 | no change |
| `grid-aggregate-below` | attach | 16.4 | 17.8 | -0.3% | 10/20 | no change |
| `grid-aggregate-below` | build | 76 | 56.3 | -24.0% | 20/20 | faster |
| `grid-aggregate-above` | load | 0.881 | 0.766 | -11.0% | 13/20 | no change |
| `grid-aggregate-above` | tidy | 12.3 | 13.5 | +1.5% | 9/20 | no change |
| `grid-aggregate-above` | attach | 18.7 | 18.1 | -9.7% | 12/20 | no change |
| `grid-aggregate-above` | build | 81 | 57.3 | -29.9% | 19/20 | faster |
| `grid-domain-binary-gated-tiny` | load | 0.71 | 0.694 | +3.3% | 9/20 | no change |
| `grid-domain-binary-gated-tiny` | tidy | 4.28 | 4.29 | -0.6% | 10/20 | no change |
| `grid-domain-binary-gated-tiny` | attach | 2.01 | 2.18 | +3.9% | 10/20 | no change |
| `grid-domain-binary-gated-tiny` | build | 21.5 | 15.6 | -25.8% | 20/20 | faster |
| `grid-domain-binary-gated-s` | load | 0.818 | 0.688 | -1.6% | 10/20 | no change |
| `grid-domain-binary-gated-s` | tidy | 5.33 | 5.41 | +4.3% | 9/20 | no change |
| `grid-domain-binary-gated-s` | attach | 5.21 | 4.91 | -5.3% | 12/20 | no change |
| `grid-domain-binary-gated-s` | build | 32 | 21.9 | -32.0% | 19/20 | faster |
| `grid-domain-binary-gated-below` | load | 0.713 | 0.897 | +12.8% | 7/20 | no change |
| `grid-domain-binary-gated-below` | tidy | 12.4 | 12.7 | +0.8% | 9/20 | no change |
| `grid-domain-binary-gated-below` | attach | 16.9 | 17.5 | +3.9% | 9/20 | no change |
| `grid-domain-binary-gated-below` | build | 94.7 | 61.4 | -34.1% | 20/20 | faster |
| `grid-domain-binary-gated-above` | load | 0.927 | 0.728 | -9.4% | 12/20 | no change |
| `grid-domain-binary-gated-above` | tidy | 12.5 | 13.8 | +5.9% | 10/20 | no change |
| `grid-domain-binary-gated-above` | attach | 18.1 | 19.5 | +2.7% | 9/20 | no change |
| `grid-domain-binary-gated-above` | build | 91.7 | 67.9 | -29.3% | 20/20 | faster |
| `grid-milp-tiny` | load | 1.25 | 0.968 | -21.0% | 14/20 | no change |
| `grid-milp-tiny` | tidy | 9.67 | 9.13 | -4.8% | 13/20 | no change |
| `grid-milp-tiny` | attach | 5.36 | 4.95 | -4.1% | 12/20 | no change |
| `grid-milp-tiny` | build | 25.2 | 20.2 | -16.8% | 20/20 | faster |
| `grid-milp-s` | load | 1 | 1.07 | +3.3% | 7/20 | no change |
| `grid-milp-s` | tidy | 9.57 | 9.72 | -8.9% | 12/20 | no change |
| `grid-milp-s` | attach | 9.16 | 8.78 | -2.3% | 11/20 | no change |
| `grid-milp-s` | build | 45.4 | 26 | -40.6% | 20/20 | faster |
| `grid-milp-below` | load | 1.24 | 1.36 | +4.1% | 7/20 | no change |
| `grid-milp-below` | tidy | 17.4 | 17 | -2.5% | 13/20 | no change |
| `grid-milp-below` | attach | 26.6 | 27.2 | +5.8% | 6/20 | no change |
| `grid-milp-below` | build | 127 | 87.4 | -30.7% | 20/20 | faster |
| `grid-milp-above` | load | 1.3 | 1.22 | -13.3% | 12/20 | no change |
| `grid-milp-above` | tidy | 15.9 | 17.1 | +1.0% | 10/20 | no change |
| `grid-milp-above` | attach | 27.2 | 27.8 | -1.6% | 11/20 | no change |
| `grid-milp-above` | build | 131 | 90.6 | -32.2% | 20/20 | faster |
| `grid-worst-tiny` | load | 1.38 | 1.5 | +0.9% | 10/20 | no change |
| `grid-worst-tiny` | tidy | 7.65 | 8.28 | +0.3% | 10/20 | no change |
| `grid-worst-tiny` | attach | 4.54 | 4.67 | +0.4% | 9/20 | no change |
| `grid-worst-tiny` | build | 55.3 | 36.4 | -34.4% | 20/20 | faster |
| `grid-worst-s` | load | 1.35 | 1.55 | +1.8% | 9/20 | no change |
| `grid-worst-s` | tidy | 7.68 | 8.43 | +4.1% | 8/20 | no change |
| `grid-worst-s` | attach | 7.46 | 7.54 | +8.3% | 9/20 | no change |
| `grid-worst-s` | build | 68.9 | 44.9 | -33.0% | 20/20 | faster |
| `grid-worst-below` | load | 1.68 | 1.62 | -5.7% | 14/20 | no change |
| `grid-worst-below` | tidy | 12.2 | 11 | -7.1% | 13/20 | no change |
| `grid-worst-below` | attach | 22.1 | 21.1 | -2.2% | 10/20 | no change |
| `grid-worst-below` | build | 129 | 86.9 | -34.1% | 20/20 | faster |
| `grid-worst-above` | load | 1.6 | 1.57 | +1.6% | 8/20 | no change |
| `grid-worst-above` | tidy | 12.7 | 12.7 | -0.7% | 12/20 | no change |
| `grid-worst-above` | attach | 22.1 | 22.3 | +4.4% | 8/20 | no change |
| `grid-worst-above` | build | 173 | 150 | -14.4% | 19/20 | faster |
| `case-dispatch-s` | load | 1.16 | 1.15 | -3.2% | 14/20 | no change |
| `case-dispatch-s` | tidy | 4.48 | 4.63 | -3.1% | 14/20 | no change |
| `case-dispatch-s` | attach | 1.95 | 1.94 | +9.3% | 9/20 | no change |
| `case-dispatch-s` | build | 21.3 | 16 | -23.1% | 20/20 | faster |
| `case-nodal-s` | load | 1.35 | 1.25 | -6.0% | 14/20 | no change |
| `case-nodal-s` | tidy | 5.6 | 5.96 | +8.3% | 9/20 | no change |
| `case-nodal-s` | attach | 3.6 | 3.58 | +2.1% | 9/20 | no change |
| `case-nodal-s` | build | 22.2 | 18.6 | -16.5% | 19/20 | faster |
| `case-transport-s` | load | 1.96 | 1.75 | -7.5% | 12/20 | no change |
| `case-transport-s` | tidy | 10.6 | 9.57 | -12.3% | 13/20 | no change |
| `case-transport-s` | attach | 7.75 | 7.37 | -3.3% | 12/20 | no change |
| `case-transport-s` | build | 35.6 | 30 | -15.0% | 20/20 | faster |
| `case-storage-s` | load | 1.63 | 1.47 | -4.6% | 15/20 | no change |
| `case-storage-s` | tidy | 6.85 | 7.11 | +5.2% | 7/20 | no change |
| `case-storage-s` | attach | 1.91 | 1.75 | +1.7% | 8/20 | no change |
| `case-storage-s` | build | 46.8 | 31.9 | -36.4% | 20/20 | faster |
| `case-fleet-s` | load | 2.36 | 2.62 | -1.8% | 10/20 | no change |
| `case-fleet-s` | tidy | 4.82 | 4.61 | +0.4% | 10/20 | no change |
| `case-fleet-s` | attach | 1.43 | 1.35 | -5.3% | 11/20 | no change |
| `case-fleet-s` | build | 94.7 | 38.8 | -60.2% | 20/20 | faster |
| `case-profiled-s` | load | 1.22 | 1.18 | -3.9% | 10/20 | no change |
| `case-profiled-s` | tidy | 14.4 | 12.9 | -16.2% | 14/20 | no change |
| `case-profiled-s` | attach | 9.93 | 9.31 | -5.5% | 16/20 | no change |
| `case-profiled-s` | build | 25.7 | 21.1 | -17.4% | 20/20 | faster |
| `port-dispatch` | load | 0.045 | 0.0394 | -9.3% | 14/20 | no change |
| `port-dispatch` | tidy | 1.83 | 1.58 | -10.4% | 12/20 | no change |
| `port-dispatch` | attach | 1.63 | 1.45 | -8.8% | 12/20 | no change |
| `port-dispatch` | build | 11.9 | 10.4 | -12.8% | 18/20 | faster |
| `port-facility_location` | load | 0.0424 | 0.0414 | -7.9% | 14/20 | no change |
| `port-facility_location` | tidy | 1.72 | 1.85 | -0.4% | 10/20 | no change |
| `port-facility_location` | attach | 1.05 | 1.06 | -3.2% | 11/20 | no change |
| `port-facility_location` | build | 17.7 | 13.7 | -23.6% | 20/20 | faster |
| `port-genx_piecewise_fuel` | load | 0.095 | 0.0876 | -7.5% | 13/20 | no change |
| `port-genx_piecewise_fuel` | tidy | 8.23 | 6.99 | -16.3% | 14/20 | no change |
| `port-genx_piecewise_fuel` | attach | 11.5 | 10.7 | -2.2% | 11/20 | no change |
| `port-genx_piecewise_fuel` | build | 136 | 89.1 | -35.3% | 19/20 | faster |
| `port-monthly_budget` | load | 0.0524 | 0.052 | -13.2% | 13/20 | no change |
| `port-monthly_budget` | tidy | 3.71 | 3.61 | -2.8% | 12/20 | no change |
| `port-monthly_budget` | attach | 3.46 | 3.12 | -4.1% | 10/20 | no change |
| `port-monthly_budget` | build | 17.7 | 15.1 | -20.0% | 19/20 | faster |
| `port-multi_period` | load | 0.0527 | 0.0461 | -8.1% | 13/20 | no change |
| `port-multi_period` | tidy | 3.2 | 3.25 | -1.7% | 10/20 | no change |
| `port-multi_period` | attach | 3.41 | 3.68 | +13.9% | 7/20 | no change |
| `port-multi_period` | build | 18.3 | 14.8 | -17.0% | 17/20 | faster |
| `port-osemosys_utopia` | load | 0.0797 | 0.0796 | -2.3% | 14/20 | no change |
| `port-osemosys_utopia` | tidy | 6.86 | 7.61 | +1.3% | 9/20 | no change |
| `port-osemosys_utopia` | attach | 17.6 | 17.5 | +4.7% | 9/20 | no change |
| `port-osemosys_utopia` | build | 70.8 | 47.3 | -33.8% | 20/20 | faster |
| `port-piecewise` | load | 0.0555 | 0.0549 | +1.3% | 10/20 | no change |
| `port-piecewise` | tidy | 2.77 | 2.46 | -6.5% | 11/20 | no change |
| `port-piecewise` | attach | 60.4 | 63.6 | -0.5% | 10/20 | no change |
| `port-piecewise` | build | 30.7 | 20.3 | -30.8% | 20/20 | faster |
| `port-piecewise_conversion` | load | 0.0628 | 0.0598 | -2.2% | 11/20 | no change |
| `port-piecewise_conversion` | tidy | 4.02 | 4.29 | +12.4% | 7/20 | no change |
| `port-piecewise_conversion` | attach | 5.02 | 5.83 | +3.4% | 9/20 | no change |
| `port-piecewise_conversion` | build | 53.1 | 31.7 | -40.9% | 20/20 | faster |
| `port-piecewise_lp` | load | 0.0629 | 0.0541 | -11.4% | 12/20 | no change |
| `port-piecewise_lp` | tidy | 2.74 | 2.42 | -15.8% | 14/20 | no change |
| `port-piecewise_lp` | attach | 52.2 | 50.4 | -4.9% | 13/20 | no change |
| `port-piecewise_lp` | build | 45 | 34 | -21.3% | 20/20 | faster |
| `port-piecewise_ragged` | load | 0.0569 | 0.0562 | +2.1% | 10/20 | no change |
| `port-piecewise_ragged` | tidy | 2.51 | 2.46 | -14.1% | 12/20 | no change |
| `port-piecewise_ragged` | attach | 78 | 78 | -2.4% | 12/20 | no change |
| `port-piecewise_ragged` | build | 36.3 | 28 | -28.5% | 20/20 | faster |
| `port-pypsa_ac_dc` | load | 0.107 | 0.0795 | -8.6% | 13/20 | no change |
| `port-pypsa_ac_dc` | tidy | 9.36 | 9.05 | +2.0% | 9/20 | no change |
| `port-pypsa_ac_dc` | attach | 12.3 | 12.2 | +9.0% | 7/20 | no change |
| `port-pypsa_ac_dc` | build | 64.4 | 36.8 | -38.9% | 20/20 | faster |
| `port-pypsa_committable_extendable` | load | 0.0539 | 0.0572 | +3.1% | 8/20 | no change |
| `port-pypsa_committable_extendable` | tidy | 2.54 | 2.5 | +3.9% | 9/20 | no change |
| `port-pypsa_committable_extendable` | attach | 2.11 | 2.23 | +3.2% | 9/20 | no change |
| `port-pypsa_committable_extendable` | build | 37.2 | 27.2 | -26.5% | 20/20 | faster |
| `port-pypsa_cvar` | load | 0.0582 | 0.0537 | -13.5% | 15/20 | no change |
| `port-pypsa_cvar` | tidy | 3.33 | 3.44 | +0.9% | 10/20 | no change |
| `port-pypsa_cvar` | attach | 1.9 | 1.62 | -12.6% | 11/20 | no change |
| `port-pypsa_cvar` | build | 36.1 | 22.8 | -38.2% | 20/20 | faster |
| `port-pypsa_cyclic_storage` | load | 0.0818 | 0.0888 | +4.2% | 7/20 | no change |
| `port-pypsa_cyclic_storage` | tidy | 6.6 | 6.47 | -5.0% | 11/20 | no change |
| `port-pypsa_cyclic_storage` | attach | 8.5 | 8.29 | -4.1% | 12/20 | no change |
| `port-pypsa_cyclic_storage` | build | 56.3 | 35.9 | -35.5% | 19/20 | faster |
| `port-pypsa_energy_sum` | load | 0.0515 | 0.0479 | -0.6% | 10/20 | no change |
| `port-pypsa_energy_sum` | tidy | 3.36 | 3.65 | +6.2% | 9/20 | no change |
| `port-pypsa_energy_sum` | attach | 3.83 | 4.66 | +16.0% | 5/20 | no change |
| `port-pypsa_energy_sum` | build | 29.2 | 19.5 | -34.4% | 20/20 | faster |
| `port-pypsa_fixed` | load | 0.0538 | 0.052 | -5.0% | 11/20 | no change |
| `port-pypsa_fixed` | tidy | 3.43 | 3.59 | +3.8% | 9/20 | no change |
| `port-pypsa_fixed` | attach | 5.03 | 4.88 | +3.0% | 9/20 | no change |
| `port-pypsa_fixed` | build | 38 | 23.4 | -39.0% | 20/20 | faster |
| `port-pypsa_global_limits` | load | 0.0718 | 0.0752 | -0.4% | 10/20 | no change |
| `port-pypsa_global_limits` | tidy | 7.11 | 6.42 | -5.2% | 12/20 | no change |
| `port-pypsa_global_limits` | attach | 9.57 | 8.47 | -11.0% | 14/20 | no change |
| `port-pypsa_global_limits` | build | 58.3 | 35.2 | -43.7% | 20/20 | faster |
| `port-pypsa_growth_limit` | load | 0.0707 | 0.0684 | -8.1% | 11/20 | no change |
| `port-pypsa_growth_limit` | tidy | 5.86 | 5.64 | -1.3% | 10/20 | no change |
| `port-pypsa_growth_limit` | attach | 7.89 | 7.61 | -0.4% | 10/20 | no change |
| `port-pypsa_growth_limit` | build | 30.3 | 23.3 | -19.2% | 20/20 | faster |
| `port-pypsa_kvl` | load | 0.0642 | 0.0644 | +5.4% | 7/20 | no change |
| `port-pypsa_kvl` | tidy | 6.11 | 5.15 | -9.7% | 12/20 | no change |
| `port-pypsa_kvl` | attach | 7.22 | 6.97 | -0.7% | 10/20 | no change |
| `port-pypsa_kvl` | build | 24.6 | 16.2 | -31.5% | 20/20 | faster |
| `port-pypsa_linearized_uc` | load | 0.0613 | 0.056 | -7.1% | 12/20 | no change |
| `port-pypsa_linearized_uc` | tidy | 2.2 | 2.3 | -1.4% | 10/20 | no change |
| `port-pypsa_linearized_uc` | attach | 1.47 | 1.54 | -4.0% | 11/20 | no change |
| `port-pypsa_linearized_uc` | build | 45.6 | 28.3 | -38.8% | 20/20 | faster |
| `port-pypsa_link_delay` | load | 0.0646 | 0.0573 | -9.5% | 12/20 | no change |
| `port-pypsa_link_delay` | tidy | 5.05 | 4.25 | -13.1% | 15/20 | no change |
| `port-pypsa_link_delay` | attach | 6.34 | 6.24 | +5.6% | 8/20 | no change |
| `port-pypsa_link_delay` | build | 17.8 | 15.3 | -15.9% | 20/20 | faster |
| `port-pypsa_losses` | load | 0.0684 | 0.0719 | -2.0% | 11/20 | no change |
| `port-pypsa_losses` | tidy | 5.59 | 6.44 | +2.9% | 9/20 | no change |
| `port-pypsa_losses` | attach | 8.87 | 8.28 | +1.7% | 9/20 | no change |
| `port-pypsa_losses` | build | 57.8 | 39.1 | -35.2% | 20/20 | faster |
| `port-pypsa_min_up_down` | load | 0.0626 | 0.0634 | +1.1% | 9/20 | no change |
| `port-pypsa_min_up_down` | tidy | 2.65 | 2.94 | +4.6% | 6/20 | no change |
| `port-pypsa_min_up_down` | attach | 1.84 | 1.96 | +7.7% | 7/20 | no change |
| `port-pypsa_min_up_down` | build | 63.1 | 40.5 | -35.4% | 20/20 | faster |
| `port-pypsa_mixed_cycling` | load | 0.0704 | 0.0739 | -2.3% | 10/20 | no change |
| `port-pypsa_mixed_cycling` | tidy | 4.49 | 4.37 | +1.3% | 9/20 | no change |
| `port-pypsa_mixed_cycling` | attach | 5.61 | 5.67 | +3.3% | 8/20 | no change |
| `port-pypsa_mixed_cycling` | build | 46.9 | 34.7 | -27.9% | 19/20 | faster |
| `port-pypsa_modular` | load | 0.0588 | 0.0523 | -16.0% | 15/20 | faster |
| `port-pypsa_modular` | tidy | 3.62 | 3.59 | -0.0% | 10/20 | no change |
| `port-pypsa_modular` | attach | 3.37 | 3.32 | -6.3% | 13/20 | no change |
| `port-pypsa_modular` | build | 28 | 18.6 | -32.5% | 20/20 | faster |
| `port-pypsa_multi_period` | load | 0.0573 | 0.0556 | +1.6% | 10/20 | no change |
| `port-pypsa_multi_period` | tidy | 3.74 | 3.16 | -14.2% | 14/20 | no change |
| `port-pypsa_multi_period` | attach | 4.02 | 3.59 | -7.1% | 11/20 | no change |
| `port-pypsa_multi_period` | build | 22.2 | 18.4 | -15.6% | 18/20 | faster |
| `port-pypsa_multilink` | load | 0.0463 | 0.0498 | +8.6% | 8/20 | no change |
| `port-pypsa_multilink` | tidy | 3.37 | 3.01 | -11.9% | 13/20 | no change |
| `port-pypsa_multilink` | attach | 2.85 | 2.83 | -4.5% | 11/20 | no change |
| `port-pypsa_multilink` | build | 15 | 13 | -16.9% | 17/20 | faster |
| `port-pypsa_ramp` | load | 0.0713 | 0.0741 | +5.7% | 9/20 | no change |
| `port-pypsa_ramp` | tidy | 5.17 | 5.02 | -0.9% | 10/20 | no change |
| `port-pypsa_ramp` | attach | 6.43 | 6.42 | +2.3% | 9/20 | no change |
| `port-pypsa_ramp` | build | 36.4 | 25.4 | -29.5% | 19/20 | faster |
| `port-pypsa_spill` | load | 0.0658 | 0.0617 | -0.5% | 10/20 | no change |
| `port-pypsa_spill` | tidy | 4.76 | 4.69 | -6.9% | 12/20 | no change |
| `port-pypsa_spill` | attach | 5.96 | 5.72 | +6.9% | 9/20 | no change |
| `port-pypsa_spill` | build | 47 | 33.7 | -26.9% | 20/20 | faster |
| `port-pypsa_stochastic` | load | 0.047 | 0.0455 | -4.8% | 11/20 | no change |
| `port-pypsa_stochastic` | tidy | 2.51 | 2.65 | +8.3% | 6/20 | no change |
| `port-pypsa_stochastic` | attach | 1.44 | 1.5 | +5.7% | 10/20 | no change |
| `port-pypsa_stochastic` | build | 18.4 | 14.2 | -20.8% | 18/20 | faster |
| `port-pypsa_storage` | load | 0.0788 | 0.078 | -10.8% | 13/20 | no change |
| `port-pypsa_storage` | tidy | 6.76 | 6.47 | -7.5% | 12/20 | no change |
| `port-pypsa_storage` | attach | 8.4 | 7.73 | -5.8% | 11/20 | no change |
| `port-pypsa_storage` | build | 67.5 | 46.8 | -28.9% | 20/20 | faster |
| `port-pypsa_store` | load | 0.0671 | 0.0712 | +6.1% | 9/20 | no change |
| `port-pypsa_store` | tidy | 4.37 | 4.36 | +1.4% | 9/20 | no change |
| `port-pypsa_store` | attach | 4.42 | 4.18 | +2.5% | 9/20 | no change |
| `port-pypsa_store` | build | 40.9 | 27.8 | -29.1% | 20/20 | faster |
| `port-pypsa_transport` | load | 0.0556 | 0.0615 | +0.9% | 10/20 | no change |
| `port-pypsa_transport` | tidy | 4.72 | 4.79 | -6.7% | 12/20 | no change |
| `port-pypsa_transport` | attach | 6.04 | 5.97 | -1.8% | 12/20 | no change |
| `port-pypsa_transport` | build | 16.8 | 14.5 | -16.6% | 19/20 | faster |
| `port-pypsa_unit_commitment` | load | 0.0578 | 0.0572 | +3.6% | 9/20 | no change |
| `port-pypsa_unit_commitment` | tidy | 2.37 | 2.52 | +2.6% | 10/20 | no change |
| `port-pypsa_unit_commitment` | attach | 1.63 | 1.62 | -2.3% | 11/20 | no change |
| `port-pypsa_unit_commitment` | build | 61.4 | 88.3 | +45.9% | 2/20 | slower |
| `port-reserves` | load | 0.0819 | 0.0813 | +1.7% | 10/20 | no change |
| `port-reserves` | tidy | 7.9 | 8.45 | +2.5% | 8/20 | no change |
| `port-reserves` | attach | 10.1 | 10.8 | +11.5% | 9/20 | no change |
| `port-reserves` | build | 46.7 | 28.2 | -38.8% | 20/20 | faster |
| `port-stigler_diet` | load | 0.0413 | 0.036 | -9.6% | 13/20 | no change |
| `port-stigler_diet` | tidy | 1.89 | 1.77 | -9.9% | 13/20 | no change |
| `port-stigler_diet` | attach | 1.11 | 1.14 | +3.8% | 9/20 | no change |
| `port-stigler_diet` | build | 10.7 | 8.65 | -18.0% | 16/20 | faster |
| `port-storage` | load | 0.0478 | 0.0456 | +2.2% | 9/20 | no change |
| `port-storage` | tidy | 1.97 | 1.71 | -5.3% | 11/20 | no change |
| `port-storage` | attach | 1.17 | 1.17 | +9.0% | 9/20 | no change |
| `port-storage` | build | 23.3 | 16.3 | -32.8% | 20/20 | faster |
| `port-telephone_routing` | load | 0.0478 | 0.0444 | -8.6% | 13/20 | no change |
| `port-telephone_routing` | tidy | 2.95 | 2.78 | -8.5% | 11/20 | no change |
| `port-telephone_routing` | attach | 2.66 | 2.57 | -2.5% | 11/20 | no change |
| `port-telephone_routing` | build | 18.6 | 11.4 | -36.5% | 19/20 | faster |
| `port-transport` | load | 0.0586 | 0.0622 | +6.5% | 7/20 | no change |
| `port-transport` | tidy | 4.5 | 4.74 | +7.7% | 9/20 | no change |
| `port-transport` | attach | 6.09 | 5.08 | -15.7% | 13/20 | no change |
| `port-transport` | build | 18.1 | 14.2 | -18.5% | 18/20 | faster |
| `port-transport_dantzig` | load | 0.0405 | 0.0473 | +5.2% | 6/20 | no change |
| `port-transport_dantzig` | tidy | 2.4 | 2.55 | +10.4% | 6/20 | no change |
| `port-transport_dantzig` | attach | 1.38 | 1.48 | +3.2% | 9/20 | no change |
| `port-transport_dantzig` | build | 14.4 | 11.5 | -17.4% | 19/20 | faster |
| `port-transport_modes` | load | 0.0525 | 0.0479 | -3.7% | 11/20 | no change |
| `port-transport_modes` | tidy | 3.07 | 3.14 | +3.6% | 8/20 | no change |
| `port-transport_modes` | attach | 2.6 | 2.44 | -5.9% | 15/20 | no change |
| `port-transport_modes` | build | 16.3 | 12.9 | -26.5% | 17/20 | faster |
| `port-transport_pwl` | load | 0.0674 | 0.0578 | -0.6% | 10/20 | no change |
| `port-transport_pwl` | tidy | 3.14 | 3.49 | +5.3% | 8/20 | no change |
| `port-transport_pwl` | attach | 6.08 | 6.11 | +2.3% | 9/20 | no change |
| `port-transport_pwl` | build | 46 | 25.6 | -45.1% | 20/20 | faster |
| `port-tsp_mtz` | load | 0.0529 | 0.0509 | -5.3% | 11/20 | no change |
| `port-tsp_mtz` | tidy | 3.5 | 3.2 | -11.1% | 12/20 | no change |
| `port-tsp_mtz` | attach | 4.54 | 4.4 | -5.3% | 12/20 | no change |
| `port-tsp_mtz` | build | 31.7 | 22.3 | -26.1% | 20/20 | faster |

495 no change, 158 faster, 7 slower. The verdicts hold the false discovery rate at 5% over these 660 phases: of the 165 that moved, about 8.2 may be chance.
