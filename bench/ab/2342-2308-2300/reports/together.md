A/B: base `eaf6312` (`eaf6312a`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 6 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 2.06 before, 1.74 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | 24 | 12 | 24.6 | 22.3 | -8.5% | 6/6 | faster |
| `grid-baseline-s` | 24000 | 12000 | 38.1 | 31.6 | -17.0% | 6/6 | faster |
| `grid-baseline-below` | 240000 | 120000 | 101 | 84.7 | -21.5% | 5/6 | no change |
| `grid-baseline-above` | 260000 | 130000 | 104 | 90 | -15.1% | 6/6 | faster |
| `grid-dims-1-tiny` | 24 | 12 | 20.8 | 16.5 | -19.5% | 6/6 | faster |
| `grid-dims-1-s` | 24000 | 12000 | 30.9 | 24 | -21.6% | 6/6 | faster |
| `grid-dims-1-below` | 240000 | 120000 | 100 | 77.6 | -21.7% | 6/6 | faster |
| `grid-dims-1-above` | 260000 | 130000 | 95 | 81.9 | -18.9% | 6/6 | faster |
| `grid-dims-3-tiny` | 48 | 24 | 27.5 | 23.8 | -13.5% | 4/6 | no change |
| `grid-dims-3-s` | 24000 | 12000 | 41.2 | 36.1 | -11.3% | 5/6 | no change |
| `grid-dims-3-below` | 240000 | 120000 | 120 | 92.4 | -21.5% | 6/6 | faster |
| `grid-dims-3-above` | 259992 | 129996 | 122 | 98 | -19.9% | 5/6 | no change |
| `grid-terms-1-tiny` | 24 | 24 | 18.5 | 18.5 | -3.4% | 4/6 | no change |
| `grid-terms-1-s` | 24000 | 24000 | 37 | 34.7 | -9.9% | 5/6 | no change |
| `grid-terms-1-below` | 240000 | 240000 | 139 | 110 | -21.2% | 6/6 | faster |
| `grid-terms-1-above` | 260000 | 260000 | 130 | 112 | -13.9% | 6/6 | faster |
| `grid-terms-4-tiny` | 32 | 8 | 35.5 | 26.3 | -27.4% | 6/6 | faster |
| `grid-terms-4-s` | 24000 | 6000 | 44.8 | 35.4 | -15.1% | 5/6 | no change |
| `grid-terms-4-below` | 240000 | 60000 | 96.7 | 74.1 | -24.0% | 6/6 | faster |
| `grid-terms-4-above` | 260000 | 65000 | 164 | 92.5 | -43.4% | 6/6 | faster |
| `grid-broadcast-tiny` | 27 | 12 | 30.9 | 25.6 | -17.0% | 6/6 | faster |
| `grid-broadcast-s` | 27000 | 12000 | 42.4 | 36.1 | -13.6% | 6/6 | faster |
| `grid-broadcast-below` | 270000 | 120000 | 113 | 92.9 | -18.5% | 6/6 | faster |
| `grid-broadcast-above` | 292500 | 130000 | 128 | 98.4 | -24.4% | 6/6 | faster |
| `grid-mask-constraint-all-tiny` | 24 | 12 | 28.3 | 27.1 | -3.8% | 4/6 | no change |
| `grid-mask-constraint-all-s` | 24000 | 12000 | 41.5 | 34.4 | -16.5% | 6/6 | faster |
| `grid-mask-constraint-all-below` | 240000 | 120000 | 110 | 90.1 | -17.9% | 6/6 | faster |
| `grid-mask-constraint-all-above` | 260000 | 130000 | 111 | 102 | -14.2% | 6/6 | faster |
| `grid-mask-constraint-half-tiny` | 24 | 7 | 27 | 25.9 | -5.9% | 5/6 | no change |
| `grid-mask-constraint-half-s` | 24000 | 5984 | 38.6 | 38 | -10.6% | 4/6 | no change |
| `grid-mask-constraint-half-below` | 240000 | 59741 | 121 | 92.9 | -21.9% | 6/6 | faster |
| `grid-mask-constraint-half-above` | 260000 | 64763 | 123 | 91.6 | -27.1% | 6/6 | faster |
| `grid-mask-constraint-sparse-tiny` | 24 |  | 20.5 | 20.2 | -5.0% | 4/6 | no change |
| `grid-mask-constraint-sparse-s` | 24000 | 132 | 37.2 | 36 | -7.1% | 4/6 | no change |
| `grid-mask-constraint-sparse-below` | 240000 | 1200 | 105 | 79.3 | -20.1% | 6/6 | faster |
| `grid-mask-constraint-sparse-above` | 260000 | 1315 | 105 | 87.8 | -16.5% | 6/6 | faster |
| `grid-mask-constraint-relation-tiny` | 24 |  | 27.5 | 24 | -13.2% | 4/6 | no change |
| `grid-mask-constraint-relation-s` | 24000 | 6060 | 48.6 | 39.5 | -18.0% | 6/6 | faster |
| `grid-mask-constraint-relation-below` | 240000 | 59612 | 114 | 99.5 | -17.5% | 6/6 | faster |
| `grid-mask-constraint-relation-above` | 260000 | 65036 | 120 | 97.7 | -19.8% | 6/6 | faster |
| `grid-mask-variable-half-tiny` | 18 | 6 | 30 | 27.9 | -7.1% | 5/6 | no change |
| `grid-mask-variable-half-s` | 18050 | 6050 | 44.6 | 40.6 | -9.7% | 6/6 | faster |
| `grid-mask-variable-half-below` | 179694 | 59694 | 134 | 104 | -21.3% | 5/6 | no change |
| `grid-mask-variable-half-above` | 194781 | 64781 | 147 | 116 | -20.6% | 6/6 | faster |
| `grid-mask-variable-presence-tiny` | 16 | 4 | 29.6 | 30.8 | +1.1% | 3/6 | no change |
| `grid-mask-variable-presence-s` | 15572 | 3572 | 45.6 | 39.6 | -11.4% | 6/6 | faster |
| `grid-mask-variable-presence-below` | 156037 | 36037 | 118 | 100 | -15.4% | 6/6 | faster |
| `grid-mask-variable-presence-above` | 168957 | 38957 | 124 | 111 | -14.9% | 6/6 | faster |
| `grid-mask-both-tiny` | 18 | 5 | 30.2 | 28.8 | -4.2% | 3/6 | no change |
| `grid-mask-both-s` | 18050 | 3046 | 45.4 | 44.1 | -0.5% | 4/6 | no change |
| `grid-mask-both-below` | 179694 | 29765 | 127 | 115 | -9.5% | 6/6 | faster |
| `grid-mask-both-above` | 194781 | 32171 | 149 | 112 | -23.9% | 6/6 | faster |
| `grid-order-shuffled-tiny` | 24 | 12 | 25.7 | 22.2 | -11.7% | 5/6 | no change |
| `grid-order-shuffled-s` | 24000 | 12000 | 39.5 | 32 | -13.8% | 6/6 | faster |
| `grid-order-shuffled-below` | 240000 | 120000 | 110 | 85.6 | -19.9% | 6/6 | faster |
| `grid-order-shuffled-above` | 260000 | 130000 | 106 | 91 | -14.4% | 6/6 | faster |
| `grid-order-reversed-tiny` | 24 | 12 | 25.2 | 24.8 | -8.2% | 4/6 | no change |
| `grid-order-reversed-s` | 24000 | 12000 | 41.4 | 32.3 | -17.1% | 6/6 | faster |
| `grid-order-reversed-below` | 240000 | 120000 | 102 | 91.6 | -10.2% | 5/6 | no change |
| `grid-order-reversed-above` | 260000 | 130000 | 116 | 92.2 | -18.3% | 6/6 | faster |
| `grid-index-shuffled-tiny` | 24 | 12 | 26.7 | 25.7 | -2.1% | 4/6 | no change |
| `grid-index-shuffled-s` | 24000 | 12000 | 42.8 | 36.4 | -11.7% | 6/6 | faster |
| `grid-index-shuffled-below` | 240000 | 120000 | 158 | 117 | -25.9% | 6/6 | faster |
| `grid-index-shuffled-above` | 260000 | 130000 | 153 | 134 | -17.2% | 6/6 | faster |
| `grid-labels-str-tiny` | 24 | 12 | 24.9 | 21.4 | -10.3% | 6/6 | faster |
| `grid-labels-str-s` | 24000 | 12000 | 39.5 | 31.8 | -11.8% | 6/6 | faster |
| `grid-labels-str-below` | 240000 | 120000 | 129 | 114 | -14.2% | 6/6 | faster |
| `grid-labels-str-above` | 260000 | 130000 | 135 | 124 | -11.3% | 5/6 | no change |
| `grid-bounds-none-tiny` | 24 | 12 | 23.3 | 19.4 | -16.4% | 6/6 | faster |
| `grid-bounds-none-s` | 24000 | 12000 | 34.8 | 28.9 | -16.0% | 5/6 | no change |
| `grid-bounds-none-below` | 240000 | 120000 | 94.5 | 76.2 | -18.1% | 6/6 | faster |
| `grid-bounds-none-above` | 260000 | 130000 | 92.4 | 78.8 | -13.2% | 6/6 | faster |
| `grid-bounds-scalar-tiny` | 24 | 12 | 22.1 | 20.3 | -6.5% | 6/6 | faster |
| `grid-bounds-scalar-s` | 24000 | 12000 | 32.7 | 28.7 | -16.4% | 6/6 | faster |
| `grid-bounds-scalar-below` | 240000 | 120000 | 98.1 | 79.5 | -14.2% | 6/6 | faster |
| `grid-bounds-scalar-above` | 260000 | 130000 | 92.9 | 77.4 | -17.7% | 5/6 | no change |
| `grid-bounds-first-tiny` | 24 | 12 | 25.1 | 21.9 | -8.3% | 6/6 | faster |
| `grid-bounds-first-s` | 24000 | 12000 | 37.9 | 30 | -17.3% | 5/6 | no change |
| `grid-bounds-first-below` | 240000 | 120000 | 99.7 | 89.6 | -14.5% | 6/6 | faster |
| `grid-bounds-first-above` | 260000 | 130000 | 108 | 92.3 | -15.8% | 6/6 | faster |
| `grid-shift-tiny` | 24 | 12 | 28.5 | 25.6 | -10.5% | 5/6 | no change |
| `grid-shift-s` | 24000 | 12000 | 40.8 | 35.7 | -10.4% | 6/6 | faster |
| `grid-shift-below` | 240000 | 120000 | 122 | 106 | -14.2% | 6/6 | faster |
| `grid-shift-above` | 260000 | 130000 | 129 | 111 | -13.4% | 5/6 | no change |
| `grid-quadratic-tiny` | 24 | 24 | 31.7 | 27 | -14.4% | 6/6 | faster |
| `grid-quadratic-s` | 24000 | 24000 | 46.8 | 39.6 | -16.9% | 5/6 | no change |
| `grid-quadratic-below` | 240000 | 240000 | 129 | 104 | -18.3% | 6/6 | faster |
| `grid-quadratic-above` | 260000 | 260000 | 127 | 125 | -5.9% | 4/6 | no change |
| `grid-domain-binary-tiny` | 24 | 12 | 24.3 | 22.3 | -9.3% | 5/6 | no change |
| `grid-domain-binary-s` | 24000 | 12000 | 37.8 | 32.2 | -14.6% | 6/6 | faster |
| `grid-domain-binary-below` | 240000 | 120000 | 105 | 88.7 | -14.2% | 6/6 | faster |
| `grid-domain-binary-above` | 260000 | 130000 | 95.8 | 83.2 | -11.0% | 4/6 | no change |
| `grid-domain-integer-tiny` | 24 | 12 | 25.8 | 24.4 | -4.9% | 3/6 | no change |
| `grid-domain-integer-s` | 24000 | 12000 | 40.1 | 34.7 | -17.0% | 5/6 | no change |
| `grid-domain-integer-below` | 240000 | 120000 | 108 | 88.9 | -17.6% | 6/6 | faster |
| `grid-domain-integer-above` | 260000 | 130000 | 106 | 87.9 | -17.5% | 6/6 | faster |
| `grid-grouped-tiny` | 24 | 16 | 36.4 | 29.9 | -19.7% | 6/6 | faster |
| `grid-grouped-s` | 24000 | 13200 | 52.7 | 42 | -22.1% | 6/6 | faster |
| `grid-grouped-below` | 240000 | 132000 | 133 | 109 | -18.7% | 5/6 | no change |
| `grid-grouped-above` | 260000 | 143000 | 135 | 116 | -16.9% | 6/6 | faster |
| `grid-aggregate-tiny` | 24 | 15 | 28.2 | 23.8 | -15.0% | 5/6 | no change |
| `grid-aggregate-s` | 24000 | 15000 | 41.6 | 34 | -17.9% | 6/6 | faster |
| `grid-aggregate-below` | 240000 | 150000 | 112 | 97.3 | -10.5% | 6/6 | faster |
| `grid-aggregate-above` | 260000 | 162500 | 120 | 94.3 | -21.7% | 6/6 | faster |
| `grid-domain-binary-gated-tiny` | 24 | 24 | 32.2 | 25.7 | -23.7% | 6/6 | faster |
| `grid-domain-binary-gated-s` | 24000 | 24000 | 50.2 | 33.9 | -26.3% | 6/6 | faster |
| `grid-domain-binary-gated-below` | 240000 | 240000 | 136 | 90.6 | -30.2% | 6/6 | faster |
| `grid-domain-binary-gated-above` | 260000 | 260000 | 128 | 97.6 | -23.6% | 6/6 | faster |
| `grid-milp-tiny` | 48 | 36 | 42.1 | 39.2 | -6.1% | 5/6 | no change |
| `grid-milp-s` | 24000 | 19464 | 66.6 | 48.9 | -24.8% | 6/6 | faster |
| `grid-milp-below` | 240000 | 191580 | 188 | 132 | -29.5% | 6/6 | faster |
| `grid-milp-above` | 259992 | 207432 | 178 | 145 | -19.7% | 6/6 | faster |
| `grid-worst-tiny` | 84 | 62 | 75.6 | 50.6 | -29.6% | 6/6 | faster |
| `grid-worst-s` | 21536 | 13160 | 92 | 69.1 | -26.4% | 6/6 | faster |
| `grid-worst-below` | 215115 | 131067 | 172 | 123 | -24.8% | 6/6 | faster |
| `grid-worst-above` | 233011 | 141973 | 241 | 205 | -10.9% | 6/6 | faster |
| `case-dispatch-s` | 100000 | 1000 | 31.6 | 26.8 | -19.5% | 6/6 | faster |
| `case-nodal-s` | 30000 | 10000 | 36.7 | 33.1 | -9.2% | 4/6 | no change |
| `case-transport-s` | 98000 | 14000 | 61.7 | 50.7 | -15.6% | 6/6 | faster |
| `case-storage-s` | 100000 | 21000 | 63.6 | 43.7 | -30.9% | 6/6 | faster |
| `case-fleet-s` | 120000 | 60200 | 111 | 52.9 | -52.5% | 6/6 | faster |
| `case-profiled-s` | 120000 | 10000 | 49.5 | 49 | +0.9% | 3/6 | no change |
| `port-dispatch` | 8 | 4 | 17.1 | 15.1 | -5.0% | 5/6 | no change |
| `port-facility_location` | 816 | 850 | 21.3 | 17.3 | -18.1% | 6/6 | faster |
| `port-genx_piecewise_fuel` | 531 | 697 | 155 | 119 | -26.1% | 6/6 | faster |
| `port-monthly_budget` | 12 | 10 | 23.7 | 21.3 | -12.6% | 4/6 | no change |
| `port-multi_period` | 16 | 18 | 23.7 | 21.7 | -6.1% | 5/6 | no change |
| `port-osemosys_utopia` | 5733 | 5124 | 101 | 73.3 | -31.7% | 6/6 | faster |
| `port-piecewise` | 30 | 21 | 106 | 89.2 | -8.6% | 6/6 | faster |
| `port-piecewise_conversion` | 57 | 54 | 67.1 | 47.8 | -32.0% | 6/6 | faster |
| `port-piecewise_lp` | 12 | 27 | 111 | 102 | -9.9% | 5/6 | no change |
| `port-piecewise_ragged` | 45 | 30 | 128 | 117 | -4.2% | 4/6 | no change |
| `port-pypsa_ac_dc` | 187 | 391 | 90.7 | 66.7 | -29.4% | 6/6 | faster |
| `port-pypsa_committable_extendable` | 14 | 20 | 44.4 | 32.1 | -26.1% | 6/6 | faster |
| `port-pypsa_cvar` | 25 | 31 | 45.2 | 32 | -28.3% | 6/6 | faster |
| `port-pypsa_cyclic_storage` | 32 | 34 | 73.4 | 56.8 | -22.7% | 6/6 | faster |
| `port-pypsa_energy_sum` | 12 | 6 | 39.5 | 29.2 | -27.0% | 6/6 | faster |
| `port-pypsa_fixed` | 15 | 20 | 48.5 | 32.5 | -28.5% | 6/6 | faster |
| `port-pypsa_global_limits` | 30 | 40 | 76.7 | 52.4 | -31.1% | 6/6 | faster |
| `port-pypsa_growth_limit` | 28 | 33 | 44 | 39.1 | -13.1% | 5/6 | no change |
| `port-pypsa_kvl` | 24 | 16 | 41 | 31 | -22.9% | 6/6 | faster |
| `port-pypsa_linearized_uc` | 32 | 34 | 47.6 | 32.9 | -31.7% | 5/6 | no change |
| `port-pypsa_link_delay` | 24 | 12 | 31.7 | 24.6 | -22.6% | 6/6 | faster |
| `port-pypsa_losses` | 48 | 132 | 74 | 55.4 | -24.8% | 6/6 | faster |
| `port-pypsa_min_up_down` | 96 | 143 | 67.6 | 43.4 | -34.7% | 6/6 | faster |
| `port-pypsa_mixed_cycling` | 32 | 12 | 60 | 44.5 | -25.7% | 6/6 | faster |
| `port-pypsa_modular` | 18 | 19 | 34.2 | 27.4 | -21.7% | 5/6 | no change |
| `port-pypsa_multi_period` | 15 | 16 | 28.7 | 28.1 | -8.1% | 5/6 | no change |
| `port-pypsa_multilink` | 4 | 3 | 22.3 | 19.4 | -11.9% | 6/6 | faster |
| `port-pypsa_ramp` | 20 | 30 | 48.6 | 39.7 | -15.9% | 6/6 | faster |
| `port-pypsa_spill` | 48 | 18 | 59.7 | 44.8 | -27.4% | 6/6 | faster |
| `port-pypsa_stochastic` | 20 | 27 | 24.4 | 19.9 | -22.4% | 6/6 | faster |
| `port-pypsa_storage` | 32 | 34 | 90 | 62.6 | -30.6% | 6/6 | faster |
| `port-pypsa_store` | 25 | 18 | 57.8 | 44.2 | -28.8% | 6/6 | faster |
| `port-pypsa_transport` | 20 | 12 | 29.7 | 25.7 | -15.7% | 5/6 | no change |
| `port-pypsa_unit_commitment` | 32 | 36 | 66.9 | 106 | +63.3% | 0/6 | slower |
| `port-reserves` | 12 | 18 | 74.5 | 47.2 | -34.7% | 6/6 | faster |
| `port-stigler_diet` | 77 | 9 | 14.1 | 12.3 | -14.3% | 5/6 | no change |
| `port-storage` | 20 | 8 | 26 | 22.3 | -14.5% | 6/6 | faster |
| `port-telephone_routing` | 17 | 11 | 23.7 | 20.2 | -16.6% | 6/6 | faster |
| `port-transport` | 6 | 4 | 29.1 | 23.9 | -12.8% | 5/6 | no change |
| `port-transport_dantzig` | 6 | 5 | 18.1 | 16.7 | -11.3% | 4/6 | no change |
| `port-transport_modes` | 11 | 5 | 22.4 | 18 | -20.0% | 6/6 | faster |
| `port-transport_pwl` | 108 | 77 | 54.8 | 35.8 | -33.9% | 6/6 | faster |
| `port-tsp_mtz` | 289 | 274 | 37 | 31.2 | -17.1% | 5/6 | no change |

111 faster, 53 no change, 1 slower. With nothing changed, a cell reads faster or slower 3.1% of the time at 6 rounds: about 5.2 of these 165. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | load | 0.773 | 0.869 | +10.9% | 3/6 | no change |
| `grid-baseline-tiny` | tidy | 4.98 | 5.19 | +10.1% | 2/6 | no change |
| `grid-baseline-tiny` | attach | 2.24 | 2.09 | -2.5% | 3/6 | no change |
| `grid-baseline-tiny` | build | 16.6 | 14 | -13.7% | 6/6 | faster |
| `grid-baseline-s` | load | 0.771 | 0.723 | -6.5% | 4/6 | no change |
| `grid-baseline-s` | tidy | 6.46 | 5.77 | -7.2% | 4/6 | no change |
| `grid-baseline-s` | attach | 5.4 | 5.23 | -0.3% | 3/6 | no change |
| `grid-baseline-s` | build | 25.5 | 19.7 | -24.9% | 6/6 | faster |
| `grid-baseline-below` | load | 0.704 | 0.803 | +2.7% | 3/6 | no change |
| `grid-baseline-below` | tidy | 12.2 | 12.4 | +4.6% | 3/6 | no change |
| `grid-baseline-below` | attach | 18.1 | 17.4 | -3.7% | 4/6 | no change |
| `grid-baseline-below` | build | 70.1 | 53.9 | -26.7% | 6/6 | faster |
| `grid-baseline-above` | load | 0.881 | 1.18 | +24.5% | 2/6 | no change |
| `grid-baseline-above` | tidy | 13.6 | 13.6 | +4.5% | 2/6 | no change |
| `grid-baseline-above` | attach | 19.6 | 20.4 | -2.1% | 4/6 | no change |
| `grid-baseline-above` | build | 68.7 | 53.9 | -24.0% | 6/6 | faster |
| `grid-dims-1-tiny` | load | 0.796 | 0.745 | -8.0% | 5/6 | no change |
| `grid-dims-1-tiny` | tidy | 4.01 | 3.48 | -11.9% | 6/6 | faster |
| `grid-dims-1-tiny` | attach | 1.71 | 1.44 | -16.2% | 5/6 | no change |
| `grid-dims-1-tiny` | build | 14.4 | 10.5 | -22.7% | 6/6 | faster |
| `grid-dims-1-s` | load | 0.716 | 0.729 | +1.1% | 3/6 | no change |
| `grid-dims-1-s` | tidy | 5.19 | 5.01 | -0.4% | 3/6 | no change |
| `grid-dims-1-s` | attach | 3.43 | 3.68 | +8.8% | 1/6 | no change |
| `grid-dims-1-s` | build | 21.4 | 14.1 | -30.9% | 6/6 | faster |
| `grid-dims-1-below` | load | 0.751 | 0.768 | -4.6% | 4/6 | no change |
| `grid-dims-1-below` | tidy | 22.8 | 21.2 | -18.1% | 4/6 | no change |
| `grid-dims-1-below` | attach | 15.3 | 15.1 | -3.2% | 3/6 | no change |
| `grid-dims-1-below` | build | 59.4 | 42.1 | -31.7% | 6/6 | faster |
| `grid-dims-1-above` | load | 0.866 | 0.611 | -18.5% | 5/6 | no change |
| `grid-dims-1-above` | tidy | 22.6 | 20 | -12.5% | 6/6 | faster |
| `grid-dims-1-above` | attach | 14.6 | 15 | +6.8% | 2/6 | no change |
| `grid-dims-1-above` | build | 58.7 | 44.7 | -25.8% | 6/6 | faster |
| `grid-dims-3-tiny` | load | 0.777 | 0.758 | -6.4% | 4/6 | no change |
| `grid-dims-3-tiny` | tidy | 5.75 | 4.88 | -5.2% | 4/6 | no change |
| `grid-dims-3-tiny` | attach | 3.26 | 2.6 | -19.4% | 4/6 | no change |
| `grid-dims-3-tiny` | build | 17.3 | 15 | -12.7% | 5/6 | no change |
| `grid-dims-3-s` | load | 0.703 | 0.661 | +1.0% | 3/6 | no change |
| `grid-dims-3-s` | tidy | 5.94 | 6.46 | +21.7% | 0/6 | slower |
| `grid-dims-3-s` | attach | 6.1 | 7.1 | +17.3% | 2/6 | no change |
| `grid-dims-3-s` | build | 26.2 | 21.6 | -21.4% | 5/6 | no change |
| `grid-dims-3-below` | load | 0.809 | 0.715 | +1.5% | 3/6 | no change |
| `grid-dims-3-below` | tidy | 13.1 | 14.1 | +0.3% | 2/6 | no change |
| `grid-dims-3-below` | attach | 22.7 | 22.4 | -4.7% | 4/6 | no change |
| `grid-dims-3-below` | build | 84.4 | 57 | -30.1% | 6/6 | faster |
| `grid-dims-3-above` | load | 0.77 | 0.982 | -2.7% | 4/6 | no change |
| `grid-dims-3-above` | tidy | 15 | 14.5 | -0.4% | 3/6 | no change |
| `grid-dims-3-above` | attach | 23.2 | 23.4 | +8.7% | 2/6 | no change |
| `grid-dims-3-above` | build | 80.2 | 59.2 | -29.0% | 6/6 | faster |
| `grid-terms-1-tiny` | load | 0.625 | 0.711 | +10.3% | 3/6 | no change |
| `grid-terms-1-tiny` | tidy | 4.46 | 4.6 | +5.6% | 2/6 | no change |
| `grid-terms-1-tiny` | attach | 2.17 | 2.22 | -0.0% | 3/6 | no change |
| `grid-terms-1-tiny` | build | 11 | 10.5 | -5.5% | 4/6 | no change |
| `grid-terms-1-s` | load | 0.69 | 0.667 | -6.2% | 4/6 | no change |
| `grid-terms-1-s` | tidy | 6.31 | 6.56 | +3.3% | 2/6 | no change |
| `grid-terms-1-s` | attach | 7.83 | 8.22 | +4.0% | 2/6 | no change |
| `grid-terms-1-s` | build | 22.5 | 18.2 | -20.9% | 6/6 | faster |
| `grid-terms-1-below` | load | 0.635 | 0.699 | +14.0% | 2/6 | no change |
| `grid-terms-1-below` | tidy | 18.7 | 20.8 | +11.3% | 2/6 | no change |
| `grid-terms-1-below` | attach | 28.5 | 27.5 | -3.6% | 5/6 | no change |
| `grid-terms-1-below` | build | 91.6 | 62 | -33.0% | 6/6 | faster |
| `grid-terms-1-above` | load | 0.755 | 0.825 | +2.4% | 3/6 | no change |
| `grid-terms-1-above` | tidy | 21.4 | 21.9 | -6.2% | 4/6 | no change |
| `grid-terms-1-above` | attach | 29.6 | 31.2 | +1.3% | 3/6 | no change |
| `grid-terms-1-above` | build | 76.4 | 59.2 | -21.3% | 6/6 | faster |
| `grid-terms-4-tiny` | load | 2.11 | 1.07 | -52.5% | 6/6 | faster |
| `grid-terms-4-tiny` | tidy | 5.73 | 4.57 | -13.9% | 5/6 | no change |
| `grid-terms-4-tiny` | attach | 2.47 | 2.43 | -4.0% | 3/6 | no change |
| `grid-terms-4-tiny` | build | 24.8 | 17.9 | -30.8% | 6/6 | faster |
| `grid-terms-4-s` | load | 0.861 | 1.01 | +7.7% | 3/6 | no change |
| `grid-terms-4-s` | tidy | 5.68 | 5.61 | -1.0% | 4/6 | no change |
| `grid-terms-4-s` | attach | 4.5 | 4.53 | +0.6% | 2/6 | no change |
| `grid-terms-4-s` | build | 33.6 | 23.1 | -26.6% | 5/6 | no change |
| `grid-terms-4-below` | load | 0.977 | 0.834 | -12.6% | 4/6 | no change |
| `grid-terms-4-below` | tidy | 9.32 | 8.34 | -7.9% | 6/6 | faster |
| `grid-terms-4-below` | attach | 11.8 | 10.9 | -7.3% | 4/6 | no change |
| `grid-terms-4-below` | build | 75 | 51 | -29.4% | 6/6 | faster |
| `grid-terms-4-above` | load | 1.04 | 0.999 | -5.6% | 4/6 | no change |
| `grid-terms-4-above` | tidy | 9.52 | 10.9 | +12.3% | 1/6 | no change |
| `grid-terms-4-above` | attach | 12.2 | 12.8 | +10.7% | 2/6 | no change |
| `grid-terms-4-above` | build | 140 | 66.2 | -50.3% | 6/6 | faster |
| `grid-broadcast-tiny` | load | 0.839 | 0.851 | +5.9% | 2/6 | no change |
| `grid-broadcast-tiny` | tidy | 5.39 | 4.89 | -14.7% | 5/6 | no change |
| `grid-broadcast-tiny` | attach | 2.57 | 2.58 | +0.8% | 3/6 | no change |
| `grid-broadcast-tiny` | build | 22 | 16.8 | -20.9% | 6/6 | faster |
| `grid-broadcast-s` | load | 0.883 | 0.857 | -6.1% | 6/6 | faster |
| `grid-broadcast-s` | tidy | 6.05 | 6.29 | +3.4% | 0/6 | slower |
| `grid-broadcast-s` | attach | 5.41 | 6.32 | +14.2% | 0/6 | slower |
| `grid-broadcast-s` | build | 30 | 22.2 | -22.3% | 6/6 | faster |
| `grid-broadcast-below` | load | 1.06 | 0.862 | -7.8% | 5/6 | no change |
| `grid-broadcast-below` | tidy | 13.6 | 12.9 | +2.4% | 2/6 | no change |
| `grid-broadcast-below` | attach | 18.7 | 19.9 | +9.1% | 2/6 | no change |
| `grid-broadcast-below` | build | 78.9 | 60 | -25.8% | 6/6 | faster |
| `grid-broadcast-above` | load | 0.772 | 0.877 | +0.3% | 3/6 | no change |
| `grid-broadcast-above` | tidy | 12.9 | 12.9 | +4.1% | 3/6 | no change |
| `grid-broadcast-above` | attach | 20.1 | 20.3 | -7.1% | 4/6 | no change |
| `grid-broadcast-above` | build | 93.6 | 62.4 | -33.0% | 6/6 | faster |
| `grid-mask-constraint-all-tiny` | load | 0.913 | 0.883 | -4.5% | 4/6 | no change |
| `grid-mask-constraint-all-tiny` | tidy | 5.23 | 7.11 | +25.0% | 1/6 | no change |
| `grid-mask-constraint-all-tiny` | attach | 3.21 | 2.95 | -16.7% | 4/6 | no change |
| `grid-mask-constraint-all-tiny` | build | 17.9 | 15.8 | -15.4% | 6/6 | faster |
| `grid-mask-constraint-all-s` | load | 0.838 | 0.777 | +0.5% | 3/6 | no change |
| `grid-mask-constraint-all-s` | tidy | 6.7 | 6.26 | -4.4% | 4/6 | no change |
| `grid-mask-constraint-all-s` | attach | 6.48 | 6.14 | +2.9% | 2/6 | no change |
| `grid-mask-constraint-all-s` | build | 27.2 | 21 | -23.5% | 6/6 | faster |
| `grid-mask-constraint-all-below` | load | 0.869 | 0.839 | -2.4% | 4/6 | no change |
| `grid-mask-constraint-all-below` | tidy | 14 | 14.9 | +3.4% | 2/6 | no change |
| `grid-mask-constraint-all-below` | attach | 20.1 | 19.2 | -1.8% | 4/6 | no change |
| `grid-mask-constraint-all-below` | build | 75.1 | 55.7 | -26.3% | 6/6 | faster |
| `grid-mask-constraint-all-above` | load | 0.989 | 0.875 | -7.8% | 5/6 | no change |
| `grid-mask-constraint-all-above` | tidy | 15.1 | 15.3 | -0.6% | 3/6 | no change |
| `grid-mask-constraint-all-above` | attach | 23.9 | 23.4 | +0.7% | 3/6 | no change |
| `grid-mask-constraint-all-above` | build | 73.8 | 59.9 | -24.2% | 6/6 | faster |
| `grid-mask-constraint-half-tiny` | load | 0.78 | 0.87 | +11.6% | 0/6 | slower |
| `grid-mask-constraint-half-tiny` | tidy | 4.71 | 6.03 | +22.6% | 1/6 | no change |
| `grid-mask-constraint-half-tiny` | attach | 2.85 | 3.13 | +3.9% | 1/6 | no change |
| `grid-mask-constraint-half-tiny` | build | 18.2 | 16.2 | -18.5% | 5/6 | no change |
| `grid-mask-constraint-half-s` | load | 0.809 | 0.797 | +1.1% | 3/6 | no change |
| `grid-mask-constraint-half-s` | tidy | 5.57 | 6.04 | +6.2% | 3/6 | no change |
| `grid-mask-constraint-half-s` | attach | 5.62 | 6.14 | +13.4% | 2/6 | no change |
| `grid-mask-constraint-half-s` | build | 26.4 | 24.9 | -6.6% | 5/6 | no change |
| `grid-mask-constraint-half-below` | load | 0.833 | 0.751 | +4.5% | 3/6 | no change |
| `grid-mask-constraint-half-below` | tidy | 15.9 | 12.1 | -17.8% | 4/6 | no change |
| `grid-mask-constraint-half-below` | attach | 19.2 | 20.9 | +5.2% | 2/6 | no change |
| `grid-mask-constraint-half-below` | build | 85.1 | 56.7 | -29.0% | 6/6 | faster |
| `grid-mask-constraint-half-above` | load | 0.757 | 0.951 | +12.7% | 2/6 | no change |
| `grid-mask-constraint-half-above` | tidy | 13.3 | 15.5 | +15.3% | 2/6 | no change |
| `grid-mask-constraint-half-above` | attach | 20.6 | 22.5 | +7.5% | 2/6 | no change |
| `grid-mask-constraint-half-above` | build | 88.7 | 51.7 | -43.3% | 6/6 | faster |
| `grid-mask-constraint-sparse-tiny` | load | 0.782 | 0.848 | +11.5% | 1/6 | no change |
| `grid-mask-constraint-sparse-tiny` | tidy | 4.66 | 5.13 | +8.4% | 2/6 | no change |
| `grid-mask-constraint-sparse-tiny` | attach | 2.99 | 3.27 | +15.8% | 1/6 | no change |
| `grid-mask-constraint-sparse-tiny` | build | 12.2 | 10.6 | -13.8% | 6/6 | faster |
| `grid-mask-constraint-sparse-s` | load | 0.863 | 0.82 | -2.8% | 3/6 | no change |
| `grid-mask-constraint-sparse-s` | tidy | 6.02 | 5.91 | +4.8% | 3/6 | no change |
| `grid-mask-constraint-sparse-s` | attach | 6.16 | 6.62 | +1.4% | 3/6 | no change |
| `grid-mask-constraint-sparse-s` | build | 24.4 | 22.6 | -12.7% | 5/6 | no change |
| `grid-mask-constraint-sparse-below` | load | 0.914 | 0.885 | -5.6% | 5/6 | no change |
| `grid-mask-constraint-sparse-below` | tidy | 14.9 | 12.2 | -16.3% | 5/6 | no change |
| `grid-mask-constraint-sparse-below` | attach | 21.4 | 19 | -13.1% | 5/6 | no change |
| `grid-mask-constraint-sparse-below` | build | 67.7 | 46.9 | -26.1% | 6/6 | faster |
| `grid-mask-constraint-sparse-above` | load | 0.94 | 0.915 | +1.0% | 3/6 | no change |
| `grid-mask-constraint-sparse-above` | tidy | 15.6 | 16.1 | +3.8% | 3/6 | no change |
| `grid-mask-constraint-sparse-above` | attach | 22.4 | 22 | -5.1% | 4/6 | no change |
| `grid-mask-constraint-sparse-above` | build | 66.1 | 48.2 | -24.8% | 6/6 | faster |
| `grid-mask-constraint-relation-tiny` | load | 0.894 | 1 | +0.7% | 2/6 | no change |
| `grid-mask-constraint-relation-tiny` | tidy | 7.03 | 7.02 | +0.9% | 3/6 | no change |
| `grid-mask-constraint-relation-tiny` | attach | 3.69 | 4.1 | +0.3% | 3/6 | no change |
| `grid-mask-constraint-relation-tiny` | build | 15 | 11.8 | -25.2% | 5/6 | no change |
| `grid-mask-constraint-relation-s` | load | 0.83 | 0.764 | -2.0% | 3/6 | no change |
| `grid-mask-constraint-relation-s` | tidy | 8.03 | 7.1 | -5.7% | 4/6 | no change |
| `grid-mask-constraint-relation-s` | attach | 7.55 | 7 | -6.6% | 5/6 | no change |
| `grid-mask-constraint-relation-s` | build | 31.4 | 24.4 | -22.8% | 6/6 | faster |
| `grid-mask-constraint-relation-below` | load | 0.87 | 0.985 | +11.5% | 2/6 | no change |
| `grid-mask-constraint-relation-below` | tidy | 15.9 | 15.7 | +0.5% | 3/6 | no change |
| `grid-mask-constraint-relation-below` | attach | 23 | 24.1 | -1.5% | 4/6 | no change |
| `grid-mask-constraint-relation-below` | build | 76.2 | 58.5 | -23.8% | 6/6 | faster |
| `grid-mask-constraint-relation-above` | load | 0.907 | 0.982 | +2.8% | 3/6 | no change |
| `grid-mask-constraint-relation-above` | tidy | 15 | 15.5 | +4.1% | 2/6 | no change |
| `grid-mask-constraint-relation-above` | attach | 23.7 | 24 | +2.2% | 2/6 | no change |
| `grid-mask-constraint-relation-above` | build | 78.9 | 57.6 | -30.1% | 6/6 | faster |
| `grid-mask-variable-half-tiny` | load | 0.855 | 0.725 | -13.6% | 5/6 | no change |
| `grid-mask-variable-half-tiny` | tidy | 5.38 | 5.28 | -9.3% | 4/6 | no change |
| `grid-mask-variable-half-tiny` | attach | 3.9 | 3.82 | -2.1% | 4/6 | no change |
| `grid-mask-variable-half-tiny` | build | 19.2 | 18.7 | -2.0% | 4/6 | no change |
| `grid-mask-variable-half-s` | load | 0.743 | 0.834 | +11.5% | 2/6 | no change |
| `grid-mask-variable-half-s` | tidy | 6.22 | 6.32 | +4.5% | 2/6 | no change |
| `grid-mask-variable-half-s` | attach | 7.56 | 7.82 | -9.1% | 4/6 | no change |
| `grid-mask-variable-half-s` | build | 29.4 | 25.6 | -15.9% | 6/6 | faster |
| `grid-mask-variable-half-below` | load | 0.848 | 0.765 | -11.2% | 4/6 | no change |
| `grid-mask-variable-half-below` | tidy | 16.6 | 13 | -24.0% | 6/6 | faster |
| `grid-mask-variable-half-below` | attach | 26.7 | 23.9 | -6.6% | 5/6 | no change |
| `grid-mask-variable-half-below` | build | 87.8 | 66.1 | -24.5% | 6/6 | faster |
| `grid-mask-variable-half-above` | load | 0.967 | 0.817 | -7.5% | 5/6 | no change |
| `grid-mask-variable-half-above` | tidy | 15.3 | 15.3 | +1.2% | 3/6 | no change |
| `grid-mask-variable-half-above` | attach | 26.7 | 27.2 | -0.0% | 3/6 | no change |
| `grid-mask-variable-half-above` | build | 102 | 71.1 | -29.0% | 6/6 | faster |
| `grid-mask-variable-presence-tiny` | load | 0.806 | 0.862 | +9.7% | 2/6 | no change |
| `grid-mask-variable-presence-tiny` | tidy | 5.47 | 6.36 | +16.6% | 1/6 | no change |
| `grid-mask-variable-presence-tiny` | attach | 3.93 | 3.73 | +4.2% | 3/6 | no change |
| `grid-mask-variable-presence-tiny` | build | 19.6 | 18.4 | -5.9% | 4/6 | no change |
| `grid-mask-variable-presence-s` | load | 0.847 | 0.877 | -5.7% | 4/6 | no change |
| `grid-mask-variable-presence-s` | tidy | 6.48 | 6.41 | -5.1% | 4/6 | no change |
| `grid-mask-variable-presence-s` | attach | 7.1 | 6.87 | +1.4% | 3/6 | no change |
| `grid-mask-variable-presence-s` | build | 29.6 | 25.1 | -13.0% | 6/6 | faster |
| `grid-mask-variable-presence-below` | load | 0.89 | 0.904 | +3.2% | 2/6 | no change |
| `grid-mask-variable-presence-below` | tidy | 15.1 | 14.3 | +1.5% | 3/6 | no change |
| `grid-mask-variable-presence-below` | attach | 22.5 | 23.3 | +6.8% | 1/6 | no change |
| `grid-mask-variable-presence-below` | build | 80.1 | 61 | -23.5% | 6/6 | faster |
| `grid-mask-variable-presence-above` | load | 0.946 | 0.791 | -6.9% | 6/6 | faster |
| `grid-mask-variable-presence-above` | tidy | 14.6 | 15.4 | +3.0% | 3/6 | no change |
| `grid-mask-variable-presence-above` | attach | 24.4 | 24.3 | -3.9% | 5/6 | no change |
| `grid-mask-variable-presence-above` | build | 83.7 | 70.2 | -19.5% | 6/6 | faster |
| `grid-mask-both-tiny` | load | 0.9 | 0.866 | -3.8% | 3/6 | no change |
| `grid-mask-both-tiny` | tidy | 4.92 | 5.11 | -4.2% | 4/6 | no change |
| `grid-mask-both-tiny` | attach | 3.36 | 3.31 | +2.4% | 1/6 | no change |
| `grid-mask-both-tiny` | build | 20.6 | 20.1 | -3.9% | 3/6 | no change |
| `grid-mask-both-s` | load | 0.829 | 0.916 | +3.4% | 2/6 | no change |
| `grid-mask-both-s` | tidy | 6.22 | 6.37 | +5.6% | 3/6 | no change |
| `grid-mask-both-s` | attach | 7.99 | 7.63 | -1.7% | 3/6 | no change |
| `grid-mask-both-s` | build | 30.3 | 28.5 | -3.9% | 4/6 | no change |
| `grid-mask-both-below` | load | 0.871 | 0.982 | +7.4% | 1/6 | no change |
| `grid-mask-both-below` | tidy | 14.6 | 13.7 | -2.6% | 4/6 | no change |
| `grid-mask-both-below` | attach | 26.3 | 27 | +4.1% | 1/6 | no change |
| `grid-mask-both-below` | build | 85.9 | 72.6 | -16.0% | 6/6 | faster |
| `grid-mask-both-above` | load | 0.88 | 0.935 | +9.4% | 3/6 | no change |
| `grid-mask-both-above` | tidy | 14.8 | 15.3 | +1.3% | 2/6 | no change |
| `grid-mask-both-above` | attach | 28.1 | 28.2 | -4.5% | 3/6 | no change |
| `grid-mask-both-above` | build | 104 | 68.5 | -34.2% | 6/6 | faster |
| `grid-order-shuffled-tiny` | load | 0.788 | 0.796 | -2.7% | 4/6 | no change |
| `grid-order-shuffled-tiny` | tidy | 4.99 | 5.21 | +0.8% | 3/6 | no change |
| `grid-order-shuffled-tiny` | attach | 2.47 | 2.96 | +5.2% | 2/6 | no change |
| `grid-order-shuffled-tiny` | build | 18 | 13.6 | -20.2% | 6/6 | faster |
| `grid-order-shuffled-s` | load | 0.805 | 0.769 | -4.9% | 5/6 | no change |
| `grid-order-shuffled-s` | tidy | 5.95 | 5.53 | -7.1% | 4/6 | no change |
| `grid-order-shuffled-s` | attach | 5.61 | 5.26 | -2.1% | 3/6 | no change |
| `grid-order-shuffled-s` | build | 26.9 | 20.7 | -21.7% | 6/6 | faster |
| `grid-order-shuffled-below` | load | 0.807 | 0.74 | -9.6% | 4/6 | no change |
| `grid-order-shuffled-below` | tidy | 12.3 | 11.8 | +1.0% | 2/6 | no change |
| `grid-order-shuffled-below` | attach | 18.7 | 18 | -2.2% | 4/6 | no change |
| `grid-order-shuffled-below` | build | 77.3 | 54.9 | -27.2% | 6/6 | faster |
| `grid-order-shuffled-above` | load | 0.856 | 0.891 | -4.6% | 4/6 | no change |
| `grid-order-shuffled-above` | tidy | 14 | 14 | +2.1% | 3/6 | no change |
| `grid-order-shuffled-above` | attach | 20.2 | 19.7 | -1.2% | 4/6 | no change |
| `grid-order-shuffled-above` | build | 70.2 | 53.9 | -24.5% | 6/6 | faster |
| `grid-order-reversed-tiny` | load | 0.668 | 0.838 | +24.8% | 0/6 | slower |
| `grid-order-reversed-tiny` | tidy | 4.88 | 5.52 | +19.1% | 2/6 | no change |
| `grid-order-reversed-tiny` | attach | 2.2 | 2.59 | +14.7% | 1/6 | no change |
| `grid-order-reversed-tiny` | build | 17.2 | 14.9 | -11.8% | 4/6 | no change |
| `grid-order-reversed-s` | load | 0.803 | 0.714 | -2.2% | 4/6 | no change |
| `grid-order-reversed-s` | tidy | 6.05 | 5.55 | -6.4% | 4/6 | no change |
| `grid-order-reversed-s` | attach | 5.46 | 5.55 | -5.0% | 4/6 | no change |
| `grid-order-reversed-s` | build | 27.5 | 20.2 | -20.0% | 6/6 | faster |
| `grid-order-reversed-below` | load | 0.839 | 0.852 | -6.2% | 4/6 | no change |
| `grid-order-reversed-below` | tidy | 12.8 | 14 | +6.6% | 1/6 | no change |
| `grid-order-reversed-below` | attach | 18.8 | 19.1 | +3.7% | 2/6 | no change |
| `grid-order-reversed-below` | build | 72.4 | 57.5 | -17.9% | 6/6 | faster |
| `grid-order-reversed-above` | load | 0.797 | 0.787 | -6.2% | 4/6 | no change |
| `grid-order-reversed-above` | tidy | 14.6 | 13.2 | -8.6% | 6/6 | faster |
| `grid-order-reversed-above` | attach | 21.3 | 20.9 | -1.7% | 3/6 | no change |
| `grid-order-reversed-above` | build | 77.3 | 57.3 | -28.6% | 6/6 | faster |
| `grid-index-shuffled-tiny` | load | 0.706 | 0.745 | +7.5% | 1/6 | no change |
| `grid-index-shuffled-tiny` | tidy | 4.71 | 5.39 | +10.6% | 2/6 | no change |
| `grid-index-shuffled-tiny` | attach | 3.01 | 3.04 | +6.9% | 3/6 | no change |
| `grid-index-shuffled-tiny` | build | 18.3 | 16.2 | -10.4% | 5/6 | no change |
| `grid-index-shuffled-s` | load | 0.74 | 0.957 | +32.3% | 2/6 | no change |
| `grid-index-shuffled-s` | tidy | 5.84 | 6.46 | +10.3% | 2/6 | no change |
| `grid-index-shuffled-s` | attach | 5.88 | 6.21 | +9.0% | 1/6 | no change |
| `grid-index-shuffled-s` | build | 30.2 | 21.7 | -24.5% | 6/6 | faster |
| `grid-index-shuffled-below` | load | 0.714 | 0.87 | +20.4% | 2/6 | no change |
| `grid-index-shuffled-below` | tidy | 17.1 | 12.5 | -24.6% | 6/6 | faster |
| `grid-index-shuffled-below` | attach | 35.7 | 32.6 | -2.0% | 3/6 | no change |
| `grid-index-shuffled-below` | build | 102 | 67.9 | -31.9% | 6/6 | faster |
| `grid-index-shuffled-above` | load | 0.8 | 0.856 | +18.9% | 2/6 | no change |
| `grid-index-shuffled-above` | tidy | 12.8 | 15.4 | +27.6% | 1/6 | no change |
| `grid-index-shuffled-above` | attach | 35.8 | 36.7 | +9.2% | 3/6 | no change |
| `grid-index-shuffled-above` | build | 104 | 74.6 | -29.4% | 6/6 | faster |
| `grid-labels-str-tiny` | load | 0.741 | 0.851 | +31.5% | 1/6 | no change |
| `grid-labels-str-tiny` | tidy | 4.84 | 4.98 | +3.0% | 2/6 | no change |
| `grid-labels-str-tiny` | attach | 1.89 | 1.97 | +0.7% | 2/6 | no change |
| `grid-labels-str-tiny` | build | 16.9 | 13.4 | -19.1% | 6/6 | faster |
| `grid-labels-str-s` | load | 0.786 | 0.815 | +4.1% | 1/6 | no change |
| `grid-labels-str-s` | tidy | 6.62 | 6.02 | +4.2% | 1/6 | no change |
| `grid-labels-str-s` | attach | 6.49 | 6.5 | +2.6% | 3/6 | no change |
| `grid-labels-str-s` | build | 25.1 | 19.7 | -19.5% | 6/6 | faster |
| `grid-labels-str-below` | load | 0.915 | 0.824 | +15.2% | 3/6 | no change |
| `grid-labels-str-below` | tidy | 16.4 | 16 | +9.8% | 2/6 | no change |
| `grid-labels-str-below` | attach | 39 | 42.7 | +8.0% | 1/6 | no change |
| `grid-labels-str-below` | build | 67.3 | 51 | -24.9% | 6/6 | faster |
| `grid-labels-str-above` | load | 0.797 | 0.884 | +15.6% | 2/6 | no change |
| `grid-labels-str-above` | tidy | 17.7 | 16.4 | -7.5% | 3/6 | no change |
| `grid-labels-str-above` | attach | 48.5 | 50.5 | -1.3% | 3/6 | no change |
| `grid-labels-str-above` | build | 68 | 55.1 | -19.2% | 6/6 | faster |
| `grid-bounds-none-tiny` | load | 0.777 | 0.706 | -1.7% | 4/6 | no change |
| `grid-bounds-none-tiny` | tidy | 4.47 | 4.1 | -4.6% | 4/6 | no change |
| `grid-bounds-none-tiny` | attach | 1.87 | 1.68 | -13.2% | 5/6 | no change |
| `grid-bounds-none-tiny` | build | 15.4 | 12.7 | -13.9% | 6/6 | faster |
| `grid-bounds-none-s` | load | 0.718 | 0.864 | +22.3% | 1/6 | no change |
| `grid-bounds-none-s` | tidy | 5.16 | 5.45 | +8.7% | 1/6 | no change |
| `grid-bounds-none-s` | attach | 3.95 | 3.9 | +1.3% | 2/6 | no change |
| `grid-bounds-none-s` | build | 23.5 | 18.7 | -22.2% | 5/6 | no change |
| `grid-bounds-none-below` | load | 0.816 | 0.699 | -6.6% | 3/6 | no change |
| `grid-bounds-none-below` | tidy | 12.5 | 11.2 | -12.0% | 4/6 | no change |
| `grid-bounds-none-below` | attach | 11.9 | 13.4 | +10.5% | 1/6 | no change |
| `grid-bounds-none-below` | build | 69.1 | 50.4 | -25.6% | 6/6 | faster |
| `grid-bounds-none-above` | load | 0.731 | 0.701 | -12.9% | 4/6 | no change |
| `grid-bounds-none-above` | tidy | 12.5 | 12.7 | -9.0% | 4/6 | no change |
| `grid-bounds-none-above` | attach | 13.5 | 12.4 | -3.1% | 3/6 | no change |
| `grid-bounds-none-above` | build | 66 | 52.6 | -17.6% | 6/6 | faster |
| `grid-bounds-scalar-tiny` | load | 0.761 | 0.83 | +1.3% | 3/6 | no change |
| `grid-bounds-scalar-tiny` | tidy | 4.31 | 4.39 | +0.8% | 2/6 | no change |
| `grid-bounds-scalar-tiny` | attach | 1.69 | 1.79 | +12.1% | 2/6 | no change |
| `grid-bounds-scalar-tiny` | build | 15.2 | 13.6 | -13.3% | 5/6 | no change |
| `grid-bounds-scalar-s` | load | 0.791 | 0.852 | +32.7% | 1/6 | no change |
| `grid-bounds-scalar-s` | tidy | 5.14 | 5.37 | -1.8% | 3/6 | no change |
| `grid-bounds-scalar-s` | attach | 3.53 | 3.92 | +13.9% | 3/6 | no change |
| `grid-bounds-scalar-s` | build | 23.3 | 18.5 | -19.1% | 6/6 | faster |
| `grid-bounds-scalar-below` | load | 0.831 | 0.762 | -4.9% | 4/6 | no change |
| `grid-bounds-scalar-below` | tidy | 13.5 | 13.6 | +3.4% | 2/6 | no change |
| `grid-bounds-scalar-below` | attach | 13.1 | 13.9 | +8.8% | 2/6 | no change |
| `grid-bounds-scalar-below` | build | 68.4 | 52.5 | -23.5% | 6/6 | faster |
| `grid-bounds-scalar-above` | load | 0.793 | 0.653 | -12.6% | 5/6 | no change |
| `grid-bounds-scalar-above` | tidy | 14 | 12.7 | -7.8% | 4/6 | no change |
| `grid-bounds-scalar-above` | attach | 14.9 | 14 | -6.4% | 4/6 | no change |
| `grid-bounds-scalar-above` | build | 61.6 | 51.3 | -23.4% | 6/6 | faster |
| `grid-bounds-first-tiny` | load | 0.846 | 0.769 | -10.3% | 4/6 | no change |
| `grid-bounds-first-tiny` | tidy | 4.72 | 5.2 | +6.2% | 2/6 | no change |
| `grid-bounds-first-tiny` | attach | 2.23 | 2.14 | +8.2% | 2/6 | no change |
| `grid-bounds-first-tiny` | build | 16.9 | 13.6 | -16.7% | 6/6 | faster |
| `grid-bounds-first-s` | load | 0.832 | 0.675 | -14.1% | 4/6 | no change |
| `grid-bounds-first-s` | tidy | 5.89 | 4.81 | -15.6% | 4/6 | no change |
| `grid-bounds-first-s` | attach | 4.73 | 4.86 | -0.6% | 3/6 | no change |
| `grid-bounds-first-s` | build | 26.1 | 19.2 | -22.8% | 6/6 | faster |
| `grid-bounds-first-below` | load | 0.783 | 0.779 | +0.6% | 3/6 | no change |
| `grid-bounds-first-below` | tidy | 13 | 13.7 | +9.0% | 1/6 | no change |
| `grid-bounds-first-below` | attach | 13.8 | 14.8 | -1.7% | 3/6 | no change |
| `grid-bounds-first-below` | build | 74 | 60 | -21.9% | 6/6 | faster |
| `grid-bounds-first-above` | load | 0.874 | 0.76 | -11.3% | 4/6 | no change |
| `grid-bounds-first-above` | tidy | 14.2 | 15.2 | +6.6% | 1/6 | no change |
| `grid-bounds-first-above` | attach | 16.5 | 17.5 | +3.9% | 3/6 | no change |
| `grid-bounds-first-above` | build | 74.4 | 57.4 | -23.3% | 6/6 | faster |
| `grid-shift-tiny` | load | 1.07 | 1.04 | -8.2% | 4/6 | no change |
| `grid-shift-tiny` | tidy | 5.08 | 5.16 | +11.0% | 2/6 | no change |
| `grid-shift-tiny` | attach | 2.61 | 2.45 | +2.4% | 3/6 | no change |
| `grid-shift-tiny` | build | 19.7 | 16.8 | -18.4% | 5/6 | no change |
| `grid-shift-s` | load | 0.804 | 1.01 | +21.8% | 1/6 | no change |
| `grid-shift-s` | tidy | 5.77 | 6.04 | +7.5% | 1/6 | no change |
| `grid-shift-s` | attach | 5.41 | 4.95 | -3.7% | 4/6 | no change |
| `grid-shift-s` | build | 28.2 | 23.6 | -17.0% | 6/6 | faster |
| `grid-shift-below` | load | 0.747 | 0.934 | +12.6% | 2/6 | no change |
| `grid-shift-below` | tidy | 14.8 | 14.4 | -1.4% | 4/6 | no change |
| `grid-shift-below` | attach | 19 | 18.8 | +0.6% | 3/6 | no change |
| `grid-shift-below` | build | 86.3 | 73.1 | -15.3% | 6/6 | faster |
| `grid-shift-above` | load | 0.942 | 0.838 | -5.1% | 3/6 | no change |
| `grid-shift-above` | tidy | 13.7 | 13.7 | -9.1% | 4/6 | no change |
| `grid-shift-above` | attach | 21.1 | 19.1 | -5.6% | 5/6 | no change |
| `grid-shift-above` | build | 91.5 | 76.2 | -16.0% | 5/6 | no change |
| `grid-quadratic-tiny` | load | 0.911 | 0.77 | -6.1% | 3/6 | no change |
| `grid-quadratic-tiny` | tidy | 5.35 | 4.65 | -10.1% | 5/6 | no change |
| `grid-quadratic-tiny` | attach | 2.26 | 2.57 | +9.6% | 2/6 | no change |
| `grid-quadratic-tiny` | build | 22.4 | 18.8 | -17.9% | 6/6 | faster |
| `grid-quadratic-s` | load | 0.85 | 0.815 | -9.9% | 4/6 | no change |
| `grid-quadratic-s` | tidy | 5.78 | 6.31 | +4.2% | 3/6 | no change |
| `grid-quadratic-s` | attach | 5.35 | 5.16 | +7.4% | 2/6 | no change |
| `grid-quadratic-s` | build | 34.6 | 25.1 | -29.1% | 6/6 | faster |
| `grid-quadratic-below` | load | 0.86 | 0.893 | +12.8% | 2/6 | no change |
| `grid-quadratic-below` | tidy | 13.6 | 14.3 | +16.6% | 1/6 | no change |
| `grid-quadratic-below` | attach | 17.9 | 19.7 | +12.9% | 1/6 | no change |
| `grid-quadratic-below` | build | 97.5 | 69.5 | -27.7% | 6/6 | faster |
| `grid-quadratic-above` | load | 0.881 | 0.704 | -13.3% | 4/6 | no change |
| `grid-quadratic-above` | tidy | 12.4 | 14.4 | +5.2% | 2/6 | no change |
| `grid-quadratic-above` | attach | 18.2 | 20.8 | +5.4% | 3/6 | no change |
| `grid-quadratic-above` | build | 95 | 91 | -6.2% | 5/6 | no change |
| `grid-domain-binary-tiny` | load | 0.773 | 0.718 | -3.1% | 3/6 | no change |
| `grid-domain-binary-tiny` | tidy | 5.31 | 4.23 | -26.4% | 4/6 | no change |
| `grid-domain-binary-tiny` | attach | 2.39 | 2.5 | +6.2% | 1/6 | no change |
| `grid-domain-binary-tiny` | build | 16.5 | 14.6 | -15.1% | 5/6 | no change |
| `grid-domain-binary-s` | load | 0.819 | 0.747 | -10.3% | 6/6 | faster |
| `grid-domain-binary-s` | tidy | 6.14 | 5.84 | -8.9% | 3/6 | no change |
| `grid-domain-binary-s` | attach | 5.6 | 5.55 | -4.7% | 3/6 | no change |
| `grid-domain-binary-s` | build | 24.4 | 20.3 | -18.4% | 6/6 | faster |
| `grid-domain-binary-below` | load | 0.742 | 0.793 | +10.1% | 2/6 | no change |
| `grid-domain-binary-below` | tidy | 12.6 | 15 | +14.6% | 2/6 | no change |
| `grid-domain-binary-below` | attach | 18.5 | 18.2 | +3.1% | 3/6 | no change |
| `grid-domain-binary-below` | build | 68.7 | 54.8 | -18.2% | 6/6 | faster |
| `grid-domain-binary-above` | load | 0.661 | 0.763 | +21.7% | 1/6 | no change |
| `grid-domain-binary-above` | tidy | 11.8 | 14.3 | +22.4% | 0/6 | slower |
| `grid-domain-binary-above` | attach | 18.9 | 18.7 | -0.2% | 3/6 | no change |
| `grid-domain-binary-above` | build | 63.2 | 51.6 | -19.3% | 4/6 | no change |
| `grid-domain-integer-tiny` | load | 0.757 | 0.718 | -1.4% | 3/6 | no change |
| `grid-domain-integer-tiny` | tidy | 4.84 | 5.2 | +5.9% | 3/6 | no change |
| `grid-domain-integer-tiny` | attach | 2.64 | 2.75 | -8.7% | 4/6 | no change |
| `grid-domain-integer-tiny` | build | 17.6 | 15.7 | -13.9% | 4/6 | no change |
| `grid-domain-integer-s` | load | 0.804 | 0.652 | -11.6% | 3/6 | no change |
| `grid-domain-integer-s` | tidy | 6.44 | 5.54 | -11.4% | 5/6 | no change |
| `grid-domain-integer-s` | attach | 5.56 | 6.11 | +1.0% | 3/6 | no change |
| `grid-domain-integer-s` | build | 26.3 | 21.8 | -25.5% | 5/6 | no change |
| `grid-domain-integer-below` | load | 0.765 | 0.807 | +1.5% | 3/6 | no change |
| `grid-domain-integer-below` | tidy | 13.5 | 15.1 | +7.4% | 2/6 | no change |
| `grid-domain-integer-below` | attach | 17.5 | 17.5 | +5.9% | 2/6 | no change |
| `grid-domain-integer-below` | build | 74.9 | 55.9 | -22.3% | 6/6 | faster |
| `grid-domain-integer-above` | load | 0.817 | 0.814 | -0.4% | 3/6 | no change |
| `grid-domain-integer-above` | tidy | 12.4 | 13.7 | +8.3% | 2/6 | no change |
| `grid-domain-integer-above` | attach | 19.6 | 18.8 | -5.1% | 4/6 | no change |
| `grid-domain-integer-above` | build | 73.8 | 54.3 | -27.6% | 6/6 | faster |
| `grid-grouped-tiny` | load | 1.04 | 1.08 | +2.9% | 3/6 | no change |
| `grid-grouped-tiny` | tidy | 6.88 | 6.39 | -2.4% | 4/6 | no change |
| `grid-grouped-tiny` | attach | 4.42 | 4.16 | -5.8% | 3/6 | no change |
| `grid-grouped-tiny` | build | 23.3 | 17.8 | -24.4% | 6/6 | faster |
| `grid-grouped-s` | load | 1.07 | 0.85 | -17.9% | 6/6 | faster |
| `grid-grouped-s` | tidy | 7.69 | 7.71 | -2.1% | 3/6 | no change |
| `grid-grouped-s` | attach | 7.95 | 7.51 | -6.1% | 4/6 | no change |
| `grid-grouped-s` | build | 35.5 | 23.2 | -32.4% | 6/6 | faster |
| `grid-grouped-below` | load | 1.18 | 1.11 | -2.1% | 3/6 | no change |
| `grid-grouped-below` | tidy | 15.1 | 17.6 | +17.3% | 2/6 | no change |
| `grid-grouped-below` | attach | 23.1 | 25.4 | +4.8% | 1/6 | no change |
| `grid-grouped-below` | build | 90.8 | 64.9 | -29.5% | 6/6 | faster |
| `grid-grouped-above` | load | 1.07 | 1.2 | +20.2% | 2/6 | no change |
| `grid-grouped-above` | tidy | 16.5 | 16.2 | -1.9% | 4/6 | no change |
| `grid-grouped-above` | attach | 26 | 25.3 | -1.7% | 4/6 | no change |
| `grid-grouped-above` | build | 90.5 | 74.1 | -21.8% | 6/6 | faster |
| `grid-aggregate-tiny` | load | 0.856 | 0.78 | -8.8% | 4/6 | no change |
| `grid-aggregate-tiny` | tidy | 4.46 | 4.78 | +0.0% | 3/6 | no change |
| `grid-aggregate-tiny` | attach | 2.16 | 2.62 | +33.2% | 2/6 | no change |
| `grid-aggregate-tiny` | build | 20.5 | 14.8 | -29.5% | 6/6 | faster |
| `grid-aggregate-s` | load | 0.854 | 0.825 | -6.4% | 5/6 | no change |
| `grid-aggregate-s` | tidy | 5.32 | 5.84 | +10.0% | 2/6 | no change |
| `grid-aggregate-s` | attach | 5.94 | 5.08 | -10.1% | 4/6 | no change |
| `grid-aggregate-s` | build | 28.6 | 21.2 | -29.0% | 6/6 | faster |
| `grid-aggregate-below` | load | 0.962 | 0.989 | -0.7% | 3/6 | no change |
| `grid-aggregate-below` | tidy | 13.1 | 14.2 | +11.7% | 2/6 | no change |
| `grid-aggregate-below` | attach | 18.8 | 18.7 | +3.3% | 3/6 | no change |
| `grid-aggregate-below` | build | 77.2 | 62.1 | -20.4% | 6/6 | faster |
| `grid-aggregate-above` | load | 0.848 | 0.743 | -12.1% | 4/6 | no change |
| `grid-aggregate-above` | tidy | 13.3 | 13.3 | -2.8% | 4/6 | no change |
| `grid-aggregate-above` | attach | 19.9 | 17.4 | -11.2% | 4/6 | no change |
| `grid-aggregate-above` | build | 84.5 | 63 | -28.7% | 6/6 | faster |
| `grid-domain-binary-gated-tiny` | load | 0.803 | 0.747 | +0.8% | 2/6 | no change |
| `grid-domain-binary-gated-tiny` | tidy | 5.04 | 4.85 | -2.6% | 4/6 | no change |
| `grid-domain-binary-gated-tiny` | attach | 2.55 | 2.28 | +1.2% | 2/6 | no change |
| `grid-domain-binary-gated-tiny` | build | 24.4 | 17.3 | -31.4% | 6/6 | faster |
| `grid-domain-binary-gated-s` | load | 0.776 | 0.865 | +15.1% | 2/6 | no change |
| `grid-domain-binary-gated-s` | tidy | 5.67 | 5.22 | -5.0% | 5/6 | no change |
| `grid-domain-binary-gated-s` | attach | 5.88 | 5.16 | -15.1% | 5/6 | no change |
| `grid-domain-binary-gated-s` | build | 36.5 | 22.2 | -33.9% | 6/6 | faster |
| `grid-domain-binary-gated-below` | load | 0.794 | 0.915 | +14.4% | 2/6 | no change |
| `grid-domain-binary-gated-below` | tidy | 15.1 | 13.4 | -3.5% | 3/6 | no change |
| `grid-domain-binary-gated-below` | attach | 18.4 | 18.2 | +0.9% | 3/6 | no change |
| `grid-domain-binary-gated-below` | build | 99.6 | 57.7 | -40.6% | 6/6 | faster |
| `grid-domain-binary-gated-above` | load | 0.884 | 0.763 | -11.1% | 5/6 | no change |
| `grid-domain-binary-gated-above` | tidy | 13.1 | 12.9 | -0.2% | 3/6 | no change |
| `grid-domain-binary-gated-above` | attach | 21.1 | 20.5 | +0.0% | 3/6 | no change |
| `grid-domain-binary-gated-above` | build | 95.1 | 63.6 | -31.2% | 6/6 | faster |
| `grid-milp-tiny` | load | 1.18 | 1.22 | +15.7% | 2/6 | no change |
| `grid-milp-tiny` | tidy | 8.65 | 10.1 | +15.4% | 1/6 | no change |
| `grid-milp-tiny` | attach | 5.55 | 5.63 | +14.1% | 2/6 | no change |
| `grid-milp-tiny` | build | 27.2 | 22 | -16.5% | 6/6 | faster |
| `grid-milp-s` | load | 1.23 | 1.2 | +2.3% | 3/6 | no change |
| `grid-milp-s` | tidy | 9.9 | 9.89 | +5.5% | 3/6 | no change |
| `grid-milp-s` | attach | 10.3 | 9.35 | -7.4% | 4/6 | no change |
| `grid-milp-s` | build | 45.7 | 28.6 | -34.8% | 6/6 | faster |
| `grid-milp-below` | load | 1.27 | 1.49 | +39.0% | 1/6 | no change |
| `grid-milp-below` | tidy | 18.2 | 15.9 | -5.2% | 3/6 | no change |
| `grid-milp-below` | attach | 29.5 | 26.7 | -11.7% | 4/6 | no change |
| `grid-milp-below` | build | 136 | 85.1 | -36.9% | 6/6 | faster |
| `grid-milp-above` | load | 0.999 | 1.4 | +20.2% | 3/6 | no change |
| `grid-milp-above` | tidy | 16.6 | 17 | +3.0% | 3/6 | no change |
| `grid-milp-above` | attach | 29.1 | 29.6 | +1.5% | 3/6 | no change |
| `grid-milp-above` | build | 131 | 97.8 | -26.6% | 6/6 | faster |
| `grid-worst-tiny` | load | 1.71 | 1.45 | -15.9% | 4/6 | no change |
| `grid-worst-tiny` | tidy | 9.31 | 7.68 | -15.3% | 5/6 | no change |
| `grid-worst-tiny` | attach | 4.79 | 4.19 | -20.9% | 5/6 | no change |
| `grid-worst-tiny` | build | 58.5 | 38.4 | -30.8% | 6/6 | faster |
| `grid-worst-s` | load | 1.46 | 1.81 | +31.1% | 2/6 | no change |
| `grid-worst-s` | tidy | 8.72 | 8.89 | +2.9% | 2/6 | no change |
| `grid-worst-s` | attach | 8.33 | 8.39 | -5.3% | 4/6 | no change |
| `grid-worst-s` | build | 73.4 | 47.9 | -33.6% | 6/6 | faster |
| `grid-worst-below` | load | 1.81 | 2.01 | -5.9% | 4/6 | no change |
| `grid-worst-below` | tidy | 11.6 | 12.7 | -3.6% | 3/6 | no change |
| `grid-worst-below` | attach | 22.9 | 21.9 | -3.3% | 3/6 | no change |
| `grid-worst-below` | build | 134 | 87.7 | -27.7% | 6/6 | faster |
| `grid-worst-above` | load | 1.74 | 1.77 | +5.1% | 2/6 | no change |
| `grid-worst-above` | tidy | 13.7 | 12.2 | -7.6% | 5/6 | no change |
| `grid-worst-above` | attach | 24.9 | 23.6 | +0.1% | 3/6 | no change |
| `grid-worst-above` | build | 195 | 163 | -12.1% | 6/6 | faster |
| `case-dispatch-s` | load | 1.36 | 1.36 | +1.5% | 3/6 | no change |
| `case-dispatch-s` | tidy | 5.38 | 5.21 | -2.8% | 4/6 | no change |
| `case-dispatch-s` | attach | 2.03 | 1.99 | -4.7% | 4/6 | no change |
| `case-dispatch-s` | build | 22.9 | 17.4 | -24.6% | 6/6 | faster |
| `case-nodal-s` | load | 1.33 | 1.33 | -1.1% | 3/6 | no change |
| `case-nodal-s` | tidy | 5.73 | 6.21 | +9.8% | 2/6 | no change |
| `case-nodal-s` | attach | 3.68 | 4.06 | +9.6% | 2/6 | no change |
| `case-nodal-s` | build | 25.9 | 21.5 | -15.9% | 6/6 | faster |
| `case-transport-s` | load | 2.07 | 2.05 | -16.6% | 4/6 | no change |
| `case-transport-s` | tidy | 11.2 | 10.5 | -6.0% | 4/6 | no change |
| `case-transport-s` | attach | 8.2 | 7.74 | -9.2% | 4/6 | no change |
| `case-transport-s` | build | 39.3 | 30.6 | -23.8% | 6/6 | faster |
| `case-storage-s` | load | 1.89 | 1.86 | +6.3% | 2/6 | no change |
| `case-storage-s` | tidy | 7.81 | 6.79 | -11.7% | 4/6 | no change |
| `case-storage-s` | attach | 2.16 | 2.03 | -0.9% | 3/6 | no change |
| `case-storage-s` | build | 51 | 32.4 | -34.3% | 6/6 | faster |
| `case-fleet-s` | load | 2.42 | 2.94 | +18.0% | 2/6 | no change |
| `case-fleet-s` | tidy | 5.2 | 5.69 | +21.6% | 1/6 | no change |
| `case-fleet-s` | attach | 1.51 | 1.57 | -3.4% | 3/6 | no change |
| `case-fleet-s` | build | 100 | 42.2 | -58.4% | 6/6 | faster |
| `case-profiled-s` | load | 1.22 | 1.42 | +17.3% | 1/6 | no change |
| `case-profiled-s` | tidy | 14.5 | 13 | -1.2% | 3/6 | no change |
| `case-profiled-s` | attach | 9.26 | 9.95 | +13.7% | 2/6 | no change |
| `case-profiled-s` | build | 24.4 | 23.2 | -9.6% | 4/6 | no change |
| `port-dispatch` | load | 0.046 | 0.0422 | +5.0% | 3/6 | no change |
| `port-dispatch` | tidy | 2.07 | 1.94 | -2.4% | 3/6 | no change |
| `port-dispatch` | attach | 1.77 | 1.6 | -3.0% | 3/6 | no change |
| `port-dispatch` | build | 12.7 | 11.1 | -8.1% | 4/6 | no change |
| `port-facility_location` | load | 0.0458 | 0.0459 | -5.6% | 3/6 | no change |
| `port-facility_location` | tidy | 2.09 | 1.91 | -17.2% | 5/6 | no change |
| `port-facility_location` | attach | 1.23 | 1.29 | +2.8% | 2/6 | no change |
| `port-facility_location` | build | 17.8 | 14 | -20.3% | 6/6 | faster |
| `port-genx_piecewise_fuel` | load | 0.116 | 0.106 | -3.2% | 3/6 | no change |
| `port-genx_piecewise_fuel` | tidy | 9.61 | 6.38 | -26.4% | 4/6 | no change |
| `port-genx_piecewise_fuel` | attach | 10.7 | 9.94 | -7.6% | 5/6 | no change |
| `port-genx_piecewise_fuel` | build | 135 | 99.6 | -28.4% | 6/6 | faster |
| `port-monthly_budget` | load | 0.0514 | 0.0494 | -1.5% | 3/6 | no change |
| `port-monthly_budget` | tidy | 3.3 | 3.3 | +4.9% | 2/6 | no change |
| `port-monthly_budget` | attach | 2.59 | 2.95 | +2.1% | 3/6 | no change |
| `port-monthly_budget` | build | 17.6 | 14.7 | -19.6% | 5/6 | no change |
| `port-multi_period` | load | 0.0441 | 0.0497 | +9.4% | 2/6 | no change |
| `port-multi_period` | tidy | 2.66 | 2.97 | +11.5% | 2/6 | no change |
| `port-multi_period` | attach | 3.14 | 3.47 | +15.8% | 1/6 | no change |
| `port-multi_period` | build | 17.6 | 15.7 | -12.8% | 6/6 | faster |
| `port-osemosys_utopia` | load | 0.0846 | 0.0917 | -4.8% | 3/6 | no change |
| `port-osemosys_utopia` | tidy | 6.99 | 7.04 | -17.0% | 4/6 | no change |
| `port-osemosys_utopia` | attach | 19.7 | 18.4 | +3.2% | 3/6 | no change |
| `port-osemosys_utopia` | build | 76.8 | 49.9 | -41.9% | 6/6 | faster |
| `port-piecewise` | load | 0.0693 | 0.0592 | -27.6% | 4/6 | no change |
| `port-piecewise` | tidy | 2.7 | 3.2 | +17.8% | 2/6 | no change |
| `port-piecewise` | attach | 68.4 | 65.9 | +0.2% | 2/6 | no change |
| `port-piecewise` | build | 32.2 | 20.2 | -29.9% | 6/6 | faster |
| `port-piecewise_conversion` | load | 0.0725 | 0.0641 | -16.0% | 5/6 | no change |
| `port-piecewise_conversion` | tidy | 4.94 | 5.14 | -0.6% | 3/6 | no change |
| `port-piecewise_conversion` | attach | 6.29 | 5.52 | -3.5% | 3/6 | no change |
| `port-piecewise_conversion` | build | 55.8 | 37.3 | -35.2% | 6/6 | faster |
| `port-piecewise_lp` | load | 0.0527 | 0.0678 | +30.4% | 1/6 | no change |
| `port-piecewise_lp` | tidy | 2.63 | 2.97 | +10.7% | 2/6 | no change |
| `port-piecewise_lp` | attach | 56.6 | 58.7 | +2.4% | 2/6 | no change |
| `port-piecewise_lp` | build | 50.2 | 38.8 | -23.3% | 6/6 | faster |
| `port-piecewise_ragged` | load | 0.0607 | 0.0612 | -0.8% | 3/6 | no change |
| `port-piecewise_ragged` | tidy | 2.38 | 3.05 | +13.3% | 2/6 | no change |
| `port-piecewise_ragged` | attach | 82.1 | 87 | +7.0% | 2/6 | no change |
| `port-piecewise_ragged` | build | 43 | 27.5 | -31.0% | 6/6 | faster |
| `port-pypsa_ac_dc` | load | 0.112 | 0.0988 | -15.5% | 5/6 | no change |
| `port-pypsa_ac_dc` | tidy | 9.42 | 10.5 | +13.2% | 1/6 | no change |
| `port-pypsa_ac_dc` | attach | 12 | 14.4 | +10.1% | 1/6 | no change |
| `port-pypsa_ac_dc` | build | 68.1 | 41.4 | -40.2% | 6/6 | faster |
| `port-pypsa_committable_extendable` | load | 0.0596 | 0.0594 | -10.4% | 5/6 | no change |
| `port-pypsa_committable_extendable` | tidy | 2.62 | 2.66 | -12.2% | 5/6 | no change |
| `port-pypsa_committable_extendable` | attach | 2.09 | 2.15 | +1.3% | 3/6 | no change |
| `port-pypsa_committable_extendable` | build | 39.5 | 27.4 | -28.7% | 6/6 | faster |
| `port-pypsa_cvar` | load | 0.0698 | 0.063 | -11.7% | 3/6 | no change |
| `port-pypsa_cvar` | tidy | 3.64 | 3.58 | +1.5% | 3/6 | no change |
| `port-pypsa_cvar` | attach | 1.86 | 1.92 | +10.7% | 3/6 | no change |
| `port-pypsa_cvar` | build | 38.7 | 26.5 | -31.9% | 6/6 | faster |
| `port-pypsa_cyclic_storage` | load | 0.0883 | 0.0906 | -7.4% | 4/6 | no change |
| `port-pypsa_cyclic_storage` | tidy | 7.92 | 7.41 | -5.2% | 4/6 | no change |
| `port-pypsa_cyclic_storage` | attach | 8.79 | 8.42 | -2.9% | 3/6 | no change |
| `port-pypsa_cyclic_storage` | build | 56.3 | 39.9 | -29.3% | 6/6 | faster |
| `port-pypsa_energy_sum` | load | 0.0627 | 0.056 | -8.7% | 5/6 | no change |
| `port-pypsa_energy_sum` | tidy | 4.02 | 3.55 | -11.7% | 4/6 | no change |
| `port-pypsa_energy_sum` | attach | 4.74 | 3.93 | -15.3% | 6/6 | faster |
| `port-pypsa_energy_sum` | build | 30.5 | 21.4 | -30.5% | 6/6 | faster |
| `port-pypsa_fixed` | load | 0.0773 | 0.064 | -22.9% | 4/6 | no change |
| `port-pypsa_fixed` | tidy | 4.17 | 3.99 | -7.4% | 4/6 | no change |
| `port-pypsa_fixed` | attach | 4.78 | 4.81 | +1.1% | 3/6 | no change |
| `port-pypsa_fixed` | build | 38.6 | 24.4 | -35.8% | 6/6 | faster |
| `port-pypsa_global_limits` | load | 0.0865 | 0.0976 | +26.7% | 1/6 | no change |
| `port-pypsa_global_limits` | tidy | 7.2 | 7.77 | +5.1% | 2/6 | no change |
| `port-pypsa_global_limits` | attach | 8.95 | 9.54 | +13.1% | 2/6 | no change |
| `port-pypsa_global_limits` | build | 59.7 | 34.3 | -41.3% | 6/6 | faster |
| `port-pypsa_growth_limit` | load | 0.0719 | 0.0762 | +9.1% | 2/6 | no change |
| `port-pypsa_growth_limit` | tidy | 5.71 | 5.98 | +5.4% | 2/6 | no change |
| `port-pypsa_growth_limit` | attach | 7.44 | 8.18 | +0.0% | 3/6 | no change |
| `port-pypsa_growth_limit` | build | 31.2 | 24.9 | -21.1% | 6/6 | faster |
| `port-pypsa_kvl` | load | 0.0732 | 0.0897 | +32.2% | 2/6 | no change |
| `port-pypsa_kvl` | tidy | 6.19 | 5.31 | -16.8% | 5/6 | no change |
| `port-pypsa_kvl` | attach | 7.47 | 8.09 | +2.3% | 3/6 | no change |
| `port-pypsa_kvl` | build | 25.9 | 17.4 | -33.4% | 6/6 | faster |
| `port-pypsa_linearized_uc` | load | 0.0627 | 0.0628 | -3.2% | 4/6 | no change |
| `port-pypsa_linearized_uc` | tidy | 2.46 | 2.19 | -7.5% | 4/6 | no change |
| `port-pypsa_linearized_uc` | attach | 1.61 | 1.59 | +13.3% | 2/6 | no change |
| `port-pypsa_linearized_uc` | build | 43.5 | 28.5 | -34.6% | 6/6 | faster |
| `port-pypsa_link_delay` | load | 0.0627 | 0.0654 | -5.4% | 5/6 | no change |
| `port-pypsa_link_delay` | tidy | 5.14 | 3.85 | -19.7% | 5/6 | no change |
| `port-pypsa_link_delay` | attach | 6.19 | 5.87 | -16.7% | 4/6 | no change |
| `port-pypsa_link_delay` | build | 19.2 | 14.8 | -21.6% | 6/6 | faster |
| `port-pypsa_losses` | load | 0.0799 | 0.0915 | +11.3% | 1/6 | no change |
| `port-pypsa_losses` | tidy | 5.79 | 5.85 | -1.9% | 3/6 | no change |
| `port-pypsa_losses` | attach | 8.75 | 8.4 | -3.7% | 4/6 | no change |
| `port-pypsa_losses` | build | 57.9 | 41 | -31.2% | 6/6 | faster |
| `port-pypsa_min_up_down` | load | 0.0661 | 0.0568 | -8.2% | 5/6 | no change |
| `port-pypsa_min_up_down` | tidy | 2.49 | 2.55 | -1.2% | 4/6 | no change |
| `port-pypsa_min_up_down` | attach | 1.92 | 1.94 | -1.6% | 3/6 | no change |
| `port-pypsa_min_up_down` | build | 62.7 | 39.1 | -37.3% | 6/6 | faster |
| `port-pypsa_mixed_cycling` | load | 0.0639 | 0.0843 | +35.9% | 1/6 | no change |
| `port-pypsa_mixed_cycling` | tidy | 4.94 | 4.37 | +4.4% | 2/6 | no change |
| `port-pypsa_mixed_cycling` | attach | 6.55 | 5.37 | -12.5% | 4/6 | no change |
| `port-pypsa_mixed_cycling` | build | 48.7 | 34.2 | -31.7% | 6/6 | faster |
| `port-pypsa_modular` | load | 0.0657 | 0.047 | -27.1% | 6/6 | faster |
| `port-pypsa_modular` | tidy | 3.18 | 3.04 | -11.3% | 4/6 | no change |
| `port-pypsa_modular` | attach | 2.96 | 3.49 | +6.4% | 1/6 | no change |
| `port-pypsa_modular` | build | 27.7 | 19.9 | -29.4% | 5/6 | no change |
| `port-pypsa_multi_period` | load | 0.0621 | 0.0625 | -0.3% | 3/6 | no change |
| `port-pypsa_multi_period` | tidy | 3.69 | 3.65 | -4.1% | 4/6 | no change |
| `port-pypsa_multi_period` | attach | 3.68 | 4.05 | +10.9% | 1/6 | no change |
| `port-pypsa_multi_period` | build | 21.2 | 19.7 | -11.2% | 6/6 | faster |
| `port-pypsa_multilink` | load | 0.0577 | 0.0559 | -3.7% | 3/6 | no change |
| `port-pypsa_multilink` | tidy | 3.22 | 3.49 | +12.9% | 1/6 | no change |
| `port-pypsa_multilink` | attach | 3.21 | 2.82 | -16.4% | 5/6 | no change |
| `port-pypsa_multilink` | build | 15.4 | 13.1 | -14.9% | 6/6 | faster |
| `port-pypsa_ramp` | load | 0.0801 | 0.071 | -25.3% | 4/6 | no change |
| `port-pypsa_ramp` | tidy | 4.62 | 5.5 | +23.7% | 2/6 | no change |
| `port-pypsa_ramp` | attach | 6.18 | 6.05 | -7.9% | 4/6 | no change |
| `port-pypsa_ramp` | build | 38.1 | 27.6 | -24.3% | 6/6 | faster |
| `port-pypsa_spill` | load | 0.075 | 0.0713 | +1.7% | 3/6 | no change |
| `port-pypsa_spill` | tidy | 4.24 | 4.72 | +8.7% | 2/6 | no change |
| `port-pypsa_spill` | attach | 6.33 | 6.29 | -1.5% | 3/6 | no change |
| `port-pypsa_spill` | build | 48.9 | 33.5 | -33.7% | 6/6 | faster |
| `port-pypsa_stochastic` | load | 0.0521 | 0.0605 | +33.7% | 2/6 | no change |
| `port-pypsa_stochastic` | tidy | 3.27 | 2.57 | -21.7% | 5/6 | no change |
| `port-pypsa_stochastic` | attach | 1.97 | 1.63 | -14.2% | 3/6 | no change |
| `port-pypsa_stochastic` | build | 19 | 15.3 | -21.7% | 6/6 | faster |
| `port-pypsa_storage` | load | 0.0888 | 0.0987 | +16.5% | 2/6 | no change |
| `port-pypsa_storage` | tidy | 7.01 | 6.96 | -4.9% | 3/6 | no change |
| `port-pypsa_storage` | attach | 8.97 | 8.53 | -5.3% | 6/6 | faster |
| `port-pypsa_storage` | build | 72.5 | 45.8 | -36.5% | 6/6 | faster |
| `port-pypsa_store` | load | 0.0779 | 0.0627 | -7.7% | 3/6 | no change |
| `port-pypsa_store` | tidy | 5.35 | 4.98 | -5.7% | 4/6 | no change |
| `port-pypsa_store` | attach | 4.82 | 4.73 | -8.0% | 4/6 | no change |
| `port-pypsa_store` | build | 47.2 | 34 | -34.9% | 6/6 | faster |
| `port-pypsa_transport` | load | 0.0692 | 0.0656 | -12.5% | 4/6 | no change |
| `port-pypsa_transport` | tidy | 5.06 | 4.71 | -6.7% | 4/6 | no change |
| `port-pypsa_transport` | attach | 6.33 | 6.4 | +1.6% | 3/6 | no change |
| `port-pypsa_transport` | build | 18.8 | 14.3 | -22.7% | 6/6 | faster |
| `port-pypsa_unit_commitment` | load | 0.0661 | 0.0672 | +12.0% | 3/6 | no change |
| `port-pypsa_unit_commitment` | tidy | 2.74 | 2.5 | -2.5% | 4/6 | no change |
| `port-pypsa_unit_commitment` | attach | 1.68 | 1.69 | -5.2% | 4/6 | no change |
| `port-pypsa_unit_commitment` | build | 61.9 | 102 | +68.5% | 0/6 | slower |
| `port-reserves` | load | 0.0982 | 0.103 | +5.4% | 3/6 | no change |
| `port-reserves` | tidy | 8.98 | 8.48 | -8.0% | 4/6 | no change |
| `port-reserves` | attach | 11.1 | 10.8 | -1.8% | 3/6 | no change |
| `port-reserves` | build | 51.3 | 27 | -45.1% | 6/6 | faster |
| `port-stigler_diet` | load | 0.0411 | 0.0359 | -7.3% | 4/6 | no change |
| `port-stigler_diet` | tidy | 1.7 | 1.7 | +11.9% | 2/6 | no change |
| `port-stigler_diet` | attach | 1.14 | 1.08 | +5.5% | 2/6 | no change |
| `port-stigler_diet` | build | 11.2 | 9.34 | -23.2% | 5/6 | no change |
| `port-storage` | load | 0.0552 | 0.0484 | -10.5% | 5/6 | no change |
| `port-storage` | tidy | 1.68 | 1.65 | -1.2% | 3/6 | no change |
| `port-storage` | attach | 1.13 | 1.17 | -2.9% | 3/6 | no change |
| `port-storage` | build | 22.7 | 19.3 | -17.0% | 6/6 | faster |
| `port-telephone_routing` | load | 0.0495 | 0.0504 | -3.8% | 4/6 | no change |
| `port-telephone_routing` | tidy | 3.19 | 3.71 | +21.7% | 1/6 | no change |
| `port-telephone_routing` | attach | 2.89 | 2.72 | -5.5% | 3/6 | no change |
| `port-telephone_routing` | build | 17.2 | 13.5 | -26.3% | 6/6 | faster |
| `port-transport` | load | 0.0683 | 0.0677 | +4.5% | 3/6 | no change |
| `port-transport` | tidy | 4.44 | 4.7 | +4.0% | 2/6 | no change |
| `port-transport` | attach | 5.68 | 5.02 | -6.9% | 4/6 | no change |
| `port-transport` | build | 18.2 | 14.1 | -20.7% | 6/6 | faster |
| `port-transport_dantzig` | load | 0.0503 | 0.0443 | -11.6% | 4/6 | no change |
| `port-transport_dantzig` | tidy | 2.02 | 2.3 | +15.6% | 2/6 | no change |
| `port-transport_dantzig` | attach | 1.3 | 1.39 | +5.6% | 3/6 | no change |
| `port-transport_dantzig` | build | 14.6 | 12.4 | -15.0% | 5/6 | no change |
| `port-transport_modes` | load | 0.0535 | 0.0539 | +0.9% | 3/6 | no change |
| `port-transport_modes` | tidy | 3.17 | 2.89 | +1.4% | 3/6 | no change |
| `port-transport_modes` | attach | 2.41 | 2.32 | -5.1% | 5/6 | no change |
| `port-transport_modes` | build | 16.5 | 12.8 | -23.6% | 6/6 | faster |
| `port-transport_pwl` | load | 0.0566 | 0.0667 | +18.8% | 1/6 | no change |
| `port-transport_pwl` | tidy | 3.24 | 2.86 | -5.4% | 5/6 | no change |
| `port-transport_pwl` | attach | 5.74 | 5.54 | -4.6% | 4/6 | no change |
| `port-transport_pwl` | build | 44.2 | 27.2 | -39.3% | 6/6 | faster |
| `port-tsp_mtz` | load | 0.0863 | 0.058 | -37.5% | 4/6 | no change |
| `port-tsp_mtz` | tidy | 3.84 | 3.88 | -4.3% | 3/6 | no change |
| `port-tsp_mtz` | attach | 4.2 | 4.34 | +0.0% | 3/6 | no change |
| `port-tsp_mtz` | build | 29.2 | 22.8 | -19.5% | 5/6 | no change |

505 no change, 148 faster, 7 slower. With nothing changed, about 20.6 of these 660 phases read faster or slower.
