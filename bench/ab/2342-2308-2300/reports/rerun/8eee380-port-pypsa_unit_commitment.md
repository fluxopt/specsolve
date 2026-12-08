A/B: base `8eee380` (`8eee3801`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.32 before, 1.60 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `port-pypsa_unit_commitment` | 32 | 36 | 40.8 | 41.6 | -2.2% | 8/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `port-pypsa_unit_commitment` | load | 0.0576 | 0.0627 | -6.8% | 7/12 | no change |
| `port-pypsa_unit_commitment` | tidy | 2.2 | 2.23 | +2.2% | 5/12 | no change |
| `port-pypsa_unit_commitment` | attach | 1.9 | 1.67 | -2.6% | 7/12 | no change |
| `port-pypsa_unit_commitment` | build | 36.7 | 37.8 | -2.0% | 8/12 | no change |

4 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
