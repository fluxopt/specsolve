A/B: base `eaf6312` (`eaf6312a`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.55 before, 1.98 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `port-pypsa_unit_commitment` | 32 | 36 | 65.5 | 40.6 | -35.1% | 12/12 | faster |

1 faster. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `port-pypsa_unit_commitment` | load | 0.0786 | 0.0685 | -18.8% | 11/12 | faster |
| `port-pypsa_unit_commitment` | tidy | 2.44 | 2.46 | -0.1% | 6/12 | no change |
| `port-pypsa_unit_commitment` | attach | 1.58 | 1.8 | +8.4% | 5/12 | no change |
| `port-pypsa_unit_commitment` | build | 61.2 | 36.2 | -37.7% | 12/12 | faster |

2 faster, 2 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
