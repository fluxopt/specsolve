A/B: base `8eee380` (`8eee3801`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.56 before, 1.60 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `case-profiled-s` | 120000 | 10000 | 53.2 | 52.5 | +3.3% | 5/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `case-profiled-s` | load | 1.43 | 1.4 | -2.9% | 8/12 | no change |
| `case-profiled-s` | tidy | 15.7 | 16.3 | +2.3% | 3/12 | no change |
| `case-profiled-s` | attach | 10.6 | 10.3 | -2.3% | 6/12 | no change |
| `case-profiled-s` | build | 24.1 | 25.3 | +2.9% | 5/12 | no change |

4 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
