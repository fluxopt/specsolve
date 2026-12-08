A/B: base `8eee380` (`8eee3801`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 0.33 before, 0.72 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | 24 | 12 | 23.7 | 20.8 | -5.3% | 6/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-baseline-tiny` | load | 0.799 | 0.732 | -2.6% | 7/12 | no change |
| `grid-baseline-tiny` | tidy | 5.3 | 5.28 | +0.4% | 6/12 | no change |
| `grid-baseline-tiny` | attach | 2.17 | 1.93 | +2.3% | 6/12 | no change |
| `grid-baseline-tiny` | build | 14.9 | 13.4 | -10.6% | 10/12 | faster |

3 no change, 1 faster. With nothing changed, about 0.2 of these 4 phases read faster or slower.
