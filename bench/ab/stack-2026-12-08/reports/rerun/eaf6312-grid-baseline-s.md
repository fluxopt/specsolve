A/B: base `eaf6312` (`eaf6312a`) against head `a21059d` (`a21059dc`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.60 before, 1.72 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-baseline-s` | 24000 | 12000 | 39.8 | 38.9 | -1.0% | 7/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-baseline-s` | load | 0.814 | 0.846 | -2.7% | 6/12 | no change |
| `grid-baseline-s` | tidy | 7.17 | 6.99 | -6.0% | 8/12 | no change |
| `grid-baseline-s` | attach | 5.42 | 5.92 | -1.1% | 7/12 | no change |
| `grid-baseline-s` | build | 26 | 26 | +0.2% | 6/12 | no change |

4 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
