A/B: base `eaf6312` (`eaf6312a`) against head `a21059d` (`a21059dc`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 2.19 before, 1.92 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-shift-tiny` | 24 | 12 | 24.2 | 26.2 | +7.8% | 5/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-shift-tiny` | load | 0.752 | 0.973 | +23.4% | 2/12 | slower |
| `grid-shift-tiny` | tidy | 4.81 | 5.31 | -0.4% | 6/12 | no change |
| `grid-shift-tiny` | attach | 2.11 | 2.07 | +8.1% | 4/12 | no change |
| `grid-shift-tiny` | build | 16.2 | 17.8 | +10.1% | 3/12 | no change |

1 slower, 3 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
