A/B: base `eaf6312` (`eaf6312a`) against head `a21059d` (`a21059dc`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.72 before, 2.19 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-baseline-above` | 260000 | 130000 | 113 | 110 | -2.6% | 8/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-baseline-above` | load | 0.913 | 0.937 | +6.1% | 5/12 | no change |
| `grid-baseline-above` | tidy | 15 | 14.5 | -6.2% | 8/12 | no change |
| `grid-baseline-above` | attach | 21.6 | 19.9 | -7.4% | 10/12 | faster |
| `grid-baseline-above` | build | 74.9 | 73.8 | -0.4% | 6/12 | no change |

3 no change, 1 faster. With nothing changed, about 0.2 of these 4 phases read faster or slower.
