A/B: base `8eee380` (`8eee3801`) against head `6a33679` (`6a336791`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 0.72 before, 1.61 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `port-piecewise` | 30 | 21 | 90.4 | 86.9 | -3.6% | 8/12 | no change |
| `port-piecewise_conversion` | 57 | 54 | 43.1 | 45 | +2.9% | 3/12 | no change |
| `port-piecewise_lp` | 12 | 27 | 87 | 91.6 | +2.8% | 5/12 | no change |
| `port-piecewise_ragged` | 45 | 30 | 118 | 122 | +1.4% | 3/12 | no change |

4 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.2 of these 4. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `port-piecewise` | load | 0.0658 | 0.0641 | +1.7% | 6/12 | no change |
| `port-piecewise` | tidy | 2.89 | 2.44 | -6.5% | 7/12 | no change |
| `port-piecewise` | attach | 65.3 | 64.3 | -3.1% | 8/12 | no change |
| `port-piecewise` | build | 21 | 20 | -5.2% | 9/12 | no change |
| `port-piecewise_conversion` | load | 0.0646 | 0.0737 | +18.3% | 2/12 | slower |
| `port-piecewise_conversion` | tidy | 4.34 | 4.32 | +0.9% | 6/12 | no change |
| `port-piecewise_conversion` | attach | 5.65 | 5.63 | +10.2% | 5/12 | no change |
| `port-piecewise_conversion` | build | 32.9 | 36 | +9.2% | 4/12 | no change |
| `port-piecewise_lp` | load | 0.0584 | 0.0665 | +10.5% | 3/12 | no change |
| `port-piecewise_lp` | tidy | 2.73 | 2.84 | +5.4% | 4/12 | no change |
| `port-piecewise_lp` | attach | 51.2 | 53.2 | +5.7% | 4/12 | no change |
| `port-piecewise_lp` | build | 33.2 | 35 | +0.4% | 5/12 | no change |
| `port-piecewise_ragged` | load | 0.0594 | 0.0616 | -3.5% | 6/12 | no change |
| `port-piecewise_ragged` | tidy | 2.75 | 3.09 | +2.8% | 5/12 | no change |
| `port-piecewise_ragged` | attach | 86 | 89.9 | +3.2% | 4/12 | no change |
| `port-piecewise_ragged` | build | 28.2 | 29.7 | +0.7% | 6/12 | no change |

15 no change, 1 slower. With nothing changed, about 0.6 of these 16 phases read faster or slower.
