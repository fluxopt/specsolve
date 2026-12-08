A/B: base `eaf6312` (`eaf6312a`) against head `a21059d` (`a21059dc`).
What is counted: `sps.build` wall time, warm, a fresh process per side per round; 12 rounds per side, ABBA. The values are medians; the change is the median paired ratio.
Machine: 4 cores, 3.12.16, polars 2.2.0; load average 1.74 before, 1.62 after.

| cell | columns | rows | base ms | head ms | change | head lower in | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| `grid-domain-binary-gated-above` | 260000 | 260000 | 134 | 136 | +1.1% | 5/12 | no change |

1 no change. With nothing changed, a cell reads faster or slower 3.9% of the time at 12 rounds: about 0.0 of these 1. Re-run a lone verdict with `-k` and more rounds.

Where the time went: each phase's median ms, its median paired ratio and its verdict, as above.

| cell | phase | base ms | head ms | change | head lower in | verdict |
|---|---|--:|--:|--:|--:|---|
| `grid-domain-binary-gated-above` | load | 0.968 | 0.891 | -11.2% | 7/12 | no change |
| `grid-domain-binary-gated-above` | tidy | 14.6 | 15.6 | +5.3% | 4/12 | no change |
| `grid-domain-binary-gated-above` | attach | 19.7 | 18.7 | -9.4% | 8/12 | no change |
| `grid-domain-binary-gated-above` | build | 97.9 | 99 | +1.8% | 5/12 | no change |

4 no change. With nothing changed, about 0.2 of these 4 phases read faster or slower.
