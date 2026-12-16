| size | blocks | written | rows × cols | build | write | other specsolve | outside specsolve | total | .dec MB |
|---|---|---|---|---|---|---|---|---|---|
| 35,040 | 0 | .mps | 105,121 × 140,161 | 0.045 | 0.161 | 0.000 | 0.001 | 0.207 | — |
| 35,040 | 1,460 | .mps + .dec | 105,121 × 140,161 | 0.054 | 0.259 | 0.000 | 0.001 | 0.314 | 1.8 |
| 140,160 | 0 | .mps | 420,481 × 560,641 | 0.399 | 1.188 | 0.000 | 0.001 | 1.589 | — |
| 140,160 | 5,840 | .mps + .dec | 420,481 × 560,641 | 0.312 | 1.930 | 0.000 | 0.001 | 2.243 | 7.8 |

Base commit `9d3139f`; no solver; one block per 24 snapshots; numbered names; median of 1 after one warm-up; load average 15.85 at the start; Python 3.12.16.
