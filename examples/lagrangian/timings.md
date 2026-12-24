| regions | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | whole model | 132 × 108 | 1 | 1 | 0.030 | 0.034 | 0.000 | 0.000 | 0.064 | — |
| 3 | Lagrangian | 132 × 108 | 5 | 155 | 1.521 | 0.953 | 0.041 | 0.457 | 2.971 | 3.3% |
| 6 | whole model | 258 × 216 | 1 | 1 | 0.032 | 0.041 | 0.000 | 0.000 | 0.074 | — |
| 6 | Lagrangian | 258 × 216 | 8 | 480 | 4.283 | 3.300 | 0.132 | 1.524 | 9.238 | 0.3% |
| 12 | whole model | 510 × 432 | 1 | 1 | 0.031 | 0.084 | 0.000 | 0.000 | 0.116 | — |
| 12 | Lagrangian | 510 × 432 | 14 | 840 | 8.135 | 8.701 | 0.249 | 2.908 | 19.993 | 0.0% |
| 24 | whole model | 1014 × 864 | 1 | 1 | 0.037 | 3.964 | 0.001 | 0.000 | 4.000 | — |
| 24 | Lagrangian | 1014 × 864 | 26 | 1560 | 16.021 | 18.337 | 0.498 | 5.869 | 40.725 | 33.2% |
| 48 | whole model | 2022 × 1728 | 1 | 1 | 0.043 | 0.807 | 0.000 | 0.000 | 0.849 | — |
| 48 | Lagrangian | 2022 × 1728 | 50 | 3000 | 31.377 | 37.839 | 0.999 | 12.013 | 82.228 | 0.4% |

Seconds, the median of 3 run(s) after one warm-up, seed 0, base commit `ceb3376c`, HiGHS on one thread for every model, every integer program solved to a gap of zero, load average 1.33 when the run started.
