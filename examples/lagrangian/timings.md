| regions | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | whole model | 132 × 108 | 1 | 1 | 0.064 | 0.055 | 0.000 | 0.002 | 0.120 | — |
| 3 | Lagrangian | 132 × 108 | 5 | 155 | 2.196 | 1.508 | 0.094 | 0.678 | 4.476 | 3.3% |
| 6 | whole model | 258 × 216 | 1 | 1 | 0.031 | 0.055 | 0.000 | 0.000 | 0.087 | — |
| 6 | Lagrangian | 258 × 216 | 8 | 480 | 6.103 | 5.184 | 0.240 | 2.136 | 13.663 | 0.3% |

Seconds, the median of 1 run(s) after one warm-up, seed 0, base commit `27ad0000`, HiGHS on one thread for every model, every integer program solved to a gap of zero, load average 88.80 when the run started.
