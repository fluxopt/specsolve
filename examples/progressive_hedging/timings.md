| size | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | whole model | 18 × 20 | 1 | 1 | 0.0216 | 0.000503 | 0.000422 | 6.1e-05 | 0.0226 |  |
| 2 | progressive hedging | 18 × 20 | 5 | 113 | 1.15 | 0.04 | 0.0319 | 0.0642 | 1.29 | 0.05% |
| 4 | whole model | 36 × 38 | 1 | 1 | 0.0225 | 0.000539 | 0.00041 | 5.79e-05 | 0.0235 |  |
| 4 | progressive hedging | 36 × 38 | 9 | 275 | 2.94 | 0.0983 | 0.0773 | 0.152 | 3.26 | 0.51% |

Seconds, median of 1 after one warm-up, seed 0. highs, one thread. Commit 79e8426, load average 2.37 at the start. The loop runs serially, stops when the copies agree to 0.05 MW or after 300 iterations, and solves the whole model with its capacity fixed once an iteration for its upper bound.
