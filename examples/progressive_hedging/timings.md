| size | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | whole model | 18 × 20 | 1 | 1 | 0.0206 | 0.00166 | 0.000298 | 4.32e-05 | 0.0226 |  |
| 2 | progressive hedging | 9 × 11 | 6 | 50 | 0.614 | 0.0486 | 0.0138 | 0.025 | 0.701 | 0.56% |
| 8 | whole model | 72 × 74 | 1 | 1 | 0.057 | 0.0062 | 0.000484 | 5.1e-05 | 0.0638 |  |
| 8 | progressive hedging | 9 × 11 | 24 | 1648 | 27.5 | 2.33 | 0.694 | 1.1 | 31.7 | 2.42% |

Seconds, median of 1 after one warm-up, seed 0, one thread. The whole model runs on HiGHS, the pieces of the loop on Gurobi. Commit 660d6519, load average 76.08 at the start. The loop runs serially and stops when every future builds the same modules or after 100 iterations. `gap` is between its best bounds.
