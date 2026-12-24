| size | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total | gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | whole model | 18 × 20 | 1 | 1 | 0.0309 | 0.00318 | 0.000435 | 7.05e-05 | 0.0342 |  |
| 2 | progressive hedging | 9 × 11 | 6 | 50 | 0.907 | 0.0672 | 0.019 | 0.0385 | 1.03 | 0.56% |
| 8 | whole model | 72 × 74 | 1 | 1 | 0.0287 | 0.00631 | 0.000352 | 6.18e-05 | 0.0362 |  |
| 8 | progressive hedging | 9 × 11 | 24 | 1648 | 24.3 | 2.36 | 0.565 | 1 | 28.2 | 2.42% |
| 32 | whole model | 288 × 290 | 1 | 1 | 0.0281 | 0.0288 | 0.0006 | 8.65e-05 | 0.0576 |  |
| 32 | progressive hedging | 9 × 11 | 96 | 6560 | 95.5 | 9.37 | 2.18 | 3.83 | 111 | 0.45% |

Seconds, median of 3 after one warm-up, seed 0, one thread. The whole model runs on HiGHS, the pieces of the loop on Gurobi. Commit aadda852, load average 1.44 at the start. The loop runs serially and stops when every future builds the same modules or after 100 iterations. `gap` is between its best bounds.
