Gurobi solves every model on one thread, since the subproblem has a quadratic row.

| lines | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | whole model | 12 × 13 | 1 | 1 | 0.030 | 0.003 | 0.000 | 0.000 | 0.033 |
| 1 | generalized Benders | 12 × 12 | 2 | 10 | 0.219 | 0.011 | 0.003 | 0.032 | 0.266 |
| 2 | whole model | 24 × 26 | 1 | 1 | 0.030 | 0.008 | 0.000 | 0.000 | 0.038 |
| 2 | generalized Benders | 24 × 24 | 2 | 22 | 0.482 | 0.033 | 0.008 | 0.070 | 0.594 |

Seconds, seed 0, median of 1 after one warm-up; commit eef1aa1, Gurobi with `Threads=1`, load average 2.58 at the start.
