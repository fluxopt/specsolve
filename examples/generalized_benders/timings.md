Gurobi solves every model on one thread, since the subproblem has a quadratic row.

| lines | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | whole model | 12 × 13 | 1 | 1 | 0.038 | 0.003 | 0.000 | 0.000 | 0.041 |
| 1 | generalized Benders | 12 × 12 | 2 | 10 | 0.298 | 0.013 | 0.004 | 0.046 | 0.359 |
| 2 | whole model | 24 × 26 | 1 | 1 | 0.038 | 0.008 | 0.000 | 0.000 | 0.047 |
| 2 | generalized Benders | 24 × 24 | 2 | 22 | 0.679 | 0.036 | 0.008 | 0.109 | 0.851 |
| 4 | whole model | 48 × 52 | 1 | 1 | 0.043 | 0.017 | 0.000 | 0.000 | 0.061 |
| 4 | generalized Benders | 48 × 48 | 2 | 50 | 1.533 | 0.196 | 0.018 | 0.237 | 1.976 |
| 8 | whole model | 96 × 104 | 1 | 1 | 0.048 | 0.028 | 0.000 | 0.000 | 0.077 |
| 8 | generalized Benders | 96 × 96 | 2 | 164 | 5.632 | 3.532 | 0.060 | 0.768 | 9.963 |

Seconds, seed 0, median of 5 after one warm-up; commit 902ab572, Gurobi with `Threads=1`, load average 1.89 at the start.
