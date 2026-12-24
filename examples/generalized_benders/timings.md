Gurobi solves every model on one thread, since the subproblem has a quadratic row.

| lines | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | whole model | 12 × 13 | 1 | 1 | 0.039 | 0.004 | 0.000 | 0.000 | 0.044 |
| 1 | generalized Benders | 12 × 12 | 2 | 10 | 0.287 | 0.013 | 0.004 | 0.039 | 0.343 |
| 2 | whole model | 24 × 26 | 1 | 1 | 0.041 | 0.009 | 0.000 | 0.000 | 0.051 |
| 2 | generalized Benders | 24 × 24 | 2 | 22 | 0.652 | 0.040 | 0.008 | 0.089 | 0.789 |
| 4 | whole model | 48 × 52 | 1 | 1 | 0.046 | 0.024 | 0.001 | 0.000 | 0.071 |
| 4 | generalized Benders | 48 × 48 | 2 | 50 | 1.535 | 0.217 | 0.020 | 0.201 | 1.980 |
| 8 | whole model | 96 × 104 | 1 | 1 | 0.054 | 0.029 | 0.000 | 0.000 | 0.087 |
| 8 | generalized Benders | 96 × 96 | 2 | 164 | 5.759 | 4.042 | 0.072 | 0.705 | 10.578 |

Seconds, seed 0, median of 5 after one warm-up; commit a371164f, Gurobi with `Threads=1`, load average 1.35 at the start.
