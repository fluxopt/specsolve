| snapshots | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | whole model | 3,002 × 2,004 | 1 | 1 | 0.027 | 0.011 | 0.000 | 0.000 | 0.039 |
| 1,000 | re-solve loop | 3,000 × 2,000 | 2 | 12 | 0.191 | 0.035 | 0.004 | 0.042 | 0.272 |
| 1,000 | one `lazy=` search | 3,000 × 2,000 | 2 | 16 | 0.512 | 0.048 | 0.010 | 0.087 | 0.656 |
| 4,000 | whole model | 12,002 × 8,004 | 1 | 1 | 0.030 | 0.035 | 0.000 | 0.000 | 0.065 |
| 4,000 | re-solve loop | 12,000 × 8,000 | 2 | 12 | 0.195 | 0.151 | 0.004 | 0.049 | 0.400 |
| 4,000 | one `lazy=` search | 12,000 × 8,000 | 2 | 13 | 0.450 | 0.167 | 0.008 | 0.081 | 0.707 |

Seed 0 at commit `07e50d6`; HiGHS 1.16.1 for the whole model and the subproblem, Gurobi 13.0.3 for the master, one thread each; the median of 1 runs after one warm-up; load average 3.38 at the start.
