| size | run | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
|---|---|---|---|---|---|---|---|---|---|
| 3 | whole model | 91 × 208 | 1 | 1 | 0.032 | 0.001 | 0.000 | 0.002 | 0.035 |
| 3 | SDDP | 33 × 51 | 3 | 21 | 0.287 | 0.008 | 0.010 | 0.086 | 0.391 |
| 4 | whole model | 280 × 640 | 1 | 1 | 0.052 | 0.009 | 0.001 | 0.007 | 0.068 |
| 4 | SDDP | 69 × 51 | 4 | 99 | 1.137 | 0.037 | 0.050 | 0.547 | 1.771 |

Seed 0, size = stages. Commit `74244e3`, HiGHS with `threads=1` on both sides, median of 1 runs after one warm-up, load average 0.91 at the start.
