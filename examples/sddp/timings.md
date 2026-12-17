| size | run | rows × cols | models | solves | steps | objective | build | solve | other specsolve | outside specsolve | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | whole model | 847 × 1936 | 1 | 1 | — | 77549.009 | 0.037 | 0.007 | 0.000 | 0.001 | 0.046 |
| 5 | SDDP | 90 × 51 | 5 | 137 | 8 | 77549.009 | 1.718 | 0.052 | 0.068 | 0.475 | 2.312 |
| 7 | whole model | 7651 × 17488 | 1 | 1 | — | 165947.336 | 0.039 | 0.071 | 0.001 | 0.004 | 0.114 |
| 7 | SDDP | 120 × 51 | 7 | 268 | 9 | 165947.336 | 3.763 | 0.103 | 0.136 | 1.314 | 5.317 |

Seed 0, size = stages, 3 sampled paths per step. Commit `4f109ddf`, HiGHS with `threads=1` on both sides, median of 1 runs after one warm-up, load average 28.66 at the start.
