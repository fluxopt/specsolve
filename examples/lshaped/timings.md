| size | variant | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
|---|---|---|---|---|---|---|---|---|---|
| 3 | whole model | 170 × 160 | 1 | 1 | 0.040 | 0.024 | 0.000 | 0.000 | 0.064 |
| 3 | multi-cut | 54 × 48 | 4 | 20 | 0.433 | 0.420 | 0.012 | 0.063 | 0.928 |
| 3 | single-cut | 54 × 48 | 4 | 24 | 0.379 | 0.084 | 0.006 | 0.054 | 0.523 |
| 12 | whole model | 656 × 592 | 1 | 1 | 0.031 | 0.027 | 0.000 | 0.000 | 0.059 |
| 12 | multi-cut | 54 × 48 | 13 | 26 | 0.505 | 0.205 | 0.010 | 0.087 | 0.806 |
| 12 | single-cut | 54 × 48 | 13 | 65 | 0.849 | 0.062 | 0.017 | 0.148 | 1.077 |

Seed 0, base commit `9583ed01`, HiGHS with threads=1 on every model and mip_rel_gap=0 on the master and the whole model, the median of 1 run(s) after one warm-up, load average 60.47 when the run began. Times in seconds.
