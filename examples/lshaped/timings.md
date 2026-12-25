| size | variant | rows × cols | models | solves | build | solve | other specsolve | outside specsolve | total |
|---|---|---|---|---|---|---|---|---|---|
| 3 | whole model | 170 × 160 | 1 | 1 | 0.034 | 0.023 | 0.000 | 0.000 | 0.057 |
| 3 | multi-cut | 54 × 48 | 4 | 20 | 0.325 | 0.277 | 0.007 | 0.056 | 0.660 |
| 3 | single-cut | 54 × 48 | 4 | 24 | 0.463 | 0.074 | 0.010 | 0.073 | 0.617 |
| 12 | whole model | 656 × 592 | 1 | 1 | 0.029 | 0.025 | 0.000 | 0.000 | 0.055 |
| 12 | multi-cut | 54 × 48 | 13 | 26 | 0.463 | 0.155 | 0.009 | 0.085 | 0.710 |
| 12 | single-cut | 54 × 48 | 13 | 65 | 0.840 | 0.058 | 0.021 | 0.174 | 1.105 |
| 48 | whole model | 2600 × 2320 | 1 | 1 | 0.034 | 0.501 | 0.000 | 0.000 | 0.535 |
| 48 | multi-cut | 296 × 64 | 49 | 294 | 3.071 | 11.136 | 0.085 | 0.857 | 14.977 |
| 48 | single-cut | 54 × 48 | 49 | 490 | 4.513 | 0.354 | 0.139 | 1.103 | 6.108 |
| 192 | whole model | 10376 × 9232 | 1 | 1 | 0.036 | 2.847 | 0.000 | 0.000 | 2.884 |
| 192 | multi-cut | 776 × 208 | 193 | 772 | 8.840 | 3.902 | 0.215 | 4.262 | 17.258 |
| 192 | single-cut | 54 × 48 | 193 | 1930 | 17.550 | 1.007 | 0.574 | 6.396 | 25.511 |

Seed 0, base commit `0316ce18`, HiGHS with threads=1 on every model and mip_rel_gap=0 on the master and the whole model, the median of 3 run(s) after one warm-up, load average 2.01 when the run began. Times in seconds.
