50 finished, 0 running or cut

## modsum H=12
| family | method | holdout (final) | test acc, last quarter | AUC | step to 90% of best | collapses | credit sign acc, mean over evals: shapley / order / changed_uniform / oracle_mc |
|---|---|---|---|---|---|---|---|
| cv | terminal | 0.991 ± 0.021 (5) | 0.988 ± 0.025 (5) | 0.644 ± 0.034 (5) | 7700 | 0/5 | 0.68 / 0.68 / - / - |
| pair | uniform | 1.000 ± 0.000 (5) | 0.995 ± 0.005 (5) | 0.566 ± 0.085 (5) | 9400 | 0/5 | 0.68 / 0.67 / - / - |
| pair | changed_uniform | 1.000 ± 0.000 (5) | 0.995 ± 0.007 (5) | 0.583 ± 0.055 (5) | 9100 | 0/5 | 0.68 / 0.66 / - / - |
| pair | order | 0.986 ± 0.025 (5) | 0.988 ± 0.006 (5) | 0.713 ± 0.093 (5) | 6600 | 0/5 | 0.75 / 0.75 / - / - |
| pair | shapley | 1.000 ± 0.000 (5) | 0.986 ± 0.031 (5) | 0.737 ± 0.072 (5) | 6000 | 1/5 | 0.78 / 0.77 / - / - |

## modsum H=16
| family | method | holdout (final) | test acc, last quarter | AUC | step to 90% of best | collapses | credit sign acc, mean over evals: shapley / order / changed_uniform / oracle_mc |
|---|---|---|---|---|---|---|---|
| cv | terminal | 0.993 ± 0.016 (5) | 0.997 ± 0.003 (5) | 0.510 ± 0.058 (5) | 10600 | 0/5 | 0.69 / 0.63 / - / - |
| pair | uniform | 1.000 ± 0.000 (5) | 0.997 ± 0.002 (5) | 0.498 ± 0.045 (5) | 10800 | 0/5 | 0.66 / 0.61 / - / - |
| pair | changed_uniform | 0.995 ± 0.011 (5) | 0.996 ± 0.003 (5) | 0.481 ± 0.067 (5) | 11200 | 0/5 | 0.67 / 0.63 / - / - |
| pair | order | 0.991 ± 0.010 (5) | 0.989 ± 0.008 (5) | 0.649 ± 0.054 (5) | 8100 | 0/5 | 0.72 / 0.72 / - / - |
| pair | shapley | 1.000 ± 0.000 (5) | 0.992 ± 0.008 (5) | 0.618 ± 0.084 (5) | 8500 | 0/5 | 0.71 / 0.72 / - / - |
