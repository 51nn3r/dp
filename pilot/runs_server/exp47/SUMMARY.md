344 finished runs

## cvstd cv
| method | seeds | holdout | AUC | vs terminal (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| terminal | 20 | 0.334 ± 0.175 | 0.243 ± 0.076 | - | 0.994 / 0.968 |
| q | 20 | 0.356 ± 0.183 | 0.260 ± 0.088 | 0.702 / 0.195 | 0.574 / 0.066 |
| banzhaf | 20 | 0.334 ± 0.200 | 0.245 ± 0.092 | 0.993 / 0.953 | 0.955 / 0.844 |
| shapley | 20 | 0.340 ± 0.223 | 0.243 ± 0.095 | 0.914 / 0.732 | - |

## pairstd pair
| method | seeds | holdout | AUC | vs uniform (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| uniform | 20 | 0.426 ± 0.350 | 0.265 ± 0.163 | - | 0.063 / 0.001 |
| changed_uniform | 20 | 0.602 ± 0.320 | 0.323 ± 0.157 | 0.111 / 0.001 | 0.408 / 0.076 |
| order | 20 | 0.551 ± 0.334 | 0.329 ± 0.169 | 0.256 / 0.060 | 0.492 / 0.115 |
| shapley | 20 | 0.671 ± 0.301 | 0.367 ± 0.175 | 0.024 / 0.000 | - |

## prioA_h6 cv
| method | seeds | holdout | AUC | vs terminal (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| terminal | 10 | 1.000 ± 0.000 | 0.807 ± 0.059 | - | 0.834 / 0.281 |
| q | 10 | 1.000 ± 0.000 | 0.814 ± 0.059 | 1.000 / 1.000 | 0.645 / 0.016 |
| banzhaf | 10 | 1.000 ± 0.000 | 0.795 ± 0.072 | 1.000 / 1.000 | 0.830 / 0.242 |
| shapley | 10 | 1.000 ± 0.000 | 0.801 ± 0.062 | 1.000 / 1.000 | - |

## prioA_h6 pair
| method | seeds | holdout | AUC | vs uniform (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| uniform | 10 | 1.000 ± 0.000 | 0.765 ± 0.083 | - | 0.193 / 0.045 |
| changed_uniform | 10 | 1.000 ± 0.000 | 0.801 ± 0.072 | 1.000 / 1.000 | 0.688 / 0.609 |
| order | 10 | 0.990 ± 0.033 | 0.809 ± 0.059 | 1.000 / 1.000 | 0.866 / 0.678 |
| shapley | 10 | 0.990 ± 0.033 | 0.815 ± 0.080 | 1.000 / 1.000 | - |

## prioA_h8 cv
| method | seeds | holdout | AUC | vs terminal (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| terminal | 10 | 0.144 ± 0.235 | 0.069 ± 0.032 | - | 0.644 / 0.246 |
| q | 10 | 0.126 ± 0.116 | 0.067 ± 0.016 | 0.929 / 0.910 | 0.766 / 0.691 |
| banzhaf | 10 | 0.155 ± 0.284 | 0.075 ± 0.041 | 0.820 / 0.688 | 0.900 / 0.787 |
| shapley | 10 | 0.171 ± 0.294 | 0.077 ± 0.047 | 0.645 / 0.320 | - |

## prioA_h8 pair
| method | seeds | holdout | AUC | vs uniform (holdout: unpaired p / paired p) | shapley vs this (AUC: unpaired p / paired p) |
|---|---|---|---|---|---|
| uniform | 10 | 0.086 ± 0.049 | 0.071 ± 0.020 | - | 0.000 / 0.002 |
| changed_uniform | 10 | 0.351 ± 0.323 | 0.097 ± 0.034 | 0.020 / 0.023 | 0.000 / 0.002 |
| order | 10 | 0.976 ± 0.039 | 0.415 ± 0.129 | 0.000 / 0.002 | 0.143 / 0.123 |
| shapley | 10 | 0.976 ± 0.077 | 0.498 ± 0.114 | 0.000 / 0.002 | - |

## CPU reproduction of the archived runs (holdout: archive / now)
  cv banzhaf s0: 0.5537 / 0.4463
  cv banzhaf s1: 0.792 / 0.4595
  cv banzhaf s2: 0.667 / 0.6670  same
  cv q s0: 0.7759 / 0.7759  same
  cv q s1: 0.4507 / 0.5669
  cv q s2: 0.667 / 0.6670  same
  cv shapley s0: 0.6538 / 0.7759
  cv shapley s1: 0.6831 / 0.5786
  cv shapley s2: 0.667 / 0.6670  same
  cv terminal s0: 0.667 / 0.7759
  cv terminal s1: 0.4448 / 0.5586
  cv terminal s2: 0.667 / 0.6670  same
  pair changed_uniform s0: 1.0 / 0.8911
  pair changed_uniform s1: 1.0 / 1.0000  same
  pair changed_uniform s2: 0.7832 / 0.8921
  pair order s0: 0.2314 / 0.6670
  pair order s1: 0.8779 / 1.0000
  pair order s2: 1.0 / 0.7832
  pair shapley s0: 0.4697 / 0.5698
  pair shapley s1: 0.8921 / 0.8921  same
  pair shapley s2: 0.8921 / 0.7832
  pair uniform s0: 1.0 / 0.8911
  pair uniform s1: 0.8921 / 0.8921  same
  pair uniform s2: 0.4448 / 0.3228
