# exp48 results: pair shapley with 16 random permutations (modsum H12/16, big model, 20000 steps, 5 seeds)

| H | method | first step at >=95% | AUC | wall s |
|---|---|---|---|---|
| 12 | shapley, 16 permutations | 6500 ± 350 | 0.733 ± 0.048 | 4228 |
| 12 | shapley, 4 permutations (exp46) | 6000 ± 1700 | 0.737 ± 0.072 | 2151 |
| 12 | order (exp46) | 6700 ± 2660 | 0.713 ± 0.093 | 1991 |
| 12 | uniform (exp46) | 9400 ± 1950 | 0.566 ± 0.085 | 1672 |
| 16 | shapley, 16 permutations | 8400 ± 1780 | 0.605 ± 0.110 | 5864 |
| 16 | shapley, 4 permutations (exp46) | 8700 ± 1820 | 0.618 ± 0.084 | 2615 |
| 16 | order (exp46) | 8300 ± 1480 | 0.649 ± 0.054 | 2671 |
| 16 | uniform (exp46) | 10800 ± 910 | 0.498 ± 0.045 | 1938 |

- 16 permutations = 4 permutations = order (AUC p 0.5-0.9), at twice the time of 4 permutations.
- vs uniform / changed_uniform as before (H12 AUC unpaired p 0.008; H16 0.07-0.09, first step p 0.03-0.04).
- Late collapse: H16 seed 2 reached 100%, then fell to 1-2% from step ~17500 (holdout 0.03), the same
  instability as cv terminal H8 in exp44.
