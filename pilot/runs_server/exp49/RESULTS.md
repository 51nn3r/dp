# exp49 results (small model, modsum H8, 3000 steps)

| method | seeds | solved | holdout | AUC | first step at >=95% |
|---|---|---|---|---|---|
| shapley, 16 permutations | 30 | 24 | 0.837 | 0.453 ± 0.224 | 2021 |
| shapley, 4 permutations | 40 | 30 | 0.844 | 0.421 ± 0.202 | 2161 |
| order (forward + reverse) | 40 | 29 | 0.761 | 0.347 ± 0.203 | 2319 |

Paired differences over seeds (bootstrap 95% CI, sign-flip p):
- shapley(4) - order, 40 seeds: AUC +0.074 [+0.034, +0.117], p 0.001 (28 wins, 12 losses); holdout +0.084
  [+0.009, +0.173], p 0.056
- shapley(16) - order, 30 seeds: AUC +0.128 [+0.084, +0.173], p < 0.0001 (26 / 4); holdout +0.148
  [+0.044, +0.269], p 0.007
- shapley(16) - shapley(4), 30 seeds: AUC +0.057 [+0.010, +0.108], p 0.033; holdout +0.036, p 0.58

Random-permutation Shapley beats the two fixed orders, and more permutations help: a Shapley-specific gain, not
just "any coalition credit". Extra wall time small here (219 / 215 / 231 s). In the big model at H12/16 (exp46,
exp48) the three were equal.
