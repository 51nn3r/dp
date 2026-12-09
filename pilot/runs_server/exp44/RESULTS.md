# exp44 results (3 seeds; kk8/cifar4 partly 1-2 seeds)

> Review 2026-12-06 (`../REVIEW_2026-12-06.md`): the lack of differences at H6/H8 is a ceiling of the big model;
> with the author's small model pair Shapley beats the plain actor-critic at H6 and decides H8 (exp47).


Full tables: `SUMMARY.md` (from `dp/pilot/exp44_summary.py`). Accuracy = greedy policy, all actions right,
held-out goals / puzzles / test images. "Solved" = holdout >= 0.95. Credit sign accuracy = evaluation-only
diagnostic of the author's pair game (learned WM vs exact Shapley for H<=10, vs MC-oracle for H>10), mean over
evaluations.

## Learning
| task | cv terminal | cv q | cv banzhaf | cv shapley | pair uniform | pair changed_uniform | pair order | pair shapley |
|---|---|---|---|---|---|---|---|---|
| modsum H6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| modsum H8, solved seeds | 3/3, but 2/3 collapse | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| modsum H12, solved seeds | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 2/3 | **3/3** |
| modsum H16, solved seeds | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 (+0.75, 0.92) | 1/3 |
| kk 3 | 0.892 | 0.888 | 0.894 | 0.892 | 0.878 | 0.857 | 0.884 | 0.867 |
| kk 4 | 0.328 | 0.335 | 0.337 | 0.329 | 0.284 | 0.302 | 0.300 | 0.288 |
| kk 5 | 0.114 | 0.103 | 0.108 | 0.111 | 0.099 | 0.092 | 0.081 | 0.088 |
| kk 6 | 0.038 | 0.041 | 0.038 | 0.042 | 0.039 | 0.036 | 0.042 | 0.037 |
| kk 8 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.009 | 0.010 |
| cifar 2 images | 0.286 | 0.297 | 0.286 | 0.288 | 0.240 | 0.242 | 0.238 | 0.252 |
| cifar 4 images | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

(kk and cifar: holdout mean over seeds; sd 0.01-0.04.)

- modsum H12/H16 is the only place where the methods separate: coalition credits of the pair family (order,
  shapley) solve more seeds; pair-shapley is the only method that solved H12 on every seed. Uniform pair credit
  (= the plain actor-critic with paired sampling), changed_uniform and all cv variants solve at most 1/3.
  3 seeds, runs still rising at step 8000 -> exp46 (20000 steps, 5 seeds).
- kk and cifar: no method beats terminal. The cv family is 3-5 points above the pair family; the pair family
  sees half as many distinct goals per batch (each goal twice), a confound.
- Late collapse (modsum H8, cv terminal, 2/3 seeds): after ~100% the replay holds only successes, the reward head
  predicts 1 for every sequence (negative MAE ~0.98) and the policy drifts to a wrong one; holdout 0.18 at the end.
  Not seen in the other methods on this task.

## Credit quality (sign accuracy, learned WM, mean over evaluations)
| task | shapley | order | changed_uniform | MC-oracle (16 perms, true rewards) |
|---|---|---|---|---|
| modsum H6 | 0.98-1.00 | 0.90-0.98 | 0.96-1.00 | 0.99-1.00 |
| modsum H8 | 0.90-0.92 | 0.85-0.90 | 0.79-0.84 | 0.92-0.95 |
| modsum H12 (vs MC) | 0.57-0.64 | 0.57-0.64 | - | - |
| kk 3 | 0.89-0.93 | 0.86-0.91 | 0.71-0.84 | 0.99-1.00 |
| kk 4 | 0.73-0.76 | 0.72-0.74 | 0.43-0.46 | 0.95-0.96 |
| kk 5 | 0.62-0.64 | 0.61-0.62 | 0.24-0.28 | 0.85-0.88 |
| cifar 2 | 0.88-0.91 | 0.88-0.91 | 0.73-0.76 | 1.00 |

Shapley from the learned WM recovers the sign of exact Shapley better than changed_uniform everywhere and slightly
better than order; the gap to the oracle grows with the horizon. Better credit did not give better learning
except at modsum H12/H16.
