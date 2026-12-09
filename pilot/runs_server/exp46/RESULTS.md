# exp46 results (modsum, cap 4, 20000 steps, 5 seeds; tables in SUMMARY.md)

> Review 2026-12-06: see `../REVIEW_2026-12-06.md` (author's small model, 20 seeds, exp47).


With 20000 steps every method solves H12 and H16 (holdout 0.94-1.00 on all 50 runs); the methods differ in speed.

| H | method | first step at >=95% test acc | AUC (mean test acc over the run) | wall s |
|---|---|---|---|---|
| 12 | pair shapley | 6000 ± 1700 | 0.737 ± 0.072 | 2151 |
| 12 | pair order | 6700 ± 2660 | 0.713 ± 0.093 | 1991 |
| 12 | cv terminal | 7700 ± 760 | 0.644 ± 0.034 | 1972 |
| 12 | pair changed_uniform | 9200 ± 1300 | 0.583 ± 0.055 | 1753 |
| 12 | pair uniform | 9400 ± 1950 | 0.566 ± 0.085 | 1672 |
| 16 | pair order | 8300 ± 1480 | 0.649 ± 0.054 | 2671 |
| 16 | pair shapley | 8700 ± 1820 | 0.618 ± 0.084 | 2615 |
| 16 | cv terminal | 10600 ± 1290 | 0.510 ± 0.058 | 2185 |
| 16 | pair uniform | 10800 ± 910 | 0.498 ± 0.045 | 1938 |
| 16 | pair changed_uniform | 11200 ± 1350 | 0.481 ± 0.067 | 2015 |

Exact two-sided permutation tests over seeds (5 vs 5), pair shapley vs:
- pair uniform (same sampling, credit = plain advantage): AUC p=0.008 (H12), 0.024 (H16); first step p=0.016, 0.071
- pair changed_uniform: AUC p=0.008, 0.024; first step p=0.008, 0.063
- cv terminal: AUC p=0.016, 0.056; first step p=0.127, 0.143
- pair order: AUC p=0.66, 0.51; first step p=0.70, 0.78

Reading:
- WM coalition credits in the pair game (shapley and fixed-order) speed up learning at long horizons by about
  20-35% of steps over uniform and changed_uniform credit, at ~1.3x wall time.
- Shapley is not better than `order`. Note what `order` is: the same marginal contributions along permutations,
  but with two fixed antithetic orders (forward and reverse) instead of 4 random ones, i.e. a deterministic
  two-permutation approximation of Shapley. So the result supports permutation-based (Shapley-type) credits from
  WM hybrids against uniform / changed_uniform credit; it does not show any gain from random permutation sampling.
- Learning on modsum is a jump (from ~5% to 100% within 1000-1500 steps); "first step at 95%" measures when the
  jump happens. One transient dip after success (pair shapley H12 seed 3: 29.6% at step 19500, 100% at 20000).
- exp44 (8000 steps: pair shapley 3/3 vs others 1/3 at H12) was this speed difference cut off by the budget.
- Not tested here: cv q/banzhaf/shapley at 20000 steps (3-4x more expensive at H16, not better than cv terminal in
  exp44).
