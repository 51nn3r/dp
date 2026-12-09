# exp45 results (24000 steps, 2 seeds; full tables in SUMMARY.md)

| task | cv terminal | cv q | cv banzhaf | cv shapley | pair uniform | pair changed_uniform | pair order | pair shapley |
|---|---|---|---|---|---|---|---|---|
| kk 4 | 0.436 | 0.443 | 0.429 | 0.432 | 0.422 | 0.430 | 0.445 | 0.409 |
| kk 5 | 0.137 | 0.121 | 0.129 | 0.148 | 0.133 | 0.122 | 0.138 | 0.122 |
| cifar 2 images | 0.320 | 0.326 | 0.320 | 0.314 | 0.317 | 0.304 | 0.317 | 0.317 |
| cifar 1 image | 0.592 | | | | | | | |

- Longer training raises every method (8000 steps in exp44: kk4 0.28-0.34, kk5 0.08-0.11, cifar2 0.24-0.30) and
  removes the cv-vs-pair gap of exp44; no method separates (differences within 1-2 sd, sd 0.001-0.04).
- cifar 1 image: 0.59 per image from terminal reward alone; cifar 2: 0.32, close to 0.59^2 = 0.35, i.e. the
  second image costs about what independent errors cost, with any credit method.
- Credit sign accuracy (learned WM vs exact Shapley): shapley 0.83-0.86 / changed_uniform 0.59-0.69 on kk4,
  0.68-0.72 / 0.33-0.40 on kk5, 0.92-0.94 / 0.80-0.85 on cifar2 — better than at 8000 steps, as the WM improves.
