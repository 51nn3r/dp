# Chapter 4 (draft): Experiments (Výskum)

Working text. All numbers: `pilot/NOTES_exp21_25.md`; raw results: `pilot/runs_server/exp2*/`. Figures:
`thesis/images/ps2/` (script `docs/make_ps2_figures.py`).

## 4.1 Questions

Q1. With a terminal reward only, does Shapley credit computed by the agent's world model train a policy better than
the terminal reward alone and than manual reward shaping (the abstract's three regimes)?
Q2. How do the number of sampled orders M and the size of the players (segmentation) change the result?
Q3. Is the gain from the counterfactual decomposition or simply from having a learned critic?
Q4. Can the same game decide which of a learner's own edits to accept?

## 4.2 Task 1: Knights and Knaves with a terminal reward

**Task.** N people (2..5 in training, 2..8 at test); each says one statement about one or two people (IS, NOT, AND,
OR, IMP, IFF over atoms "X is a knight / knave"); knights tell the truth, knaves lie. Only puzzles with exactly one
consistent assignment are kept (all 2^N assignments checked). Text: 7 tokens per person, names and statement ids drawn
at random per puzzle. The agent answers knight / knave for every person (N binary decisions); the environment returns
1 if the whole answer is right and 0 otherwise. Nothing else: no per-person feedback.

**Agent and training.** Policy: a transformer encoder (4 layers, width 64, 203k parameters) reading the puzzle,
one Bernoulli decision per person from the person's name cell. 64 puzzles x G = 4 sampled answers per update, 30000
updates, exploration 0.2, entropy bonus 0.01, AdamW 5e-4 with cosine decay. World model (Shapley regimes and
controls): a 3-layer transformer (width 64) predicting P(right | puzzle, answer), trained online on the agent's own
answers and rewards. Test: 1000 fresh puzzles per size, greedy answers, accuracy = whole answer right. Seeds 0-4.

**Result (Q1, Q3).** Figure `kk_terminal_credit.png`. Accuracy at 2 people, five seeds:

| credit | seeds 0-4 | mean |
|---|---|---|
| terminal only (GRPO-style) | 0.45 0.60 0.55 0.56 0.50 | 0.53 |
| manual shaping (4 seeds) | 0.45 0.46 0.59 0.50 | 0.50 |
| world model as a critic, no counterfactuals (control) | 0.88 0.53 0.87 0.57 0.69 | 0.71 |
| world model, one change at a time (control, 2 seeds) | 0.61 0.49 | 0.55 |
| Shapley, players = single decisions | 0.55 0.51 0.57 0.53 0.67 | 0.56 |
| Shapley, players = pairs | 0.84 0.93 0.88 0.76 0.84 | 0.85 |
| Shapley, players = groups of 3 | 1.00 1.00 0.50 0.91 1.00 | 0.88 |
| Shapley, one player = the whole answer | 0.99 1.00 0.46 1.00 0.89 | 0.87 |

- Shapley with pairs beats terminal-only credit in every seed (all five above all five: one-sided Mann-Whitney
  p = 1/252 = 0.004) and beats manual shaping, although shaping is given the true correctness of every decision.
- Part of the gain is the learned critic itself (0.71 without counterfactuals), part the counterfactual decomposition
  (0.85 with pairs; the critic is better than terminal only in 3 of 5 seeds, pairs in 5 of 5).
- Manual shaping does not help: rewarding each person's answer separately ignores that the statements tie the answers
  together; a locally right answer can still belong to a wrong assignment.

**Ablation: segmentation (Q2).** Figure `kk_segmentation.png`. Mean over seeds at 2/3/4/5 people:

| players | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| terminal only | 0.53 | 0.36 | 0.22 | 0.14 |
| single decisions | 0.56 | 0.35 | 0.22 | 0.14 |
| pairs | 0.85 | 0.53 | 0.32 | 0.21 |
| groups of 3 | 0.88 | 0.53 | 0.31 | 0.20 |
| whole answer | 0.87 | 0.52 | 0.31 | 0.21 |

Single-decision players give nothing over terminal only; pairs are the only setting good in every seed; coarser
players are as good on average but fail in one seed of five. Why single decisions fail is open: the sign of their
credit is right about as often as with pairs (logged: 0.80 vs 0.80-0.85 late in training, 0.66 vs 0.65 early; the
critic without counterfactuals 0.64), so the sign alone does not explain it. Candidates to test: the size of the
credit, and credits of the decisions of one wrong answer cancelling each other.

**Ablation: number of orders M (Q2).** Figure `kk_orders_M.png`. Players = pairs, five seeds, accuracy at 2 people:

| M | seeds 0-4 | mean (2/3/4/5 people) |
|---|---|---|
| 2 | 0.94 0.88 0.65 0.80 0.97 | 0.85 / 0.52 / 0.31 / 0.19 |
| 4 | 0.85 0.71 0.76 0.70 0.90 | 0.78 / 0.46 / 0.28 / 0.18 |
| 8 | 0.84 0.93 0.88 0.76 0.84 | 0.85 / 0.53 / 0.32 / 0.21 |
| 16 | 0.94 0.94 0.96 0.82 0.91 | 0.91 / 0.55 / 0.33 / 0.21 |

Every M beats terminal-only credit in every seed, already M = 2 (cost M * (P + 1) world-model calls per answer, e.g.
2 * (3 + 1) = 8 for 5 people with pairs). M = 16 is best and steadiest but not significantly better than M = 8 at five seeds
(one-sided Mann-Whitney p = 0.075). With single-decision players more orders did not help (M = 2: 0.43 / 0.55;
M = 8: 0.55 / 0.51, two seeds): segmentation decides whether the credit works, M only fine-tunes it. Cost grows
linearly with M (wall time per run roughly 1000-1600 s at M = 2 vs 2600-2800 s at M = 16, on a shared GPU).

**Learning speed and stability (abstract).** From the test curves (every 1000 updates, 2 people): terminal only and
manual shaping never reach 0.75 (0/5, 0/4 seeds); Shapley with pairs reaches it in every seed (M = 8: 5/5, median
13k updates; M = 16: 5/5, median 12k); groups of 3 and the whole answer are faster when they work (medians 7.5k and
9k) but fail in one seed of five; the critic without counterfactuals reaches it in 2/5. Spread of final accuracy
across seeds: 0.05 for pairs (as low as terminal only), 0.19-0.21 for the coarser players. No regime collapses after
learning (largest drop from a peak <= 0.15). Full table: NOTES_exp21_25.md, exp25 (8).

**Update rule.** With the counterfactual accepted as a target instead of the policy gradient, every credit reaches the
same plateau (1.00 / 0.61-0.64 / 0.37-0.40 / 0.24-0.27 at 2-5 people) in both seeds: there the credit does not matter.

**Limits.** At 4-5 people every regime stays low (0.13-0.21). The supervised transformer of the same size, trained on
labels, reaches 0.52-0.61 at 5 people with the same number of updates: a terminal reward on whole answers is a much
weaker signal than labels, and the gains of Shapley credit are clearest where the answer is short.

## 4.3 Task 2: the register task and Shapley acceptance of edits (Q4)

**Task.** Products of elements of the symmetric group S3 given as a token sequence (lengths 1..16 in training; test
at 16, 32 and 64): the system must output the product. System: the author's cell system (one expert of 42k
parameters rewrites the cells once per input token). The learning signal is the error of the final answer; from it a
wanted change of the final cells is computed and carried back through the steps, giving each step a proposed edit.

**Regimes.** All edits accepted (step 0.5, and 0.1); Shapley acceptance (players = steps or pairs of steps, M random
orders; a coalition's edits are applied during a real forward recomputation; worth = minus the final loss; a step
learns its edit only if its Shapley value is positive). Solved = accuracy >= 0.99 at lengths 16, 32 and 64.

**Result.** Figure `registers_acceptance.png`.

| acceptance | solved runs | first >= 0.99 at update |
|---|---|---|
| all accepted, step 0.5 | 0/8 | - |
| all accepted, step 0.1 | 2/3 | 5750, 9000 |
| Shapley, M = 4 | 5/8 | 2250-5500 |
| Shapley, M = 8 | 3/5 | 3000-3750 |
| Shapley, M = 16 | 2/8 | 2000, 3750 |
| Shapley, M = 4, players = pairs of steps | 3/5 | 3000-4250 |

Shapley acceptance turns a variant that never works into one that mostly works (5/8 vs 0/8, one-sided Fisher exact
test p = 0.013) and, when it works, it is faster than the small-step variant. More orders are not better (M = 16:
2/8). A likely reason: the worth is a log-probability; with more orders the rare large gains of an edit enter the
mean more often, and edits that hurt in most coalitions get accepted (accepted share at the end: 0.5-0.9 in failed
runs, 0.005-0.1 in solved ones). Shapley values were checked to add up to the total gain.

**Terminal reward only, long chains.** With lengths 4..8 or 8..16 (no short sequences) no regime learns, gradient
descent included: the final answer of a product of >= 4 random elements carries no partial signal, and a
decomposition cannot create a gain that is not there. Manual shaping (the label of every prefix) solves it in 250
updates. This is the boundary of the method: Shapley redistributes a signal, it does not create one.

## 4.4 Scope: edits as a replacement for gradient descent (short section, negative)

The cell system's edits were also tried on supervised tasks where gradients exist (CIFAR-10; K&K with labels).
Carrying wanted changes back through steps is target propagation (Lee et al. 2015); with the exact derivative of each
step it equals backpropagation (verified: identical loss at every step), and every learned replacement of that
derivative (inverse models, a learned "dreamer" D with or without gradient hints) was worse: CIFAR-10 0.47-0.65 vs
0.83 for gradient descent and a CNN of the same size. Conclusion for the thesis: the method's place is where no
gradient exists (terminal rewards, non-differentiable steps such as sign writes: the cell system with sign writes
solved length 16 in 3/3 seeds, straight-through gradients in 0/3), not as a substitute for backpropagation.

## 4.5 Earlier pilot (PS1)

Frozen Qwen 0.5B writing to cells on multi-step arithmetic, Shapley credit over cell writes: 0.300 vs 0.133 terminal
only, one seed, 30 episodes per point; both curves collapse later. Reported as the first pilot that motivated the
controlled experiments above, not as evidence.

## 4.6 To do before the final version

- Why single-decision players fail although their credit's sign is right as often (size of the credit?).
- Self-baseline (redraw from the policy instead of flip) as in phi-values.
- A task with real dynamics (the world model rolls forward) and/or module calls (drivers, see Conclusion).
