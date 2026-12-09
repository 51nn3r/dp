# PS2: notes on all experiments and how they relate to the thesis

Russian copy: `notes_ru.md`. Detailed numbers: `pilot/NOTES_exp21_25.md` (exp21-27), `pilot/NOTES_exp28.md` (drivers),
`pilot/NOTES_rdreamer.md` and `pilot/NOTES_exp1*.md` (recursive Dreamer). Run results: `pilot/runs_server/expNN/`.
Figures: `docs/make_ps2_figures.py` (argument `sk` for Slovak labels).

## This folder

| file | what |
|---|---|
| `slides.sk.md` | the 11.12 presentation (Marp, plain styling): `marp slides.sk.md --pdf` |
| `talk.sk.md` | talk text per slide (Slovak, needs a native speaker's check) |
| `talk.ru.md` | the same text in Russian |
| `notes.md` / `notes_ru.md` | these notes |
| `images/` | figures of the slides |
| `en/` | English slides and talk (just in case) |

## Goals of the assignment and what covers them

| goal | covered by | status |
|---|---|---|
| 1. Review of credit assignment with terminal rewards | literature (`docs/literature.md`) | done |
| 2. Shapley methods (SCAR), approximation for long sequences | M sampled orders (cost M·(P+1)), segmentation, hierarchical estimator in `code/shapley` | done; our sequences are short (2-5 decisions) |
| 3. Decomposition pipeline for Dreamer with latent rollouts | `code/dreamer` (credits -> reward head, actor in imagination) + PS1 pilot | half: in the code counterfactuals are re-executed in the environment; latent only in the PS1 pilot, 1 seed |
| 4. Terminal only / manual shaping / Shapley on a text task | K&K, 5 seeds (exp. 1) | done |
| 5. Effect of sample count and segmentation on stability, speed, quality | exp. 2-4 | done |

## Experiments that go into the thesis

**1. K&K with a terminal reward: three regimes** (exp25c/j/k/l; `cells_kk_rl.py`). Policy: transformer 4x64 (203k),
64 puzzles x 4 answers, 30k updates; world model: transformer 3x64 predicting P(answer right) from the puzzle and the
answer, trained only on the agent's own answers and rewards. Accuracy at 2 people, 5 seeds:
- terminal only (GRPO-style) 0.53; manual shaping (correctness of each answer) 0.50 (4 seeds);
- critic without counterfactuals 0.71 (uneven: 0.53-0.88); one change at a time 0.55 (2 seeds);
- **Shapley, pairs of decisions 0.85**: better than terminal only in every seed (p = 0.004), better than shaping
  (p = 0.008); not significantly better than the critic (p = 0.12), but more reliable across seeds.
Relation: goal 4, the main result.

**2. Segmentation ablation** (same runs). At 2 people: single decisions 0.56 (= terminal only), pairs 0.85 (good in
every seed), groups of 3 0.88 and whole answer 0.87 (same mean, one failed seed of five each). The sign of the credit
of single decisions is right as often as with pairs (0.80 vs 0.80-0.85), so why they fail is open. Relation: goal 5.

**3. Number of orders M** (exp25m, pairs, 5 seeds). M = 2 / 4 / 8 / 16: 0.85 / 0.78 / 0.85 / 0.91. Every M beats
terminal only in every seed; M = 16 is best and steadiest, not significantly above M = 8 (p = 0.075). Cost grows
linearly with M. Segmentation decides whether the credit works; M only refines it. Relation: goal 5.

**4. Speed and stability** (exp25 curves). Reaching 0.75 at 2 people: terminal only and shaping 0 of 5 seeds; pairs 5
of 5 (median ~13k updates at M = 8, ~12k at M = 16); coarser players faster (7.5k-9k) but 4 of 5; critic 2 of 5.
Spread of the final accuracy: pairs 0.05-0.06 (as terminal only), coarser players 0.19-0.21. No collapse after
learning (largest drop <= 0.15). Relation: goal 5.

**5. The update rule: a weak point** (exp25e/j). With the credit used as a target (a decision with negative credit
trained towards its flip), every credit including terminal only reaches the same level: 1.00 / 0.61-0.64 / 0.37-0.40 /
0.24-0.27 at 2-5 people, above Shapley with the policy gradient. On this task the update rule gains more than a better
credit. Stated in the text and on the slide "Where the method stops".

**6. Limits on larger puzzles** (exp25 + exp24). At 4-5 people every regime 0.13-0.33. The same transformer trained on
labels (exp24): 0.52-0.61 at 5 people. A terminal reward on whole answers is a much weaker signal than labels.

**7. Register task: Shapley acceptance of own edits** (exp21/23/23h; `cells_tp.py`). Products in S3, cell system 42k,
edits carried back by a learned inverse. Solved (>= 0.99 at lengths 16/32/64): all edits, step 0.5: 0/8; Shapley M = 4:
5/8 (Fisher p = 0.013); M = 8: 3/5; M = 16: 2/8. Honestly: the "only the last step learns" variant solves it by itself
(3/3), so Shapley rescues a weaker variant. With long chains only (4-8, 8-16) nothing learns, gradient descent
included: Shapley redistributes a signal, it does not create one. Relation: second use of the same game (Method 2.9,
Experiments 4.9).

**8. PS1 pilot: the full Dreamer pipeline.** Frozen Qwen 0.5B, arithmetic with parentheses, memory cells, world model and
actor in imagination: Shapley 0.300, terminal only 0.133, random 0.116; 1 seed, 30 episodes per point, both curves
collapsed later. The code of that time is not in the repository; the text describes the pilot per the PS1 slides
(counterfactuals by latent rollouts): **to be confirmed**. Relation: goal 3, the only run with latent rollouts.

**9. Dreamer pipeline code** (`code/dreamer`, `code/shapley`): attention-based world model (instead of a GRU), reward
head trained on Shapley credits, actor and critic in imagination for 4 steps, counterfactuals re-executed on a copy of
the environment with prefix caching. Unit tests exist; the integration tests in `tests/` are empty (skipped); no tests
of the Shapley axioms. Relation: goal 3.

## Off-topic experiments (at most a paragraph in the thesis)

- **Recursive Dreamer** (exp12-19, `rdreamer.py`): RSSM over computation steps, actor-critic in imagination. The RSSM
  predicted well (correlation 0.72-0.98), but with only a final answer it was no better than ordinary training. Not in
  the thesis.
- **Carried-back edits instead of gradients** (exp22, 24, 26, 27; CIFAR-10, K&K with labels, "Dreamer with gradient
  hints"): this is target propagation; with the exact derivative it equals backpropagation, without it worse (CIFAR
  0.47-0.65 vs 0.83). One paragraph on the scope of the method.
- **Drivers** (exp28, a SAT solver as a non-differentiable expert): with the right questions the system immediately
  uses the solver (8-person K&K 1.00 vs 0.06), but it could not learn to ask the questions. Only "future work". Open.

## Likely questions and short answers

- **"Where is Dreamer if the world model is one-step?"** The full form of the method is inside Dreamer: credits become
  the targets of the world model's reward head, the actor learns in imagination; implemented (`code/dreamer`) and tried
  in the PS1 pilot. The controlled experiments use the one-step case: in K&K the decisions do not change the state
  before the end, the rollout reduces to one evaluation, and the credit goes directly into the policy gradient. A task
  with dynamics is for the final version.
- **"Why not RUDDER?"** RUDDER decomposes the outcome along one order (time). Decisions of one answer have no order, so
  RUDDER's credit would depend on an arbitrary one; Shapley averages over all orders. No direct comparison: admit it.
- **"How does it differ from phi-values (Li, Lee, Bareinboim, RLC 2026)?"** The same counterfactual game, but they need
  a resettable simulator replaying the same noise; here a learned world model replaces it (the open direction they
  name). My baseline is the opposite answer; theirs a redraw from the own policy (with an unbiased-gradient guarantee).
- **"Why do single-decision players fail?"** Open: their sign is right as often as with pairs. Candidates: a small
  credit relative to the model's error, and credits cancelling within a wrong answer.
- **"Why the policy gradient if the target update gives more?"** The regimes of the assignment are defined for the
  policy gradient, and only there the credit matters. With the target update all credits are equal: a limitation,
  stated in the text (section 4.7).
- **"Significantly better than the critic?"** On average yes (0.85 vs 0.71), not significant at five seeds (p = 0.12).
  The clear difference is reliability: pairs reach 0.75 in 5 of 5 seeds, the critic in 2.

## Open items

- Confirm how the PS1 pilot computed the counterfactuals (latent or by re-execution).
- SCAR and PPO are "Preprint" in the bibliography: find out whether that is acceptable.
- Thesis text: the chapters in `thesis/en|sk` are my draft; the "Výskum" chapter is yours; you decide what stays.
