# Thesis outline and status (draft, 2026-12-04)

Title (fixed): Shapley-Based Credit Assignment for the Dreamer Algorithm in Terminal-Reward Tasks.
The abstract (fixed) promises: Shapley sampling of per-action contributions; coalition values from counterfactual
variants of a trajectory evaluated by the Dreamer world model; discrete-action text(-procedural) tasks with a terminal
reward; three regimes (terminal only, manual shaping, Shapley); evaluation of learning speed, stability and policy
quality; ablations of the number of Shapley samples and of the action segmentation.

These drafts are working text, not chapters: they fix structure, claims, numbers and figures. Every number comes from
`pilot/NOTES_exp21_25.md` (results in `pilot/runs_server/`). Figures: `docs/make_ps2_figures.py` ->
`thesis/images/ps2/`.

## Chapters (titles required for PS2)

| # | Title | Draft | What goes in |
|---|---|---|---|
| - | Motivation | exists (`thesis/en/motivation.tex`) | unchanged |
| 1 | Background | `01_background.md` | credit assignment with a terminal reward; policy gradient, group baselines (GRPO), reward shaping; Shapley values and their estimators; SCAR and counterfactual Shapley credit; world models and Dreamer |
| 2 | Proposed method | `02_method.md` | the cooperative game over a trajectory's decisions; the world model as the coalition-value oracle; Monte Carlo permutation sampling; segmentation into players; how credits train the policy; Shapley acceptance of edits |
| 3 | Implementation | `03_implementation.md` | code layout, estimators and their tests, the experiment scripts, the sandboxed GPU runner |
| 4 | Experiments (Výskum) | `04_experiments.md` | Knights and Knaves with a terminal reward (three regimes, ablations, 5 seeds); the register task (Shapley acceptance, ablations); scope and negative results |
| - | Conclusion | `05_conclusion.md` | findings, limitations, future work (module calls / drivers) |

## Open questions for the author (and the supervisor)

1. **Which chapter becomes the complete >= 15-page chapter for PS2.** Background is the safest (no results that can
   still change); Method is the most original. The drafts are written so either can be finished first.
2. **Terminology "Dreamer".** In the title it is Hafner's algorithm (world model + learning in imagination). In the
   experiments two things carry the name: (a) the learned world model / verifier that scores counterfactual
   trajectories (K&K), which is Dreamer's world model reduced to a terminal-reward predictor because the environment's
   state does not change with the agent's decisions; (b) the author's cell system, where "Dreamer edits" (wanted
   changes of the cells) are carried back through rewrites. The drafts call (a) "the world model" and (b) "edits of
   the cell system"; the thesis has to say clearly how (b) relates to Dreamer.
3. **How much of the label-task work goes in.** Dreamer edits as a replacement for gradient descent on supervised
   tasks (CIFAR-10, K&K with labels) turned out to be target propagation; with the exact derivative it is identical to
   backpropagation, without it it loses (CIFAR 0.58 vs 0.83). The drafts keep it to one "scope" section in
   Experiments; it is not what the title promises.
4. **The May pilot** (frozen Qwen, arithmetic, Shapley 0.300 vs vanilla 0.133, one seed, shown at PS1): the drafts
   mention it as the first pilot with its limits; it is not a result to rely on.
5. **Drivers (SAT solver as a non-differentiable expert)**: running now; the drafts treat it as future work ("module
   calls" in the abstract) until it has results.

## What the experiments do and do not show (to keep the text honest)

- Shown (5 seeds): with a terminal reward only, Shapley credit from a learned world model, with players = pairs of
  decisions, beats terminal-only credit in every seed (0.85 vs 0.53 at 2 people; Mann-Whitney p = 0.004) and manual
  shaping (0.50). Segmentation matters: per-decision players are no better than terminal only (0.56).
- Shown (8 seeds): Shapley acceptance of carried-back edits turns a failing variant (0/8) into a mostly working one
  (5/8 with M = 4; Fisher p = 0.013); more samples are not better (M = 16: 2/8).
- Shown (5 seeds per M): with pairs, every number of orders M = 2..16 beats terminal-only credit in every seed;
  M = 16 is best (0.91) but not significantly better than M = 8 (0.85).
- Not shown: gains at larger puzzles (at 5 people every method is at 0.13-0.22); learning speed and stability are only
  read from curves of a few seeds; no comparison with RUDDER / counterfactual Shapley (phi-values) yet.
