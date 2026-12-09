# Conclusion (draft)

## Findings
1. With a terminal reward only, Shapley credit computed by the agent's own world model trains a policy better than
   the terminal reward alone (GRPO-style group baseline) and better than manual per-decision shaping: Knights and
   Knaves, 2 people, 0.85 vs 0.53 vs 0.50, better in every one of five seeds.
2. Segmentation matters more than the number of samples: players of two decisions work in every seed, single-decision
   players give nothing over terminal-only credit, very coarse players fail occasionally. With pairs every M from 2 to
   16 works (M = 16 best, 0.91, not significantly above M = 8); in the register task more orders were worse.
3. Part of the gain comes from the learned critic itself; the counterfactual decomposition adds to it.
4. The same game decides which of a learner's own edits to keep: Shapley acceptance made a failing variant of the
   cell system mostly work (5/8 vs 0/8 runs).
5. Boundaries: Shapley redistributes a signal and cannot create one (long products with a final label only: nothing
   learns); at larger puzzles all regimes stay low; on tasks with exact gradients, carrying edits back is target
   propagation and does not beat backpropagation.

## Limitations
- Small synthetic tasks, small models; the world model is a terminal-reward predictor because the environments have
  no dynamics that depend on the decisions.
- The baseline action is a flip of a binary decision; general discrete actions need a baseline policy (phi-values'
  self-baseline).
- Five seeds per main arm; ablations with two to five seeds.

## Future work
- Self-baseline and replay of the same noise inside the world model (bringing phi-values to Dreamer).
- Environments with dynamics, where the world model has to roll the modified actions forward.
- Module calls: an agent whose experts include non-differentiable programs (a SAT solver, a calculator). The questions
  it asks them are discrete, so no gradient reaches them; credit for them has to come from counterfactual evaluation,
  which is what this thesis studies. First experiments: with the right questions given, the system learns to use the
  solver's answer in about 1000 updates and solves all puzzle sizes (8-person K&K: 1.00 vs 0.06 without the solver);
  learning to ask the questions is open.
