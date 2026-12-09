# Experiment 29 (2026-12-04): the thesis model on arithmetic trees (cell_dreamer.py)

Russian copy: NOTES_exp29_ru.md. Jobs: runs/exp29_jobs.json; results: runs_server/exp29/.

## The model (the author's architecture, agreed 2026-12-04)
- Cells: 16; each a sequence of tokens [batch, time_steps, depth]; cell 0 = the task text, the others start as zero
  tokens.
- Actor: every step picks (expert, cell) or "submit". Expert = one attention block over the tokens of all cells; it
  rewrites every token of the chosen cell (residual, so its change is added). "submit" passes all cells to the output
  head, which says the answer.
- World model (deterministic): encoder [all cell tokens] + [100 latent tokens] -> 2 blocks -> keep the 100 tokens;
  path history = one token per executed step (expert, cell, step); decoder [template per cell token] + [latent] ->
  2 blocks -> cells; transition [latent] + [path] + [action] -> 2 blocks -> next latent.
- Actor and critic learn in imagination (Dreamer). Experts learn in real runs: the state a write leads to should
  have a high V (through the critic). Shapley baseline = skipping the step.
- Task 1: arithmetic trees (digits 0-9, + - x mod 10, 1-6 operations in training, 1-10 at test); the size is random
  per batch.

## Details filled in by me (each a flag or one line; the author may change them)
- Text embedding of the task tokens: fixed random vectors (not learned).
- Empty cell: 8 zero tokens (--l_cell).
- Output head: one attention block over all cells; learns by policy gradient on the real reward with the outcome
  head's P(right) as the baseline.
- Heads of the world model: outcome = P(right) if "submit" now (trained on real rewards; gives the worth of
  coalitions); reward = the reward of arriving in a state (Shapley regime only: fitted to the credit of the step that
  led there).
- Rewards in imagination: terminal regime: writes 0, "submit" = outcome head; Shapley regime: writes = reward head,
  "submit" 0. V for the experts = reward of arriving + critic.
- Shapley: players = written steps (segments of --seg); a skipped step leaves the latent unchanged and is absent from
  the path; worth = outcome head after the latent rollout; a segment's value is split equally among its steps.
- Transition fitted to the encoder of the next real cells (target without gradient); reconstruction = relative MSE.
- Replay: each update trains the world model on the newest batch and one of the 4 latest.
- Sizes: depth 64, 4 heads, 8 experts, readers (actor, critic, heads) 1 block each, 16 steps per episode, imagination
  horizon 8, gamma 0.99, lambda 0.95, entropy 0.01, AdamW 3e-4, gradient clipping 1.0.
- Diagnostic only: worth of coalitions from latent rollouts vs the same coalitions run for real (correlation, error,
  sign of the gains).
- Not yet built: manual shaping (approved as a secondary experiment only), RUDDER and phi-values (separate
  implementations for comparison), the SAT expert (task 2).

## exp29 runs
cells terminal (seeds 0, 1); cells Shapley M 8 (seeds 0, 1); plain transformer 4x64 with the same terminal reward
(policy gradient, 4 answers per task; seeds 0, 1) and with labels (seed 0). 20000 updates of 64 tasks.
Results: pending.
