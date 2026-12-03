# Experiment 14: the fixed recursive Dreamer (2026-12-02). Code: rdreamer.py (--arm em / reinforce, --arm dreamer --em 1);
# queue: rd2.sh; results: runs/exp14_fixed_em/

Russian copy: NOTES_fixed_em_ru.md. Why: CRITIQUE_rdreamer.md (the method learned from the single cheapest
explanation; a perfect search fell into "no edits"; learning from the distribution of explanations fixes it in the toy).

## What changed (the fix)
- Many runs per task (K = 8) instead of one tree of edits. A run is drawn step by step: each step takes a value and a
  cell from a proposal; the last step says the right answer. A run's weight = p(run, answer) / q(run), normalised over
  the task's K runs (self-normalised importance sampling). Every step pays its own -log p (the critique's fix 2).
- The system learns every step of every run towards what the run chose, on the run's own input, weighted (local
  cross-entropy; no gradient between steps): the M-step of importance-weighted EM, on average the gradient of
  log p(right answer).
- The author's forward recursion with every step paying is exactly this per-step choice: "accept" = the system's own
  choice, "an edit at t" = another choice at t; each run has one such tree, so the weights are exact.
- --arm em: the proposal is the system's own distribution (no Dreamer): a run's weight is just p(answer | run).
- --arm dreamer --em 1 (the fixed author variant): the proposal is half the Dreamer's proposal and half the system's own
  distribution. The Dreamer's proposal = corrections to the system's value and cell logits, read from the world
  model's state (the task and the whole run so far, RSSM as before), the step and the right answer; zero at the start
  (= the system). It learns from the weighted runs (reweighted wake-sleep) and from dreams: free runs of the system end
  in their own answer, so each is an exact example of "a run leading to that answer" (wake-sleep's sleep phase).
  The world model learns on the runs as before.
- --arm reinforce: the gradient-free competitor: K free runs per task, reward 1 if the answer is right, the task's mean
  reward as the baseline.
- Tasks where the chain is necessary and the steps differ (c3h, c5h): each position has its own fixed table (op_t = t;
  tables 0-2 add / sub / mul, the rest random), the system sees no ops (--hide_ops 1) and at step t only the cells and
  the next input (--view stream). The earlier full-length c3f, t3f too.
- Metric: answer_depends_on_step: change one step's value, recompute; does the answer change.

## My own additions (not in the author's design), listed before launch
1. K = 8 runs per task (small checks: 4, 16, 32).
2. The proposal mixes half the Dreamer's proposal with half the system's own distribution, so a weight stays bounded
   and runs never miss what the system itself would do.
3. The Dreamer proposes corrections to the system's logits (starts as the system itself), not values from scratch.
4. The proposal learns from the weighted runs and from dreams, both by default (small checks: each alone).
5. Self-normalised weights per task.
6. The last step's cell does not matter (the answer is its value): not sampled from a proposal, not taught.
7. The backward dispute is not used here: with disputes in both directions one run has many trees (Catalan many), the
   weights over trees would count it many times and the training targets would lean to runs with many edits. The
   forward recursion keeps one tree per run.
8. The world model learns on the first run of each task; the old cut-rollout loss and the old actor-critic (Head) are
   not used in this mode.
9. Test tasks (c3h, c5h): my design for "the chain is necessary, the steps differ"; S = 3 cells.
10. REINFORCE: reward 1 / 0, K runs per task, the task's mean as baseline.
11. answer_depends_on_step: one random other value per step.

## Toy evidence (toy_em.py, runs/exp13_toy_credit/; chains with a table per step, full length, 1500 updates, 3 seeds)
- one cheapest explanation (the old way, perfect search): chain3 0.23, chain5 0.23;
- many runs, the system as proposal (K 16): chain3 0.82, chain5 0.26; an untrained-Dreamer-like proposal 0.87 / 0.23;
- the exact distribution of explanations (16 draws): chain3 0.88, chain5 0.74; exact soft targets: 0.74 / 0.71;
- a learned proposal from the weighted runs only: 0.71 / 0.27; from dreams: chain3 0.84, chain5 0.26;
- REINFORCE: chain3 0.35; gradient through the chain (straight-through): 0.90 / 0.78.
So at length 3 the fix works even without a Dreamer; at length 5 the proposal is what matters (0.26 vs 0.74), which
is the Dreamer's job.

## Hypotheses and criteria (fixed now)
- F1 the fix learns where the old variant did not: em and dreamer_em on c3f / t3f / c3h above the old dreamer and root
  by >= 0.2 (mean of 3 seeds).
- F2 the Dreamer's proposal pays: dreamer_em > em on c5h by >= 0.1, with a higher effective number of runs (ess).
- F3 gradient-free vs gradient-free: dreamer_em and em > reinforce on c3h and c5h.
- F4 against the gradient: dreamer_em within 0.1 of backprop on c3h (a gradient-free method that nearly matches it).
- F5 the chain is used: answer_depends_on_step high (> 0.5) for the learned steps of the winners.
