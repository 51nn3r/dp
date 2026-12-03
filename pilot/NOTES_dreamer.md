# Dreamer over the system's trajectories (2026-12-02). Code: dreamer.py; queue: dreamer.sh -> runs/dreamer (54 jobs)

Russian copy: NOTES_dreamer_ru.md. The base system and the task are nocheat.py's (registers without hints).

## The author's design
The base system and the task stay; only the way it learns changes. The system computes the full trajectory; the
Dreamer receives its intermediate values, the history of expert choices and of the cells written to, and predicts
what to change; that aspect is changed and the alternative branch recomputed; the difference of the errors is the
instant reward. One change per pass, each pass a separate recomputed trajectory. The passes commute (the result
depends only on the set of changes), so Shapley over them is possible: a secondary experiment for later. Shapley's
main use later: valuing each cell of the intermediate values with a set function. Prototypes in order: registers ->
CIFAR -> NLP. Work in batches (the system will overfit otherwise). The weights learn from the Dreamer's changes; two
ways: only the step that produced the changed value (prev), or all steps before it (all); each with or without the
ordinary end error at a smaller rate. The Dreamer is tested without any learning on fresh tasks.

## As built (dreamer.py)
- Change = a forced decision at step t: the value written, the expert used, or the cell written. The branch is
  recomputed greedily by the system with all forced decisions so far (checked: two changes in either order give the
  same trajectory). K = 3 passes per trajectory.
- Error = -log p(right answer) given by the producer of the final value (the last expert's softmax; a forced final
  value: p = 1 or 0), p >= 1e-3 (error <= 6.9). r = error before - error after. The error is used only for r, and
  the world model predicts it (so the Dreamer can imagine r).
- Dreamer (Hafner's design): world model = encoder (trajectory -> latent tokens: task, per step expert / cell / value
  / changed flags) + dynamics (latent tokens + a change -> latent tokens after it) + error head + reconstruction of the
  trajectory's content; learned on real recomputations (replay of the last 48 batches x passes). Actor (which change,
  one softmax over steps x {7 values, 4 experts, S cells}) and critic learn on imagined chains of K changes from real
  trajectories (REINFORCE with the critic as baseline, entropy 0.01). Real passes sample the actor with 10% uniform
  changes; the first 300 updates use random changes only (Dreamer's prefill: an untrained world model would mislead
  the actor). The Dreamer never sees the right answer.
- The system learns only the changes the recomputation confirmed (r > 0), weighted by 1 - exp(-r) (= 1 - p_before /
  p_after): a value change teaches the expert of that step (prev: its own computation at that state; all: the error
  at that step through all earlier steps, cells as straight-through one-hots, checked to pass the error back); an
  expert change teaches the router, a cell change the writer. --end w: the end error through the whole chain, weight w.
- Test without learning (dreamer_test, at every evaluation and at the end): 512 fresh tasks, the frozen Dreamer
  proposes K changes (its most likely ones), the frozen system recomputes; error reduction, share of tasks right after
  K changes, the world model's error prediction (AUC for success, correlation with the real error), correlation of
  each proposal's imagined and real error change.
My decisions, and why: only confirmed changes teach (a still-learning Dreamer proposes mostly wrong changes; the
recomputation tells which are right); expert and cell changes teach the router and the writer (each decision of the
system learns from changes of that decision); prefill with random changes (standard in Dreamer; an early CPU check
with the Dreamer from step 1 taught the system less than random changes, 0.25 vs 0.31 at one node, because the actor
learned from a world model that could not yet predict anything: AUC 0.3).

## Hypotheses and criteria (before the run; 2 seeds; chain3 / tree3 3000 updates, chain5 6000)
- D1 the Dreamer teaches the system without hints: some of the 4 variants reaches all nodes >= 0.9 on chain3 and
  tree3 (>= 1/2 seeds), and goes past two nodes on chain5.
- D2 the Dreamer's learning matters: the Dreamer beats random changes (same recomputations) in updates to all nodes
  >= 0.9 or nodes reached, in >= 3 of the 4 variants per task.
- D3 prev vs all: which reaches further / sooner.
- D4 the end error: with 0.1 vs without; and against the system with no changes at all (end error only, weight 1):
  the Dreamer adds something only if a Dreamer variant beats 'none'.
- D5 the Dreamer at test, no learning: its K changes reduce the error (> 0) and make right >= 30% of the tasks the
  system got wrong; imagined vs real error change correlation >= 0.5.
## Review
Faithful to the design: the Dreamer is a world model learned from real recomputations with behaviour learned in
imagination, not a policy learned from real rewards; the system's weights learn only from changes; the passes
commute. Risks: the world model must learn to tell a right value from a wrong one (the same hard part as V in parts
5-7), but it sees contrastive pairs (the same trajectory with one decision changed and both errors), which V never
had; the actor is only as good as the world model; with --end the ordinary gradient may do most of the work (hence
the 'none' reference).
