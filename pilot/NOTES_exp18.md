# Experiment 18: credit at the level of gradient descent (2026-12-03). Code: rdreamer.py (--arm dgrad,
# --soft_writer), toy_table.py; jobs: exp18_jobs.py -> GPU gate (gate/gpu.py); results: runs_server/exp18_*/

Russian copy: NOTES_exp18_ru.md. The user's requirement: the method must be at the level of gradient descent.

## Toy first (toy_table.py, toy_em.py's chains, one table per step, 1500 updates, 8 seeds; runs/exp18_credit_table)
| method | chain3 mean | solved | chain5 mean | solved |
|---|---|---|---|---|
| st (gradient through the chain) | 0.90 | 5 of 8 | 0.80 | 4 of 8 |
| marg (exact likelihood gradient) | 0.77 | 0 | 0.68 | 0 |
| table (exact credit of every alternative value by greedy reruns, forward only) | 0.86 | 2 | 0.27 | 0 |
| dgrad (gradient through a learned copy of the experts, copy sees the runs only) | 0.78 | 2 | 0.71 | 2 |
| dgradp (the copy also asks the experts about every input value) | 0.84 | 1 | 0.73 | 2 |
| dgradp5 (the same, 5 copy updates per update) | 0.89 | 5 | 0.87 | 4 |
| dgradx (exact copy: = st up to the task stream) | 0.84 | 3 | 0.90 | 5 |
Learned: credit by finite differences on hard runs is flat until the later steps are good (fails at length 5, soft
reruns with a temperature help only partly: tau 1 0.52); what gradient descent has is a smooth credit, the derivative
of a soft model. A Dreamer that keeps a differentiable copy of the experts, accurate enough (asking the experts about
inputs off the runs, several copy updates per update), gives that credit without differentiating the experts:
dgradp5 = st within the seed noise (dgradx vs st shows that noise: +-0.06..0.10).

## The real system (--arm dgrad)
For every step t: a run from the real state before t (the system's greedy run), step t by the real system, the later
steps by the Dreamer's copy with its weights fixed, straight-through writes; the error at the answer reaches step t
only through the copy. With an exact copy the gradient equals gradient descent's exactly (checked in --check).
## My own additions (not in the author's design), listed before launch
1. The copy has the system's architecture and its own weights (independent start); it learns by KL to the system's
   value and writer distributions on the greedy run's states and, --copy_probe 1, on the same states with one cell's
   value changed at random (forward questions to the system); --copy_steps 5 updates per system update, same lr.
2. Straight-through writes: forward = the greedy value into the greedy cell; backward through the value's
   probabilities and, --soft_writer 1, the writer's (the cell's value and stamp embeddings mixed by the writer's
   probabilities). Used by dgrad and also by the gradient arm (backprop --soft_writer 1), so that ordinary gradient
   descent can train the writer too: the fair gradient reference for exp 17's writer tasks.
3. The prefix of every run is the system's greedy run (as in the gradient arm), the loss sums the runs over t.
## Hypotheses (fixed now)
- D1 dgrad (hard writer) within 0.05 of backprop (hard writer) on t3s2 / t7s4 (mean of 3 seeds, final success).
- D2 dgrad_sw within 0.05 of backprop_sw (both train the writer).
- D3 with the writer trained (backprop_sw, dgrad_sw) tree7 with 4 cells is solved (> 0.9) where the hard-writer arms
  stay at 5 of 7 nodes (exp 17).

## Results so far (2026-12-03 ~01:15)
Real system, server (d 128, batch 256; runs_server/exp18), final success on all nodes (share of tasks with a destroyed
needed value):
| arm | t3s2 seeds 0 1 2 | t7s4 seeds 0 1 2 |
|---|---|---|
| backprop (writer untrained) | 0.56 0.64 0.63 (0.46-0.57) | 0.17 0.21 0.21 (0.97-0.99), 5 of 7 nodes |
| dgrad (the same through the copy) | 0.60 0.62 0.63 (0.50-0.56) | 0.21 + running, 5 of 7 nodes |
| backprop_sw (gradient descent with the writer) | 1.00 1.00 1.00 (0) | 0.20 0.20 0.21 (0.96-1.0), 5 of 7 nodes |
| dgrad_sw (the same through the copy) | 1.00 1.00 1.00 (0) | 0.20 + running, 5 of 7 nodes |
| backprop_wrl (writer by REINFORCE) | 1.00 1.00 1.00 (0) | 0.22 (6 nodes) 0.18 |
D1 and D2 hold on t3s2 (dgrad = backprop with and without the writer); D3 fails so far: on tree7 every gradient arm,
the soft writer included, stops at 5 of 7 nodes. Exp 17's weighted runs reached 6 nodes in 3 of 3 seeds there (stopped
midway); exp18b reruns em / em_ucell / dreamer_em_ucell to the end. Cost: dgrad 6-7x the time of backprop.
Also: the exp 17 "writer niche" is weaker than claimed: gradient descent with a straight-through writer solves t3s2.

## Experts with no gradient at all (toy_table.py run_hard; hard tables learning by counting target values)
| method | chain3 | solved | chain5 | solved |
|---|---|---|---|---|
| horacle (targets = true values; ceiling) | 1.00 | 8 of 8 | 1.00 | 8 of 8 |
| hroot (only the last step learns; floor) | 0.22 | 0 | 0.22 | 0 |
| hdream (targets from the Dreamer's soft copy, first order) | 0.91 | 4 of 8 | 0.24 | 0 of 8 |
At length 3 gradient-free experts reach gradient descent's level (st 0.90, 5 of 8) with targets from the copy (they
find their own encoding of the middle values: the answer is right, the middle steps differ from the "true" values).
At length 5 they fail; a softer copy (label smoothing 0.3, 0.5), slower vote decay and accepting right answers (no
targets when the answer is right) do not help (0.22-0.26, 4 seeds each). Open: with hard experts the later steps are
hard functions and the first-order credit through a near-hard copy carries little; soft experts learn together
smoothly. Candidates: targets only where the copy predicts a real gain, exploration in the experts' votes, or credit by
the copy's soft rollouts of every alternative.

## Final, tree7 with 4 cells (8000 updates, 3 seeds; exp18 + exp18b), final success (nodes reached of 7)
| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| backprop | 0.17 (5) | 0.21 (5) | 0.21 (5) |
| backprop_sw | 0.20 (5) | 0.20 (5) | 0.21 (5) |
| dgrad | 0.21 (5) | 0.21 (5) | 0.19 (5) |
| dgrad_sw | 0.20 (5) | 0.15 (5) | 0.19 (5) |
| backprop_wrl | 0.22 (6) | 0.18 (5) | 0.17 (5) |
| em | 0.19 (5) | 0.18 (5) | **1.00 (7)** |
| em_ucell | 0.22 (6) | 0.17 (6) | 0.21 (5) |
| dreamer_em_ucell | 0.15 (6) | 0.21 (6) | 0.20 (5) |
Gradient arms (15 runs, the writer trained or not, through the system or the copy): 1 passed node 4, none solved.
Weighted runs (9 runs): 5 passed node 4, 1 solved the whole tree (em seed 2: 1.00, nothing destroyed). Not
reproducible run to run (em seed 0 reached 6 nodes in exp 17 and 5 here: GPU non-determinism changes the path).

## Without any gradient (toy_free.py; the user: "find a way to reach gradient descent's level without explicit gradient")
Wish propagation (method want): an explanation backwards made only of forward questions to the experts. The last step
wishes the answer up and its other values down in proportion to how it gives them now; for the step before, each
value v it could output gets as wish how far the next expert's scores at input v (asked of the expert: what it would
give, how sure, if its input were v) go the next step's wished way, weighted by how the step now gives its values;
and so on to the first step. Each expert moves its own scores towards its wishes (its own rule). No derivative of
anything, no differentiable model: the experts need to answer questions about alternative inputs and to have graded
scores (how sure they are of each output); they need not be differentiable.
- For table experts the wishes equal gradient descent's direction exactly (max difference 1.9e-9 at size 2.5e-2,
  chains 3 and 5): on discrete steps the chain rule is nothing but these answers about alternatives.
- Learning: chain3 24 seeds st 0.88 (12 solved) = want 0.88 (12); chain5 paired 24 seeds (same starts and tasks)
  st 0.84 (10) vs want 0.83 (11). Unpaired runs scattered (want 0.68-0.70 with other starts): the outcome is
  bimodal (solved or stuck) and tiny numeric differences change it, so 24 paired seeds are the fair test.
- What carries the signal: graded scores. Experts that give only their output (scores of a near one-hot): 0.19 at
  chains 3 and 5. All hard-output methods fail at chain5: explanation by single wanted values (tp: 0.15-0.20), the
  author's costs as a distribution of explanations with count tables (sem: chain3 0.87, chain5 0.25; more doubt by
  alpha, decay, temperature, K 32: 0.24-0.31), votes for the most wished value (0.48 / 0.23), spread votes (0.48 /
  0.49).
So: without gradients, the level is reached when the Dreamer passes graded wishes back and the experts have graded
scores to compare alternatives; differentiability is not needed, graded confidence is.
