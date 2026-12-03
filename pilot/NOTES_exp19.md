# Experiment 19: the Dreamer's wishes on the real system (2026-12-03). Code: rdreamer.py --arm want (want_loss);
# jobs: exp19_jobs.py -> GPU gate; results: runs_server/exp19/. Russian copy: NOTES_exp19_ru.md.

The user's direction: experts are neural networks, some actions are not differentiable (an agent's commands, search,
other programs); the Dreamer improves the chain; with only network experts it should be about equal to gradient
descent on the same system with the same weights. First prototype of that: wish propagation (toy_free.py: equal to
gradient descent on table experts, 24 paired seeds) on the register system.
--arm want: the Dreamer asks the system forward questions only: for each step, every value it could output (and,
--soft_writer 1, every cell it could write into) as a change of the cells right after it, and every later step that
still sees the change answers what it would output then; the answers, measured against those steps' own wishes,
add up to the alternative's worth; the step's wish = p * (worth - mean). The writer is the stand-in for a
non-differentiable action: its alternatives are real (hard) writes, nothing is mixed; gradient descent can only train
it through a relaxation (backprop --soft_writer 1 mixes cell contents, which never happens in a real run).
Same batch, start weights: the wishes agree with gradient descent's derivative where the network is near linear
(start weights: cos 0.7-0.95 for values), and differ where it is not (weights x3: down to negative cosines; the
gradient is a first-order expansion of a one-hot change, the wish the exact answer to it). For the writer they differ
already at the start (tree3: cos 0.11-0.13): the relaxation's derivative is not the effect of writing elsewhere.
## My own additions, listed before launch
1. First order across steps: later steps keep the actions of the real run while one step's alternative is measured;
   within a step the answer is exact (the network is run on the changed state).
2. A writer alternative = the chosen value into another cell and the chosen cell keeping its old content (two cells
   change, with their stamps); a change ends when a later step overwrites that cell.
3. The last step's wish = one_hot(answer) - p (cross-entropy's direction); a step learns towards its wish at its own
   state by its own gradient (the expert's own learning; nothing flows between steps).
4. Without --soft_writer the writer has no wishes and is not trained (as in backprop with a hard writer).
## Hypotheses (fixed now)
- W1 want within 0.05 of backprop (both: values learned, writer not) on t3s2 and t7s4 (mean of 3 seeds).
- W2 want_w (hard writes, the writer by wishes) solves t3s2 like backprop_sw (>= 0.95 in 3 of 3): a
  non-differentiable action learned by questions as well as gradient descent learns it through a relaxation.
- W3 (open) on t7s4 an arm passes node 4 (5 of 7 nodes for every gradient arm in exp 18).

## exp19b: Shapley over the writers (--shapley M), listed before launch
Why: tree7 with 4 cells stops every gradient arm at 5 of 7 nodes. Node 4 reads nodes 0 and 1; with 4 cells the
writers of steps 1-3 must all keep off their cells; when two of them destroy the two values, moving one alone barely
changes node 4 (it is still blind on one input): an AND between actions of different steps, which one-at-a-time
worth (and the gradient, a first-order quantity) misses. Toy check (toy_tool.py --kind and, 8 seeds, chain3): st 0.27,
want 0.29, shap 0.54 (none solved): Shapley helps out of the trap, partly.
My additions: each step s < n-1 proposes one other cell, drawn from its writer without the current cell; for M random
orders per task the run is replayed with a growing coalition of proposals applied (values and the other cells kept as
in the run), every step asked what it would output and measured against its first-order wish; a proposal's Shapley
value replaces its one-at-a-time worth in the writer's wish (the other cells keep theirs). Checked: the values add up
to the worth of all proposals together (efficiency). Hypothesis S1: want_w with Shapley passes node 4 on t7s4 in at
least 2 of 3 seeds (gradient arms: 0 of 3 in exp 18 and 19).

## Interim (2026-12-03 ~04:55): tree7 with 4 cells
want_w (hard writes, the writer by wishes, no Shapley) passed node 4 in 3 of 3 seeds; at ~5500 of 8000 updates seed
0 has 0.991 on all 7 nodes, seed 1 1.000 (nothing destroyed), seed 2 is at 6 nodes (node 4 at 0.94). Every gradient
run (backprop, backprop_sw; 6 runs) stopped at 5 nodes (0.17-0.21); want without the writer too (as expected: the
writer is not trained). So the AND-trap guess was not needed: the relaxed writer's derivative is the wrong signal (cos
0.11 to the effect of a real write at the start), the answer to "what if I wrote elsewhere" is the right one.

## Final exp19 (3 seeds; final success on all nodes, nodes reached; mean time)
| task | backprop | want | backprop_sw (relaxed writer) | want_w (hard writes, writer by wishes) |
|---|---|---|---|---|
| t3s2 | 0.56 0.64 0.63 (69 s) | 0.58 0.57 0.61 (144 s) | 1.00 1.00 1.00 (60 s) | 1.00 1.00 1.00 (157 s) |
| t7s4 | 0.17 0.21 0.21, 5 nodes (391 s) | 0.21 0.21 0.20, 5 nodes (1576 s) | 0.20 0.20 0.21, 5 nodes (311 s) | **1.00 1.00** 0.19 (6 nodes) (2390 s) |
W1 holds (want = backprop where the writer is not trained, both tasks). W2 holds (t3s2). W3 holds: on t7s4 want_w
passed node 4 in 3 of 3 seeds and solved the tree in 2 of 3, where all gradient runs stop at 5 nodes; to 0.9 on t3s2
as fast as backprop_sw (600-800 vs 600-1800 updates). Cost: 2.3x backprop's time on t3s2, 7.7x on t7s4 (the questions
grow with the square of the length).

## exp19c final: Shapley over the writers' random proposals does not help on tree7
want_w + Shapley (M 4 / 16 orders, 3 seeds each): see the table printed with these notes' update; plain want_w:
1.00 1.00 0.19 (6 nodes). Random proposals average a change's worth over random, often harmful, combinations, while
here the worth in the run's own context (first order) is what counts; tree7 was not an AND trap after all.
