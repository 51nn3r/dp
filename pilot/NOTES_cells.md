# Cells: the author's design on registers (2026-11-30 night)

Russian copy: NOTES_cells_ru.md. Code: cells.py (docstring = design). Queue: cells.sh -> runs/cells.

## The design as built
- State = K cells, each (value mod P or EMPTY, tag: which input / program node it holds). Task = a program over
  input cells (chain or balanced tree of ops; ops = add/sub/mul mod 7, or random tables). One step = one node.
- MoE (Switch-style, top-1): a router reads the node's op and argument values and picks one of E small MLP experts;
  the expert gives the value; a writer picks the cell that receives (value, node tag).
- The author's rule: an action's result is valued only in its own frame: the Shapley value of the cell it wrote for V
  of the next state (players = cells; absent cell = EMPTY or a random value). Experts, router and writer learn by
  cross-entropy towards softmax of candidate scores (no RL, no gradient through the chain). Writer: maximise V (the
  author's choice) or Shapley (a challenger). Router: + load-balancing loss (Switch).
- V kinds: end (learned P(success|state)), bn (learned Bayesian-network V: per-node verifier g(op,a,b,v), V = product,
  trained so that the product predicts success; probabilities flow back to the nodes), glob (oracle: the final can
  still be right), loc (oracle: every written node agrees with its arguments).
- Not the author's rule, for comparison: rl (REINFORCE on success), backprop (soft cells, experts only), supervised,
  random, oracle.

## Hypotheses, the experiment for each, what counts as confirmed (fixed before the run)
- H1 V can be learned from outcomes. diag: noisy oracle system (wrong value with chance eps per step). Confirmed if
  AUC of V end after the first step >= 0.85 at eps 0.1, and the bn verifier separates locally right / wrong nodes
  with AUC >= 0.95.
- H2 Shapley over cells finds the wrong cell. diag, final states: AUC(phi of right nodes > phi of wrong nodes) >= 0.9
  for some learned V; reported for every V (end, bn, glob, loc) x baseline (empty, random).
- H3 local credit gives signal in failed episodes: in failed episodes, locally right steps get phi > 0 in >= 70 % of
  cases with a local V (loc, bn), clearly more than with a global V (glob, end) and than dV; terminal credit gives 0 %.
- H4 the router learns from Shapley scores. router: fixed experts (3 right at shuffled places, 3 broken). Confirmed if
  routing accuracy >= 0.95 with phi on a learned V (end or bn) within 1000 updates, not slower than rl.
- H5 experts learn from Shapley scores without a differentiable path. experts: oracle router and writer, chains with a
  curriculum (1 -> 3 or 5 nodes), trees. Confirmed if phi with a local V (loc, bn) reaches success >= 0.9 on all nodes.
- H6 where to write is learned by maximising V. write: trees with one empty cell (overwriting kills). Confirmed if
  vmax reaches success >= 0.9 with overwrites of needed cells <= 0.05 per episode; phi-max reported as a challenger.
- H7 everything learns together. full: router, experts, writer and V learn. Confirmed if a phi arm reaches >= 0.8 on
  chain3 and clearly beats rl.
- H8 the MoE keeps knowledge. moe: 8 random-table ops, 1..16 experts. Confirmed if success grows with experts up to 8
  and the op <-> expert mutual information is >= 2 bits at 8 experts; balance loss on vs off.
- H9 the influence graph is recoverable (basis of the Bayesian propagation). diag: Shapley over cells of a per-node
  predictor vs the program DAG: AUC(ancestors > non-ancestors) >= 0.8.
- H10 no differentiable path is needed. experts: phi (local V) within 0.05 of backprop's final success.

## Review notes (concept)
- Shapley is over the cells of one state (a game among state elements), not over time: the author's position.
- Local vs global: with V glob / end, a step that computed right from a wrong argument is punished (the true answer is
  unreachable); with V loc / bn it is credited. H3 measures this; for training experts the local reading is the one
  that matches "valued only in its own frame".
- An absent cell: EMPTY says "not computed yet" (with V glob the ideal future recomputes it, so a right cell gets ~0,
  the same fading as the self-baseline phi); random says "an arbitrary value". The local check in the quick test:
  phi with the random baseline learns slower than vmax (0.57 vs 0.84 after 150 steps), because other values that fit
  the random arguments also get credit. Both baselines are in the queue.
- Frame = the next state. If an action overwrites its own argument, no local verifier can check it (missing
  arguments count as agreeing). Found in review: the first oracle writer did exactly that, so every candidate value
  looked equally good; fixed (empty cells first). A learned writer can still do it: overwrite rate is logged.
- V bn is the simplest Bayesian network (noisy-AND over nodes, trained on success); V end is the plain value. Neither
  is the full author's version (influence propagation along the graph, DBM consistency): H9 only checks that the
  graph is recoverable.
- Not tested tonight: Dreamer, V via an alternative input of the same model (real 1+), multi-hop propagation.

## Review notes (code), fixed before the run
oracle writer overwrote its own arguments; a duplicated flag name (--eps_w) for two meanings; evaluation of the
random / oracle writer arms used the untrained writer; fixed experts got exploration noise; jobs inherited the queue's
stdin; the softmax temperature now acts on scores divided by their spread (phi and vmax equally sharp).
Checks (CPU, seconds): exact Shapley = brute force; candidate score = Shapley of the written cell; oracle system
solves every task and oracle V = 1 on right runs; every experiment runs; quick learning: vmax/phi with oracle V and the
router learn within 150 steps, rl and learned V are slower (expected).
