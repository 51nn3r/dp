# Cells, part 2 (2026-11-30): Shapley checks, a known graph, V without oracles

Russian copy: NOTES_cells2_ru.md. Code: cells2.py (docstring = design), building blocks in cells.py. Queue:
cells2.sh -> runs/cells2 (584 jobs). Part 1 results: NOTES_cells.md.

## What part 1 showed (why part 2)
With an oracle V the author's rule trained router, experts, writer and all together without a differentiable path;
learned V's (end, bn) failed (AUC 0.53-0.65), so everything built on them stalled. Shapley was not better than vmax,
but that comparison was at the ceiling (oracle) or on a broken V: not evidence either way.

## Changes
- Action score as Shapley GAIN: phi of the action's cell after the action minus phi of the same cell before (the
  overwritten content counts). Raw phi of the written cell credits an action for a cell that was already right and
  ignores what it destroyed (part 1's phi-writers overwrote needed cells). Quick check on the known graph: raw phi
  stalls at 0.47 of the optimum, the gain reaches it (step 200), vmax at step 100.
- V bn2: the verifier is trained on the tuples seen when a node was written (arguments still visible; part 1 trained
  it on states where they were often overwritten), with the product likelihood on success, plus Bellman over steps.
- V goal (the author's state-to-state V): per node a predictive head "the system brings node k to value v", trained
  by hindsight on the system's own episodes (no labels; this is the world model of Dreamer); success = product over
  nodes of the verifier, taken in expectation over the predicted value for a node whose arguments are ready (one
  imagined step); Bellman consistency over steps. Probabilities are consistent by construction: each node's head
  is a distribution; paths of any length are handled by the product and the Bellman recursion, not by all
  combinations.
- V learns faster than what it scores: 4 V updates per learner update on a buffer of 16 recent batches. Quick check
  (chain3, no oracle, 500 updates): bn2 V AUC 0.998, experts 0.79 at one node (part 1: 0.28); goal 0.994 / 0.64.
- Curriculum on the number of active nodes for chains and trees.

## Hypotheses, experiments, criteria (fixed before the run)
Known graph (factored MDP over binary cells, exact V by dynamic programming, 5 random graphs; score = J/J*, the
learned policy's exact value over the optimum, and the first step with J/J* >= 0.95):
- K1 exact V*: vmax is the Bellman-optimal one-step choice, so Shapley can at best tie. Confirmed "Shapley as good"
  if phid reaches J/J* >= 0.99 on 5/5 graphs; raw phi expected lower.
- K2 noisy V* (fixed noise 0.05 / 0.1 / 0.2): Shapley is more robust if phid's J/J* is higher than vmax's on >= 4/5
  graphs at noise >= 0.1.
- K3 two distractor cells (random flips): both should stay optimal; Shapley gives null players 0.
- K4 two agents acting at once (the classic place of Shapley: credit between simultaneous actors): phid >= vmax
  (vmax here = each agent's counterfactual expected V with the other's action fixed).
- K5 the uniform policy's V instead of V* (one step of policy improvement): which score improves more.
Registers without oracles (3 seeds):
- P1 learned V's: vdiag: AUC for success after the first step >= 0.9 and verifier AUC at write time >= 0.95.
- P2 experts without oracle: success >= 0.9 on all nodes, chain3 and chain5, with goal or bn2.
- P3 everything learns without oracle (full): >= 0.8 on chain3, clearly above rl.
- P4 router, writer, MoE without oracle: router >= 0.95; writer >= 0.9 on tree3; MoE as part 1 but with learned V.
- D1 Dreamer link: goal (world model + imagined step) vs bn2 (same verifier, no world model): steps to the target.
- B1 Bellman: goal / bn2 on chain5 experts with Bellman weight 1 vs 0.
Shapley check on registers (S1): experts learn while each step is corrupted with chance q = 0 / 0.2 / 0.4 (corrupted
steps give no targets); prediction: with a global V (glob, endtd) both scores get noisier targets after an upstream
error (the globally right value cannot be computed from wrong inputs); with a local V (loc, bn2, goal) both are
clean. Shapley helps if phi reaches the target in fewer steps than vmax at q > 0 for some V.

## Review (concept)
- On a known graph with exact V*, maximising expected V(s') is already optimal (Bellman); the honest contests are
  noise, distractors and simultaneous agents.
- Raw Shapley of the written cell is not an action score; the gain is (see above).
- With a global V a step after an upstream error has no computable right answer; this hurts any score type.
- The learned V's need the curriculum: at one node, success = the verifier's label; trees start at one node too.
- goal's predictive heads predict what the system will do (its own behaviour), not what is right; rightness comes
  only from the verifier, which learns from success (noisy-AND). The imagined step multiplies them.
## Review (code), fixed before the run
context pooling broadcast (shape error found by --check); writer phi/phid use all cells as players (the overwritten
content can be an input or nothing); heavy tree7 Shapley-writer jobs trimmed (140 s/step on CPU); scoring chunk
halved for GPU memory with 8 jobs per card. Checks (CPU, seconds): DP optimal = policy evaluation of argmax Q;
outcome probabilities sum to 1; Shapley tables = brute force (both baselines); every mode runs; quick learning as
above.

## Results, first pull (2026-11-30 04:35: graph, experts, S1 done; full/vdiag/router/write/moe still running)
- K1 exact V*: vmax 1.000 (5/5); phid 0.987 (zero) / 0.988 (random), 4/5 graphs at 1.0, graph 2 at 0.93; raw phi 0.55 / 0.13.
  Not met (criterion 5/5 >= 0.99). Cause checked exactly (greedy policies by DP): graph 2 has 5 of 6 actions with a
  side effect (failure resets a target cell); with side effects removed phid = 1.000. The gain counts the action's own
  cell only; by efficiency the gain summed over all cells is V(s') - V(s), i.e. exactly vmax. So Shapley gain = vmax
  restricted to the action's cell: a filter.
- K2 noisy V*: noise 0.1: phid-random 0.978 vs vmax 0.894, higher on 5/5 graphs; noise 0.2: 0.946 vs 0.850, 5/5;
  noise 0.05: vmax 0.991 vs 0.957. Confirmed at noise >= 0.1 (i.i.d. noise per state; a learned V errs systematically).
- K3 distractors: vmax 1.000, phid 0.986 / 0.979: both fine, no gain.
- K4 two agents: vmax 0.997 vs phid 0.867 / 0.845; with noise 0.1: 0.923 vs 0.770 / 0.812. Refuted (probably the
  same side effects; not checked).
- K5 uniform policy's V: vmax 0.977, phid-zero 0.972, raw phi-zero 0.972: tie.
- P2 experts without oracle, vmax: chain3 and tree3 with goal or bn2 reach 1.0 on 3/3 seeds (all nodes >= 0.9 at
  step 500-600; oracle loc: 200). chain5: 1.0 on all 5 nodes at step 500-800, then collapse to ~0.2 by step 1100
  (all seeds, goal and bn2, with and without Bellman). endtd fails everywhere (~0.2).
- phi with a learned V: reaches 0.95-1.0 at 1-2 nodes, collapses at 3 nodes (chain3, tree3, chain5).
- Collapse mechanism (from logs): expert loss rises to 1.4-1.8 (ln 7 = 1.95) while greedy experts are still right,
  i.e. the targets turn almost uniform first. Target = softmax(score / max(spread, tau_floor 0.05) / tau): when the
  learned V is small (more nodes, lower success) or the score is a Shapley value (a fraction of V), the spread falls
  under the floor and the target softens; soft experts -> lower train success -> smaller V -> softer targets. Once
  the chain is wrong, success carries no information on earlier nodes (P = 7: a wrong chain ends right 1/7 of the
  time), so the verifier cannot recover. Not yet confirmed by a fix.
- S1 (oracle V, corruption q = 0 / 0.2 / 0.4): glob: phi = vmax (step 200); loc: phi 300-400 vs vmax 200. Shapley
  nowhere faster. The predicted damage of a global V after upstream errors is not visible at this resolution.
- B1 Bellman: no difference (both collapse on chain5; same steps before). D1 goal vs bn2: same speed so far.

## Part 3 (2026-11-30, after the first pull): fixed targets, V as the same model. Queue cells3.sh -> runs/cells3 (555 jobs)
Changes (code: cells2.py; the old default stays, part 3 passes --tau_mode rel):
- --tau_mode rel: the target's floor on the score spread is tau_floor x the best candidate's V of the next state (at
  least v_floor 1e-3), not an absolute 0.05; scaling V by a constant leaves the target unchanged (checked).
- V same (the author's: "V is the same model with another input and output", the real-1+ analogue of DBM): the MoE's
  own experts answer V's questions. Expert input + [judge flag, future flag, argument status, node offset] (zeros when
  acting); output + [P verifier logits, 1 "will end right" logit]. A question goes to the expert the router (or the
  oracle route) picks for that node. V = product over nodes as bn2, trained by the same losses; one optimizer, so V's
  steps and the learners' steps move the same weights. same_im: a node with ready arguments is scored by the verifier
  in expectation over the expert's own acting distribution (the system imagines its next step with itself; Dreamer
  without a separate world model). Not used for router/write (their experts are fixed tables).
- Quick check (CPU, chain3, vmax, rel, batch 128, 400 updates, one seed): same 0.94 on all 3 nodes, same_im 0.93,
  bn2 0.27 (V AUC at 1 node: 0.998 / 0.998 / 0.985). A smoke signal only.
Hypotheses and criteria (fixed before the run):
- F1 rel targets stop the collapse: chain5 experts with goal or bn2 + vmax keep all 5 nodes >= 0.9 to the end on
  >= 2/3 seeds; phi with a learned V reaches >= 0.9 on chain3 and tree3. If not, the next suspect: a written node whose
  argument is erased counts as certain (factor 1), so the success likelihood pushes the visible factors down.
- S2 same-model V: same or same_im reaches all nodes >= 0.9 in fewer steps than bn2 (same structure, own network) on
  chain3, chain5 and tree3 (2/3 seeds), and on the MoE (ops8, E = 16) its final success >= bn2's.
- S3 imagining with itself: same_im needs fewer steps than same.
- S1, B1, P1-P4 again with the fixed targets (criteria as above).
Review: the fix changes only the targets' floor (one cause tested at a time; the factor-1 issue is left on purpose);
same-model questions go only to the routed expert (per-expert loop, no E-fold cost); the imagined term is detached
from the acting head (V's losses do not move what the system does through it); same on router/write refuses to run.
Checks: --check passed (node 0's factor = the experts' verifier answer, V's losses reach the experts' weights, rel
targets scale-free, every new mode runs), py310_check 0 problems, 555 jobs, no duplicate names.

## Part 2, remaining results (old targets, --tau_mode range; complete 584/584)
- P3 full (router + experts + writer + V learn): all ~0.2 (chance), rl too. Not met.
- P4 MoE ops8 (router + experts learn): vmax 1.0 with bn2 for E = 1 / 4 / 16 (3/3), goal 1.0 / 1.0 / 0.92; phi 0.29-0.49.
  Router (fixed experts): vmax 1.0 (bn2, goal on chain3; bn2 on tree3, goal 0.98); phi 0.99 chain3, 0.86 / 0.25 tree3.
  Writer: vmax 1.0 on tree3 and tree7 with every learned V (endtd too) by step 100-200; phi / phid 0.15-0.52. Met for vmax.
- P1 vdiag: verifier AUC at write time 0.93-0.98 (chain3, tree3), 0.92-0.95 (chain5), 0.79-0.94 (tree7); success AUC
  after the first step 0.48-0.59 (criterion 0.9 not met; later steps' noise dominates). The lowest phi points at a
  wrong step in 0.15-0.74 of failed episodes. endtd weakest everywhere.

## Part 3 first results and part 4 (2026-11-30 evening)
- F1 refuted: rel targets did not stop the chain5 collapse (bn2, goal, same, same_im all ~0.2 at the end).
- S2 supported so far: same / same_im reach all nodes >= 0.9 at step 300-400 vs bn2 500, goal 600 (chain3, tree3, chain5
  before its collapse).
- Real cause (per-node diagnosis of the targets): with no empty cell left the oracle writer put a node over its own
  argument (chain5 nodes 3-4, tree3 root, tree7 nodes 4-6), so no V could check that node: its targets were uniform
  (max prob 1/7) or confidently wrong (argmax right 0.15), and the shared per-op experts unlearned. Fixed in
  cells.py oracle_write (prefer cells not holding the node's argument). CPU check (chain5, bn2, vmax, one seed): all 5
  nodes 1.0 from step 1000 to the end, targets right 0.89-0.95 at every node.
- phi with a learned V (same, chain3) is a separate failure: targets confident (max prob 0.83) but right only 0.37-0.58.
- Queue cells4.sh -> runs/cells4: the part 3 job list (555) after the fix.
- cells4 first pull (137/555): the collapse is gone. vmax without oracle: chain3, chain5, tree3 = 1.0 with bn2, goal,
  same, same_im (3/3; chain5 goal 0.991); S1 chain5 q 0.2 also 1.0. Steps to all nodes >= 0.9: same_im 300-400, same
  300-400, bn2 500, goal 600 (S2 supported; S3 same_im vs same: at most 100 steps faster). Bellman off: no difference
  (B1 null). phi with any learned V still ~0.2; endtd still fails.
