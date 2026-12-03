# Cells, part 5 (2026-12-01): parts chosen at once (where Shapley can pay), registers without hints, a right V

Russian copy: NOTES_cells5_ru.md. Code: pgame.py, nocheat.py (docstrings = design). Queue: cells5.sh -> runs/cells5
(373 jobs: the 165 no-hint jobs first, the author's priority is a practical result without hints; then the 208
cheap game jobs, 5 seeds each). Parts 2-4: NOTES_cells2.md. cells.py and cells2.py are unchanged (the cells4 queue may still run).

## Why
- Parts 2-4: with the hints (program graph, cell tags, oracle writer) experts, router, writer and MoE learn without an
  oracle V (vmax with a learned V, same-model V fastest). Shapley as an action score never won: when one step writes one
  cell, the Shapley gain summed over all cells is V(s') - V(s) (efficiency), so it can only differ by looking at fewer
  cells; with a learned V its coalition states were off the data.
- The author: remove the hints and aim at a practical result; then the hard part is a right V (V sees only the cells and
  the input); find where Shapley actually helps; Shapley and Dreamer must be in the work.

## Part A: parts chosen at once (pgame.py)
One pass writes m cells at once (the author's whole-window refinement); the episode succeeds iff every group of parts
satisfies its constraint (sum mod 7 = target; group of one = an independent right value; larger groups = parts that
must agree). Each part needs its own credit; v(S) = P(success | parts in S as played, the rest drawn from the policy).
Contextual: each episode draws the groups' targets and each part sees its group's target (with one fixed instance
even REINFORCE solved it: Adam turns one success into a large step). Credits: joint (REINFORCE, one scalar), cf (others as played = our vmax with the others fixed), marg (others drawn),
shap (Shapley over coalitions of the others, absent drawn = the self baseline of Li, Lee, Bareinboim 2026), banz
(Banzhaf). In exact mode all per-part credits are unbiased for the part's advantage (checked); they differ in variance
and in which states the critic is asked about. Critic: exact; sM = M completions drawn from the policy shared by all
coalitions (imagination with the policy itself: the Dreamer link); nX = log-normal noise growing with the share of
unknown parts (a learned critic is worse far from its data). Measure: exact success J, first update with J >= 0.9,
5 seeds per job, 2000 updates.
- A1 exact critic, by variance: marg (none) <= shap <= cf; joint worst. On g1 m=8 (8 independent parts) cf and joint
  should fail (need all 7 others right at once), shap and marg solve 5/5.
- A2 imagined critic (s4, s16): Shapley mixes 'others as played' and 'others imagined'; it beats marg estimated from the
  same completions (fewer updates to 0.9 on >= 4/5 seeds) on coupled or mixed groups (g2, g4, gm, mix) at M = 4.
- A3 noisy critic (n0.5, n1): marg asks only the most-unknown states, cf none; Shapley / Banzhaf average over all;
  shap or banz beats marg at n1 on >= 3 of the structures; Banzhaf >= Shapley under noise (as in data valuation).
- A4 the cells update rule (ce: softmax targets) keeps the ordering of A1-A3.
Quick check (CPU, mix m = 8, 2 seeds, updates to J >= 0.9): exact critic: marg 120, shap 160, cf 240, joint 320-360
(the order A1 predicts); imagined critic s4: shap 160, banz 160, marg 200 (A2's direction). A signal only.
If A2 or A3 holds, the next step is the practical version: parallel window writes in the no-hint registers with a V
trained on masked cells (Shapley as the per-cell credit of a pass, absent cells imagined by the system itself).

## Part B: registers without hints (nocheat.py)
No program graph, no cell tags (node ids), no argument lookup, no oracle writer, no op handed to the step. The task is
tokens at fixed positions (inputs, ops; the layout of a program type is fixed like a task format); work cells hold a
value and the step it was written at (the system's own clock). A 2-layer transformer (d = 128), router + 4 MLP experts + pointer
writer; 8 V steps per learner step; 6000 updates (chain3, tree3), 10000 (chain5, tree7); answer = the value written at the last step; n_act steps (curriculum). Training as before: vmax targets from a
learned V; V from success only. V sep (own transformer) or same (the system's trunk + question token + own head).
V training: mc (every state -> success + Bellman), br (k = 4 real continuations from a random step of 25% of episodes,
share of successes as label; costs steps and checks), lam (the same continuations without the check, lambda-return of V
as label: Dreamer-style value learning in imagination; costs steps only), ens (5 heads on bootstrap halves, candidates
scored by mean - std). Metrics: success; V's error and bias at each step against 16 real continuations; writes over the
previous result; expert calls and environment checks. Remaining assumptions, stated: fixed input layout per program
type, the clock and write steps, the number of steps.
- B1 no hints, still learns: chain3 and tree3 with S = N reach all nodes >= 0.9 (>= 2/3 seeds, some V training).
- B2 evidence for V (the author's point; V training mc only): with S = 1 (each step erases the previous result)
  learning stops at <= 2 nodes on chain5; with S = 2 chain5 reaches >= 0.9 and the writer avoids the previous result's
  cell (write_over_prev <= 0.1).
- B3 a right V: mid-episode V error br < mc by >= 25%; lam in between; ens lowers overestimation (bias); br / lam / ens
  reach all nodes sooner than mc on chain5.
- B4 same-model V reaches all nodes sooner than sep (as in part 4).
- B5 cost: lam needs fewer environment checks than br for a similar V error.
- B6 REINFORCE (rl) stays <= 0.3 where vmax with a learned V learns; Bellman off (nobellman) is no better than mc.
- S5 Shapley in the practical system (the author: Shapley and Dreamer attached with a practical reason): a step chooses
  its value and its cell together, and the step is good only if both are, so each part needs its own credit; parts 2-4
  scored each part with the other fixed (cf), which says nothing when the other part is wrong (a wrong value: every cell
  looks bad; a cell that erased the argument: no value can be checked). --credit shap = Shapley value of the part in the
  two-part game with the absent part drawn from the system's own policy (imagined, no extra execution), = (cf + marg)/2;
  marg = the other part imagined only. Prediction: shap reaches all nodes >= 0.9 in fewer updates than cf on >= 2 of
  chain3 S3, chain5 S5, tree3 S3, chain5 S2 (>= 2/3 seeds), most where memory is tight (chain5 S2). If marg >= shap,
  the plus comes from imagining the other part and Shapley's share is the averaging (as in part A's exact critic).
- D5 Dreamer's economy (few real outcomes, the rest in imagination): only 25% / 10% of the episodes get the environment's
  check; the others are dropped (drop) or used as imagined episodes, Bellman along them up to V's own judgement of
  their end (imagine). Prediction: imagine reaches all nodes with >= 2x fewer checks than checking everything and in
  fewer updates than drop. Together with B5 (lam: V learned along imagined continuations) and S5 (the absent part
  imagined by the system's policy) this is where Dreamer pays in practice: real checks (a test, a judge) are the
  costly resource; expert calls are counted too.

## Review (concept)
- A: exact marginalisation under the policy (marg) is the zero-variance per-part credit, so in exact mode Shapley cannot
  win against it; Shapley's case is a critic that is imperfect (imagined or noisy), where it averages states near the
  data (others as played) with states far from it (others drawn). Rows where every candidate scores the same give no
  update (pg: zero gradient; ce: skipped).
- B: success = the last written value, so V must find it (write steps make that possible); a chain step can always be
  checked locally only if the previous result is kept (S >= 2); with S = 1 V would have to recompute the whole chain.
  Branching labels are policy-dependent and a few batches stale (16-batch buffer); imagined labels use V itself, so
  they spread V's own terminal judgement, they add no new information.
Quick checks before the run (CPU): the full loop at batch 64 for 600 updates (d = 64, 4 V steps): same 0.41 at one
node, sep 0.20, i.e. learning without hints is slow; V alone on a fixed random system (batch 256, one node): AUC by V
step 1200: d = 64 0.88, d = 128 0.94, lr 3e-3 worse (0.68); with the hints the verifier had 0.98 by step 300. Hence
d = 128, 8 V steps per update and more updates.
## Review (code), before the run
Checks (CPU, seconds): pgame coalition tables = brute force over all joint values, all credits unbiased for Q_i(c) up
to a per-part constant, sampled tables converge to exact; nocheat rollouts write what they record, candidate states
change exactly one cell, lambda-return, every V / training / arm runs; py310_check; 373 jobs, no duplicate names.

## Part 6 (2026-12-02): why the no-hint system stopped at two nodes, the fixes, the queue cells6.sh -> runs/cells6
First cells5 pull (11 jobs, all variants): one node learned (same 0.97 by step 300, sep 0.84 by 600), then at two nodes
everything fell to ~0.15-0.25 and stayed, the learned first step included (0.84-0.97 -> 0.14-0.2 within ~100 updates).
Diagnosis (logs, then CPU checks changing one thing at a time; d = 64, batch 64, so slow and noisy):
- Root cause: the input of the learned step changed when a node was added. The clock showed the steps left (1 -> 2)
  and the next op went from 'inactive' to a real op; step 0 never saw such inputs and gave garbage on two nodes, with
  no training on them at all (shown with the critic gate on: the first step fell while the system did not learn).
  Then V saw random outcomes and fell to the base rate. Fix: the system sees its step t, not the steps left, not which
  ops are asked, and only the ops read so far (0..t); V sees the whole program with an 'asked' flag per op and no clock.
  With every op shown to the system (unread ones as noise) one node was no longer learned on CPU.
- V the same model wore away the system's features: training V on the new length through the shared trunk lowered
  the first step from 0.83 to ~0.22 while the system was frozen. Fix: V same gets its own block on top of the trunk
  and its gradient into the trunk is scaled by 0.1; V sep does not touch the system.
- The critic first: the system learns nothing until V predicts the new length's outcome (running AUC at the end >=
  0.75 after >= 20 updates, at most 1000 updates).
- Writer scoring: with a weak expert, the value as played (cf) teaches the writer to hide errors (over the argument a
  wrong value cannot be checked and V gives the base rate, more than the 0 of a checked wrong value; with per-row
  softmax targets the wrong majority wins). The imagined value (marg, default) makes hiding gain nothing on average;
  the two-part Shapley value = (cf + marg)/2 keeps cf's preference for the writer (marg equal across cells).
- Also: mixed lengths (30% of updates shorter), rows without signal weigh ~0.
Not yet shown to work: the CPU checks are too small to say (even the old setting learned one node in some seeds
only); the GPU queue decides. Its first 16 jobs (core, seed 0) answer within ~40 min on chain3.
Queue cells6.sh (317 jobs: 109 no-hint first, then the unchanged 208 game jobs; chain5 / tree7 8000 updates, others
5000): core (same with mc / br / lam / ens, sep with mc; chain3, chain5, tree3; 3 seeds), S5 credit (cf, shap against
marg), D5 checks economy (25% / 10% checked; drop / imagine), B2 cells (S = 1, 2), F: each fix off alone (seed 0)
and all off (3 seeds), nobellman, tree7, rl. Criteria as in parts A and B, plus F: removing a fix is worse than all
fixes on chain5 (nodes reached, updates to all nodes >= 0.9), or the fix is not needed.

## Part 7 (2026-12-02): the first cells6 results and a diagnostic queue cells7.sh -> runs/cells7 (28 jobs)
cells6 after 1h15 (17 jobs, new code 22129146e9be): the learned first step now survives a new node with V sep (0.93)
and is relearned to 0.98-0.99 once the system trains on two nodes; but the second step stays at ~0.2 for 3000+
updates: V cannot learn to check it (AUC at the end 0.6-0.8). Checking step 0 took V ~400 updates (operands are input
tokens); step 1 reads one operand from a work cell, a different check V must learn from scratch. Only V with real
branches (mc-br) learned it (step 1 to 0.62, three nodes reached at step ~4100), then at three nodes the first step
fell again (0.99 -> 0.33): it was trained with targets from V in the middle of the episode, which is unreliable.
Changes (switchable): --train_steps last (experts and router learn a step only where it is the last of its episode,
judged by V at the end; with --lengths uniform every step is the last of some episodes; the writer learns every
step); --start acc (chains: the first input starts in work cell 0, so every step is 'the last result and the next
input' and V's check of one node is the check of every node; a task format, not structure; a variant, the author
decides); V same with 2 own blocks and no gradient into the shared trunk (at 0.1 the trunk still wore away).
Diagnostic (V same, mc-br by default, 2 seeds): chain3 / chain5 x {acc, x} x {last, all}; chain5 acc-last with mc-lam
(Dreamer), mc, V sep; tree3 {last, all}; chain5 S2 acc-last. Question: which setting passes three to five nodes.
