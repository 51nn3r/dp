# Experiment 12, recursive Dreamer (2026-12-02): the author's architecture, the main direction. Code: rdreamer.py;
# queues: rd.sh; results: runs/exp12_recursive_dreamer/ (README.txt; small_hypotheses/, mid_variations/,
# main_comparison/)

Russian copy: NOTES_rdreamer_ru.md. The system and the task are nocheat.py's (registers without hints), with the
router now mixing its top-2 experts (the author: MoE with k >= 2).

## Where we came from (runs_server/dreamer, the first Dreamer, 54 runs)
- The ordinary end error through the chain (straight-through cells; router and writer untrained) with the length
  curriculum: chain3 1.0 / 1.0, chain5 1.0 / 1.0 (every step right), tree3 0.79 / 0.93.
- Every Dreamer variant without the end error stayed at chance (0.13-0.18); with the end error 0.1 a few seeds solved
  chain3 / tree3, driven by the end error.
- Its world model was blind: imagined vs real error change, correlation -0.07..0.37 over the 6 finished runs. Likely
  causes: it never saw the right answer (to predict the error it had to solve the task itself) nor the system's
  distributions; its frozen test proposals made the error worse (-0.11..0.00).

## The author's architecture
The Dreamer works on a segment of the chain (start -> goal at the end; for the whole chain the goal is the right
answer). It changes the state at a step inside. Two terms: the mismatch before (how far the chain from the start is
from the new state) and the gain after (how much closer the end gets to the goal, recomputed from the new state).
Each term is accepted or disputed:
- accept the mismatch: the element right before the state (the expert that produced it, or the writer that chose the
  cell) learns towards it by its own gradient; no gradient through other steps (experts may be anything);
- dispute the mismatch: the same algorithm on the left part, its goal being the new state;
- dispute the gain: the same algorithm on the right part, from the new state to the end;
- down to single steps. No threshold: the Dreamer decides; disputing must pay only when it helps the whole chain.
- A recomputation runs only inside its segment; the left goal is the whole state, so a side change of another cell is
  a mismatch there (the author's example: cut B := 5 at A = 3, then A := 4 -> B fits, but A differs from the goal).
- The world model must compute its latent from the whole history of the computation together with the task.
- No 'do nothing' option: at the start the least bad change is 'answer := right' (gain = penalty, r = 0); accepting it
  teaches the last step.

## As built (rdreamer.py), with the reasons
- Costs in nats. Answer goal: -log p(right answer) of the last step (the ordinary error, p >= 1e-3). State goal:
  lam * (-log p of the changed part + H if the other part's own choice differs from the goal + H per other cell that
  differs), H = 6.9 = -log 1e-3 (a surely different cell costs as much as the error floor). Reward of a cut =
  cost(accept) - cost(left) - cost(right) - cut_cost (0.01, the price of a recomputation). With lam = 1 everything is
  one unit; 'answer := right' gives exactly 0, so only a cheap change with a large effect pays. No threshold.
- Accepting a state goal teaches only the changed part (the author: the expert for a value, the writer for a cell);
  first built with both parts, the writer then reinforced its own current choice at every value cut and would freeze
  its habits; --aspect both kept as a variation.
- Router: top-2 experts mixed by renormalised router weights; the router learns through those weights from the value
  targets (k >= 2 gives it a signal); the Dreamer changes values and cells (no separate expert change).
- Real analysis: the root segments are the system's runs; per level the actor proposes M = 4 cuts per segment (eps
  0.1 uniform; the first 300 updates random = Dreamer's prefill), each is recomputed for real; the segment takes the
  best by real gain + the critic's estimate of digging the parts, if above 0, else accepts; depth 3. Then pruning: a
  cut stays only if its parts, as finally decided, cost less than accepting; the leaves teach. The system learns only
  what real recomputation confirmed (as before: an unconfirmed proposal of a still-learning Dreamer is mostly wrong).
- Dreamer = Hafner's: world model = deterministic RSSM over the computation steps (h_s = the task and the whole history
  up to step s; prior = transition with attention over the task and step s's forced write; posterior = update with
  what step s saw and did: cells before it, its value and cell distributions, its decisions, forced flag); heads decode
  a step. Learned on real runs (reconstruction and one-step prediction) and on real cuts (the prior rolled from the
  changed step must predict the recomputed steps). Actor-critic: a 2-layer transformer over the states of all steps
  (marked before / inside / end / after the segment) and a goal token; learned in imagination only (trees from real
  roots; rollouts of the world model; costs decoded; REINFORCE with the critic as baseline). The accept logit starts
  so that accepting is about as likely as all cuts together (else the untrained actor cut 90% of the time).
- The world model now gets what it lacked: the system's distributions and the cells at every step; the right answer
  enters only the goal token of the actor-critic and the cost formula (the world model predicts the system, not the
  error).
- The Dreamer test without learning (the author's): on 512 fresh tasks the frozen Dreamer's own decisions (its most
  likely action, accept included; no check by reality, no pruning), the frozen system recomputes: error explained
  (root cost - tree cost), wrong answers fixed by the corrected chain, whether the root cut hits the first wrong step and
  its true value; and the world model's imagined vs real costs on random cuts.
- Finding while building: with the length curriculum every intermediate node is supervised directly (the answer of the
  task with t + 1 steps is node t), so credit assignment is nearly trivial and the last-step-only arm (root) may already
  match the ordinary training. The real test is full-length tasks (only the final answer known): the main tier has both.

## Tiers (rd.sh --tier small|mid|main; 8 jobs at once per card)
Tasks: c3f, t3f, c5f, t7f = chain3, tree3, chain5, tree7 at full length only (curriculum 0); c5c, t3c, c8c, t7c =
chain5, tree3, chain8, tree7 with the curriculum. S = number of nodes.

small (66 jobs; c3f, t3f 2000 updates, c5c 3000; seeds 0, 1), one hypothesis each, criteria fixed now:
- H1 oracle (cuts at wrong steps to their true values, i.e. teacher forcing; uses the truth, diagnostic): >= 0.95 on
  all three -> step-local teaching can learn the task; if not, nothing built on it can.
- H2 root (only the last step learns, locally): on c5c within 0.05 of backprop -> the curriculum alone does the credit
  assignment; on c3f / t3f clearly below backprop (< backprop - 0.2) -> credit assignment is needed there.
- H3 exhaustive (every cut recomputed; the ceiling of the scheme): on c3f / t3f >= root + 0.2 -> the scheme can
  bootstrap at full length; else the start needs another idea before the learned Dreamer can matter.
- H4 world model: imagined~real correlation of the right-part cost >= 0.6 at the end with the new inputs, and clearly
  higher than with --wm_obs old.
- H5 top-k of the ordinary training: k = 2 not worse than k = 1 by more than 0.05.
- H6 Dreamer > random proposals (final success, mean of 2 seeds; and error explained in the frozen test).
- H7 pruning: dreamer >= dreamer_noprune.
- plain: the ordinary transformer's level on the same tasks.

mid (72 jobs; c3f 3000, t3c 4000 updates; seeds 0, 1), the Dreamer with one thing changed:
the author's: teach through the segment (--teach chain; the earlier 'all', against the no-gradient principle), dig only
back (--dig left), only forward (--dig right, close to the author's option 1), groups of 4096 tasks revisited 4 times
(--group, the author's option 2), both parts taught (--aspect both); mine: depth 1 / 5, M 1 / 8, lam 0.5 / 2,
collateral 2, cut_cost 0.1, actor also on real gains, model-free actor (no imagination, no lookahead), no lookahead,
top-k 1 / 3.

main (72 jobs; seeds 0, 1, 2): dreamer vs backprop (the same system, the ordinary end error through the chain) vs plain
(an ordinary transformer, 3 layers ~ the system's parameters) on c3f 3000, t3f 3000, c5f 6000, t7f 8000, c5c 6000,
t3c 4000, c8c 10000, t7c 10000 updates; the references run 3x the updates (their curves give the same data and about
the same time). Criterion: the Dreamer wins a task if its mean final success over 3 seeds is >= backprop's at the same
updates + 0.05 and higher in at least 2 of 3 seeds; reported also against backprop at equal time and against plain.

## Commands
Locally: python3 rdreamer.py --check (CPU, ~10 s, passed); py310_check passed.
Server: ./rd.sh --tier main --gpu 0 and ./rd.sh --tier small --gpu 1, then ./rd.sh --tier mid --gpu 1.
Rough times (8 jobs per card; the first Dreamer took 0.32 s/update on chain5, this one ~2x on CPU): small ~3-4 h,
mid ~6-8 h, main ~6-8 h (the longest jobs, chain8 / tree7 Dreamer, ~4 h).

## Added 2026-12-02: the author's pure variant (--author 1) and the list of my own additions
--author 1: the Dreamer decides alone: at each segment an action drawn from its policy (accept included), from the
first update; the real recomputation only feeds its world model (and the metrics); its choice is never checked or
undone; no pruning, no prefill, no M proposals, no eps. Queued as dreamer_author in small (6 jobs) and main (24 jobs).
Why: in the main variant my check (keep a cut only if the real recomputation shows a gain now) rejected every cut at
full length, even under exhaustive search: correct middle values (the oracle's) do not pay until the later steps
have learned them.
My own additions in the main variant (not in the author's design):
1. The check of the choice: the actor proposes M = 4 cuts per segment, the best by real gain + the critic's estimate
   of digging is taken only if above 0, else accept; the actor's own accept probability is not used there.
2. Pruning after the analysis: a cut stays only if its parts cost less than accepting (real costs).
3. Exploration: eps = 0.1 uniform proposals; the first 300 updates random proposals (prefill).
4. Depth limit 3 (the oracle: n).
5. Prices: lam = 1; H = 6.9 per other cell differing from a state goal; cut_cost = 0.01 per cut; p >= 1e-3.
6. A state goal also requires the unchanged part to stay (the writer's cell for a value change, the value for a
   cell change): if the step's own choice differs, + H.
7. Router: top-2 experts mixed by router weights; the router learns through those weights from value targets; the
   Dreamer has no 'change the expert' action.
8. The accept logit starts so that accept is about as likely as all cuts together.
9. Leaves weigh 1 each; the loss is summed over leaves and divided by the number of tasks.
10. World model and actor-critic details (RSSM, inputs, buffers of 32 batches, 512 real cuts per batch, 128 roots in
    imagination, 2 world-model steps per update, learning rates 3e-4, entropy 0.01, gradient clipping 1.0).
Agreed with the author before: costs in nats, accept at the root = 'answer := right' (the last step learns), the
changed part only is taught, recomputation inside the segment, the whole state as the left goal, k = 2, the test
without learning, the length curriculum as in the earlier runs plus full-length tasks.

## The author's variant, final (2026-12-02; --author 1, jobs dreamer_author)
- One action per segment drawn from the Dreamer's policy (accept included); eps 0.1 and the first 300 updates uniform
  (agreed). Nothing checks or undoes it; no pruning; any depth (down to single steps); no prior towards accept.
- Costs only measured, no prices: answer goal L = -log p(right answer); state goal (the wanted cells after step b) =
  -log P(step b leaves exactly the wanted cells) = -log sum over the cell c it writes of q(c) p_b(want[c]) prod over
  other differing cells of p_writer(want) (the step that wrote that cell). The only constant: 1e-3 for what no step
  can produce (an emptied cell, a never-written cell), to keep the log finite. cut_cost 0, lam 1.
- Dispute = the cost there is not paid; the sub-segment's own accepted costs are paid instead (D(10, 10) = 0 at the
  cut). Forward dispute: 'the new value is right; the later steps process it badly' -> sub-segment from the new state.
- Accepting a state goal teaches by the same -log P: the gradient reaches step b's writer and expert and the steps
  that wrote the other differing cells, each through its own computation on its recorded input (no gradient between
  steps). Accepting an answer goal teaches the last step towards the right answer from its (possibly corrected) input.
- The Dreamer learns from the real results of its own decisions (REINFORCE with the critic as baseline; return of a
  cut = cost(accept) - cost(parts) + the parts' returns) and, as Hafner's Dreamer, in imagination.
- Checked by enumeration on CPU: the measured mismatch equals -log P computed cell by cell.
