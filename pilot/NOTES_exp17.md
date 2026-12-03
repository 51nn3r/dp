# Experiment 17: learning where to store intermediate results (2026-12-02). Code: rdreamer.py; server queue: rd5.sh
# (runs/exp17_writer); local small run: local_writer.py (runs/exp17_writer_local)

Russian copy: NOTES_exp17_ru.md. Before: NOTES_exp16.md, CRITIQUE_rdreamer.md.
Why: exp 14-16 showed that learning a chain of modular operations from the final answer alone has no partial signal
(every method fails, including backprop and a transformer), and with a length curriculum every method learns the
values. What ordinary training can never learn is a discrete choice without a gradient: the writer (which cell to
write into). That is the method's niche: its weighted runs sample the writer's choices too, and a run whose writer
kept a needed value gives the right answer more often, so it gets more weight.
Task: tree programs with as few cells as the program needs (tree3: 2 cells, tree7: 4; tree7 with 5 as a milder case);
a step sees only its node's own inputs and the cells (--view own), so a value overwritten is lost; length curriculum
(short tasks give the values). Measured at the start (d 128): a random writer destroys a still-needed value in every
task for tree7 with 4 or 5 cells in all 8 seeds, and for tree3 with 2 cells in seeds 0 2 3 4 7 (1 5 6 not).
Arms: backprop (never trains the writer), backprop_wrl (the strongest fair competitor: the writer's cells drawn and
learned by REINFORCE with reward log p(right answer), batch mean as baseline, entropy 0.01; everything else by
gradient), reinforce (no gradient anywhere: every choice by reward, entropy 0.01; the black-box competitor), root (last
step only), oracle (true values; the writer untrained), em and dreamer_em (weighted runs with
the anti-collapse parts of exp 15).
New metric: needed_value_overwritten = the share of test tasks where the writer destroyed a value a later node reads.
My additions: the task (own-input view, minimal cells, curriculum), the metric, the seeds.
Hypotheses (fixed now):
- W1 backprop, root and the oracle fail where the initial writer destroys values (tree7; tree3 seeds 0 2 3 4): success
  stays low and needed_value_overwritten high.
- W2 em and dreamer_em learn the writer: needed_value_overwritten falls to ~0 and success rises clearly above the others
  (tree7 with 4 cells: > 0.5 where backprop < 0.3).
- W3 lucky seeds (tree3 1 5): every method can succeed (control).
- W4 against the fair competitor: em / dreamer_em above backprop_wrl (the usual way to learn a discrete choice inside
  a network) on tree7, in success or in updates to 0.9.

## Local results so far (CPU, d 64, batch 64; 2026-12-02 evening; runs/exp17_writer_local)
tree3 with 2 cells (2500 updates; seeds 0 3 4 1): final success (share of tasks with a destroyed needed value):
- backprop 0.60 / 0.48 / 0.59 / 0.55 (0.49-0.67), root 0.50-0.58, oracle 0.48-0.65 (0.43-0.67): capped by the writer,
  even seed 1 whose writer started harmless (it drifted while the trunk learned);
- em 1.00 (0.00) in seeds 0 3 4, dreamer_em 1.00 (0.00) in seeds 0 3 4;
- backprop_wrl (the writer by REINFORCE) 1.00 / 1.00 / 0.99 / 1.00 (0.00), 4-8x cheaper.
tree7 with 4 cells (5000 updates): backprop_wrl stuck at curriculum 5 of 7 nodes in all 3 seeds (final 0.12 / 0.20 /
0.13, destroyed 0.58-0.96); em seed 1 passed that node (its accuracy 0.98, curriculum at 6 by ~1000 updates); em seed 0
and dreamer_em seed 0 still at 5 at 2500 / 1700 updates; em with a uniform share 0.3 running.
So far: W1 holds (writer-blind methods capped); W2 holds on tree3; W4 (beating the REINFORCE writer) only where the
writer has many decisions (tree7) and only in 1 of 2 em seeds so far.

## 21:50: tree7 update and a fix (my addition, a separate arm)
- em seed 1 on tree7 with 4 cells: 0.965 on all 7 nodes at update 4650, the writer destroys nothing (0.00); the
  REINFORCE-writer competitor: 0.12 / 0.20 / 0.13, destroying a needed value in 58-96% of tasks. Pure REINFORCE on
  tree3: 0.20 / 0.21 (chance 0.14). em seed 0 stuck at 5 of 7 nodes to the end (0.23); em with a uniform share 0.3
  (seed 0) also stuck at 3600; dreamer_em seed 0 at 6 of 7 nodes at 3800.
- Why seed 0 sticks: while a node's cell does not matter yet, the system's writer settles on some cell (nothing holds
  it near uniform). When the node starts to matter and that cell destroys a needed value, the runs that write
  elsewhere come only from the uniform share, and their weight carries the factor p_writer(cell) / q(cell), which is
  tiny for a settled writer: the weights cancel the exploration (a larger uniform share does not help, as seen). The
  last node then never learns its function on intact inputs, so the answer favours no run, and nothing moves.
- Fix, --cell_prior uniform (arms em_ucell, dreamer_em_ucell): the weights count each cell choice against a uniform
  prior instead of the system's writer (values keep the system's prior), and the cells learn with w instead of w - v
  (under a uniform prior w - v would push the writer away from uniform). Meaning: the writer's habits formed while
  its choice did not matter are not evidence; where to write is decided by which runs explain the answer. Where
  nothing is favoured, the writer is pulled to uniform instead of drifting. Checked in rdreamer.py --check. My own
  addition (not in the author's design: there the state cost uses the system's own writer).
- Queues: local (local_writer.py --next: em_ucell on the stuck seed 0 first, then tree3, seeds 1 and 2, dreamer_em_ucell)
  and the server (rd5.sh, now 117 jobs: em_ucell and dreamer_em_ucell on every task and seed).

## Server, first snapshot (22:19 MSK, ~21 min after the start; d 128, batch 256, 8000 updates; runs_server/exp17_writer)
tree7 with 4 cells. Finished: backprop 0.165 / 0.206 (stuck at 5 of 7 nodes, destroying 97-99%); backprop_wrl 0.217
(reached 6 nodes, node 4 at 0.85, destroying 25%) / 0.183 (stuck at 5); reinforce 0.209 / 0.211 (learns nothing, not
even the first nodes). Running: em seeds 0 1 2 all at 6 nodes (node 4 at 1.0; node 5 at 0.46 / 0.28 at 5800 / 5600 of
8000); em_ucell seed 1 at 6 nodes destroying 53% vs 92-100% for em at the same point; root and oracle at 5 nodes.
Crashed, out of GPU memory (8 jobs per card): em_ucell seeds 0 2, dreamer_em seed 0, dreamer_em_ucell seed 1.
Queue fix in rd5.sh: at most 5 jobs per card, of them at most 3 with many runs per task (--slots, --heavy); jobs are
counted per card from the running processes (a restart counts those still running and never starts one twice); a job
without a result runs again; the queue log shows the real exit code (it always showed 0: $? was read after $(date)).
