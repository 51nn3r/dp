# Experiments 21-25 (2026-12-03, night run while the user slept): registers -> CIFAR -> K&K
Code: cells_tp.py (registers: S3 word problem on cells), cells_cifar.py (CIFAR-10), cells_kk.py (K&K, labels),
cells_kk_rl.py (K&K, terminal reward only). Jobs: exp2N_jobs.py -> GPU gate; results: runs_server/exp2N/.
Russian copy: NOTES_exp21_25_ru.md.

## The method that works ("root"; my naming: the Dreamer edits only the last rewrite)
One expert rewrites the cells again and again (S3: once per input token; CIFAR / K&K: K times, K drawn per batch).
The readout (one expert, its own gradient) gives the wanted final cells: a step along its derivative (fixed size, or
beta times the cells' own size). The last rewrite learns towards its own output plus that change (the expert's own
gradient). Nothing flows between rewrites or between experts. Because the number of rewrites is random, every rewrite
is the last one for some batches. The user's full model (disputes carried back to earlier steps) is the same thing plus wanted states carried
back. Outcome of that part: on registers it is not needed (root works) and with a big step it works only with Shapley
acceptance (exp23); on K&K
the disputes reach the gradient's level only with the exact direction back (the derivative of one rewrite), and the
models of that direction the Dreamer learned from forward runs are not accurate enough yet (exp24).

## exp21 / 21b: registers (S3, lengths 1..L per batch, 3 seeds; test at L, 2L, 4L)
| system / credit | params | L 8 | L 16 |
|---|---|---|---|
| cells, gradient through all steps (bptt) | 42k | 3/3 solved | 3/3 |
| cells, Dreamer root (no derivative through experts) | 42k | 3/3 | 3/3 |
| cells, Dreamer with wanted states carried back (tpnorm 0.5) | 42k | 2/3 | 0/3 |
| transformer 2x64 | 117k | 0/3 (0.29-0.32 at L) | 0/3 |
| transformer 4x128 | 828k | 0/3 (0.26-0.45 at L) | 0/3 |
| sign writes (no derivative): bptt | 42k | 0/3 | 0/3 |
| sign writes: bptt through a relaxation (straight-through) | 42k | 3/3 | 0/3 (0.17, 0.34, 0.50) |
| sign writes: Dreamer root (beta 0.1 and 0.5) | 42k | 3/3, 3/3 | 3/3, 3/3 |
| sign writes: Dreamer tpnorm 0.1 | 42k | 3/3 | 1/3 |
"solved" = >= 0.99 at L, 2L and 4L. S5 (120 elements, wider system 196k): everything at chance in 30000 updates.
Fix needed for the sign runs (exp21 -> 21b): the wanted change is applied to the expert's own output before the write
(the expert learns towards pre + (want - h)); in exp21 the target was the written value itself and nothing learned.

## exp23: the thesis's three regimes on registers, where the first steps are never the last (lengths 4..8, 8..16)
| credit | lengths 4..8 | 8..16 |
|---|---|---|
| terminal only: bptt / Dreamer root / Dreamer tp(norm) 0.1, 0.5 | 0/3 each | 0/3, 0/3, 0/2, 0/2 |
| terminal only: transformer 2x64 | 0/3 | 0/3 |
| Shapley over the Dreamer's edits (M 4, 16; segments 1, 2, 4) | 0/3 each | 0 in all (2-3 seeds) |
| manual shaping (every prefix's label): bptt / Dreamer | 3/3 / 3/3, both by update 250 | 3/3 / 3/3 |
Reading: without short tasks the final label of a product of >= 4 random elements carries no partial signal: no
credit method can learn it (gradient descent included); Shapley redistributes a gain that is not there. With shaping,
the Dreamer is as fast as gradient descent. Shapley values were checked: they add up exactly to the total gain.

Lengths 1..16, where the wanted states carried back with step 0.5 fail when all edits are accepted. Seeds 0-2
(exp21/23) and 3-7 (exp23h), solved = >= 0.99 at 16, 32, 64:
| acceptance of the carried-back edits | solved | first >= 0.99 at update |
|---|---|---|
| all accepted, step 0.5 | 0/8 | - |
| all accepted, step 0.1 | 2/3 (third 0.99/0.99/0.98) | 5750, 9000 |
| Shapley, M 4 random orders | 5/8 | 2250-5500 |
| Shapley, M 8 | 3/5 | 3000-3750 |
| Shapley, M 16 | 2/8 | 2000, 3750 |
| Shapley, M 4, players = pairs of steps | 3/5 | 3000-4250 |
Reading: Shapley acceptance of the Dreamer's edits turns a credit that never works (0/8) into one that mostly works
(5/8 with M 4; one-sided Fisher p = 0.013). More orders are not better: M 16 2/8. My guess: the worth is a
log-probability; with more orders the rare large gains of an edit enter the mean more often and an edit that hurts in
most coalitions gets accepted (the accepted share at the end is 0.5-0.9 in failed runs, 0.005-0.1 in solved ones).
The only-the-last-step Dreamer (root) solves this setting anyway (3/3): here Shapley rescues a weaker variant.

## exp24 (b-h): K&K from scratch with labels (cells_kk.py; my generator, checked against brute force: 800/800)
Text: 7 tokens per person; train on 2..5 people, test on 2..8; 30000 updates of 256 puzzles. Final accuracy (whole
puzzle right) at 2/3/4/5/6/7/8 people, seed 0 (seed 1 where given):
| system | params | credit | 2..8 people |
|---|---|---|---|
| transformer d64 x 4 | 203k | gradient | 1.00/0.98/0.79/0.60/0.41/0.28/0.17; s1 .../0.56/.../0.16; s2 .../0.61/.../0.18; s3 .../0.52/.../0.16; s4 .../0.60/.../0.18 |
| transformer d128 x 4 | 799k | gradient | 1.00/1.00/0.96/0.80/0.61/0.46/0.30; s1 .../0.92/.../0.42; s2 .../0.85/.../0.31 |
| transformer d128 x 8 | 1.6M | gradient | 1.00/1.00/1.00/0.95/0.83/0.65/0.53 (s1 1.00/1.00/1.00/0.97/0.88/0.71/0.53) |
| loop: one layer d128, 4..8 rewrites | 204k | gradient | 1.00/1.00/0.96/0.81/0.59/0.44/0.32; s1 1.00/1.00/0.99/0.87/0.69/0.49/0.34; s2 .../0.28/.../0.08; s3 .../0.34/.../0.09; s4 .../0.31/.../0.07 |
| loop: one layer, 0..8 rewrites | 204k | gradient | 1.00/0.61/0.38/0.25/0.15/0.12/0.06 |
| loop: one layer, always 8 | 204k | gradient | 1.00/0.99/0.79/0.58/0.37/0.25/0.14 |
| loop: one layer, 0..8 | 204k | Dreamer, same step for every puzzle | 0.45-0.56 at 2 people |
| loop: one layer, 0..8 | 204k | Dreamer, step sized by the batch mean | 0.98/0.52/0.31/0.21/... |
| loop: 4-layer expert d64 (= the 203k transformer), 1..4 | 203k | gradient | 1.00/1.00/0.95/0.79/0.56/0.39/0.24 |
| loop: 4-layer expert, 1..4 | 203k | Dreamer, batch-mean step (beta 0.1, 0.3, 1) | 1.00/0.62/0.38/0.25/... (all three) |
| loop: one layer, 4..8 | 204k | Dreamer (only the last rewrite learns) | 0.31 at 2 (embedding and rewrites 1-3 never learn) |
| loop: 4-layer expert, 1..4 | 203k | Dreamer, batch-mean step, 60000 updates | 1.00/0.91/0.68/0.50/0.31/0.19/0.13 (leaves the plateau at 26-40k; memory 164 MB) |
| loop: one layer, 0..8 / 4..8 mixed | 204k | Dreamer, batch-mean step, 60000 updates | 1.00/0.54/0.31-0.34/0.22-0.24 (2 seeds) / 0.99/0.54/0.32/0.20 (plateau) |
| loop: one layer, 4..8 | 204k | Dreamer with disputes (TP), relative step | 0.31 (cells grow: the step follows the cells' size) |
| loop: one layer, 4..8 | 204k | disputes, learned global inverse, absolute step (keep size / own size) | 0.39-0.45 at 2 / collapse to "all knights" |
| loop: one layer, 4..8 | 204k | disputes, exact direction back (derivative through one rewrite), keep size | 1.00/0.60/0.36/0.25 (plateau, 20k) |
| loop: one layer, 4..8 | 204k | disputes, exact direction back, own size (= the gradient in target form) | 1.00/1.00/0.95/0.79 at 26k (leaves the plateau at 8-12k) |
| loop: one layer, 4..8, 60000 updates (exp24r, seeds 2-4) | 204k | disputes, exact direction back, own size | 5/6/7/8 people: 0.81/0.59/0.43/0.30; 0.81/0.63/0.39/0.25; 0.75/0.51/0.37/0.24 (mean 0.79/0.58/0.40/0.26: the transformer's level 0.81/0.62/0.43/0.30, below the loop by the gradient 0.89/0.73/0.53/0.37; memory 691 MB) |
| loop: one layer, 4..8 | 204k | disputes, Dreamer's local inverse (identity + learned correction) | collapse to "all knights" |
| loop: one layer, 4..8 | 204k | disputes, Dreamer's sensitivity model (forward probes), after 3000 root updates | 0.77/0.40/0.24 at 10k (below the plateau) |
Reading: (1) the architecture: a loop of ONE layer with 4..8 rewrites, trained by the gradient, is bimodal: in 2 of 5
seeds it is far ahead of the transformer of the same size (0.81-0.87 vs 0.52-0.61 at 5 people, 0.32-0.34 vs
0.16-0.18 at 8; close to the 4x larger transformer), in 3 of 5 it leaves the "plateau" (1.00/0.6/0.4/0.25, where every
model starts) late and ends at 0.28-0.34 at 5 people. Mean of 5 seeds at 5 people: loop 0.52, transformer 0.58: no
win on average in 30000 updates; with 60000 updates the loop is ahead (table below). (2) The Dreamer (only the last rewrite learns, no derivative between rewrites) equals
the gradient when both see the same schedule (0..8 rewrites: 1.00/0.6/0.4 both), but the good schedule (4..8) needs
credit for rewrites that are never the last: the author's disputes. (3) The disputes scheme itself works: with the
exact direction back (what a perfect model of the rewrite would give) and without my size-keeping, every rewrite
learning towards its wanted output by its own gradient leaves the plateau like the gradient (it is the gradient in
target form, mathematically). My size-keeping breaks it (stays on the plateau). (4) What the Dreamer can learn from
forward runs only is not yet good enough: a global inverse (reconstruction error 0.3-0.8) and a local inverse
(identity + correction, error 0.02-0.2) both drive the answer to "everyone is a knight"; a sensitivity model
G(x, v) (fits <v, f(x + dx) - f(x)> for random small dx) learns but stays below the plateau. Open problem: learn the
rewrite's sensitivity well enough from forward runs. A mixed schedule (4..8 in 90%, 0..3 in 10%) does not move the
Dreamer off the plateau either (0.96/0.50).
(5) With 60000 updates the Dreamer with a 4-layer expert (its own gradient inside the expert, nothing between rewrites) leaves the plateau: 1.00/0.91/0.68/0.50 at 2-5 people (one seed), below the transformer of the same size with the same updates (0.74-0.84 at 5) but far above where every one-layer Dreamer stays (0.54 at 3). A one-layer expert cannot do one reasoning step (two hops of attention), so without disputes it never learns the step; an expert that holds a whole step can. With 100000 updates (exp24p): Dreamer 1.00/0.97/0.83/0.62 and 1.00/0.94/0.75/0.55 at 2-5 people (2 seeds; a third seed at 60000: 1.00/0.88/0.61/0.41), the transformer of the same size with the same 100000 updates 1.00/1.00/1.00/0.91. All 3 Dreamer seeds leave the plateau, about 3x later than the gradient (the Dreamer at 100000 is where the transformer is at 30000: 0.55-0.62 vs 0.52-0.61 at 5 people). Training memory 164 MB vs 160 MB, time 1200 s vs 920 s. More rewrites at test do not help (the same or slightly lower with 8 and 16). With 200000 updates (exp24q, 2 seeds): Dreamer 1.00/1.00/0.94/0.81/0.63/0.44/0.26 and 1.00/0.99/0.91/0.76/0.59/0.43/0.29, i.e. the level of the transformer trained by the gradient with 60000 updates (0.74-0.84 at 5 people); the Dreamer needs about 3x the updates (wall time 2490 s vs ~550 s). Step 1.0 instead of 0.3 changes nothing (100000: 0.62 at 5).
Longer budget (exp24n, 60000 updates, seeds 2-4, the seeds that were slow at 30000): one-layer loop (204k) vs the
transformer of the same size (203k), at 5/6/7/8 people:
| seed | loop | transformer d64 x 4 |
|---|---|---|
| 2 | 0.93/0.85/0.69/0.56 | 0.84/0.66/0.46/0.31 |
| 3 | 0.86/0.63/0.41/0.26 | 0.74/0.52/0.35/0.25 |
| 4 | 0.89/0.71/0.49/0.29 | 0.84/0.69/0.47/0.35 |
| mean | 0.89/0.73/0.53/0.37 | 0.81/0.62/0.43/0.30 |
With 60000 updates every loop seed leaves the plateau; at equal parameters and updates the loop is ahead at 5 people
in all 3 seeds and on average at 6-8 (not in every seed at 8). Training memory: loop 525 MB vs transformer 160 MB.
The memory of training (peak, MB): Dreamer 155-169 vs gradient through the loop 506-745 (vs transformer 160-541).

## exp25 (c, e, g): K&K with a terminal reward only (cells_kk_rl.py; actor = transformer d64 x 4, 203k)
The environment says only "whole answer right / wrong". All arms: exploration (each decision random with chance 0.2),
entropy bonus 0.01, 64 puzzles x 4 answers per update, 30000 updates. 25b collapsed to "everyone is a knight" (no
exploration: GRPO's advantage is zero when all answers agree, and the world model saw one kind of answer).
Policy-gradient update (25c, 25j, 25k), final 2/3/4/5 people, seeds 0 ; 1 (; 2 where done):
| credit | 2/3/4/5 |
|---|---|
| terminal only (GRPO-style) | 0.45/0.31/0.20/0.13 ; 0.60/0.36/0.20/0.13 |
| manual shaping (reward per person) | 0.45/0.29/0.19/0.13 ; 0.46/0.31/0.19/0.13 |
| world model as a critic, no changes asked (control) | 0.88/0.55/0.32/0.20 ; 0.53/0.35/0.21/0.15 ; 0.87/0.56/0.33/0.23 |
| world model, one flip at a time | 0.61/0.39/0.22/0.15 ; 0.49/0.34/0.21/0.15 |
| world model, Shapley, players = persons, M 8 | 0.55/0.33/0.20/0.12 ; 0.51/0.35/0.21/0.15 |
| world model, Shapley, players = persons, M 2 | 0.43/0.24/0.14/0.07 ; 0.55/0.33/0.21/0.13 |
| world model, Shapley, players = pairs of persons | 0.84/0.49/0.30/0.20 ; 0.93/0.58/0.35/0.25 |
| world model, Shapley, players = groups of 3 | 1.00/0.59/0.35/0.24 ; 1.00/0.61/0.36/0.24 |
| world model, one player = flip the whole answer | 0.99/0.59/0.34/0.22 ; 1.00/0.58/0.36/0.23 |
Accepted-edit update (25e, 25j): every credit (terminal only, shaping, one flip, Shapley M 2/8, groups of 2/3) ends on
the same plateau 1.00/0.61-0.64/0.37-0.40/0.24-0.27 in both seeds; no differences.
Reading: (1) the Dreamer's world model (a verifier learned from the agent's own answers and rewards) gives a much
better signal than the raw terminal reward and than per-person shaping, with the policy gradient. (2) The
segmentation ablation goes against fine credit: per person (mean of 3 seeds 0.54 at 2 people) ~ terminal only (0.53);
pairs 0.88 and good in every seed; groups of 3 / the whole answer reach 1.00 in 2 seeds and fail in the third. With an
imperfect verifier, single-person flips change its answer little and noisily; coarser flips give larger, more
reliable differences, but too coarse loses the per-decision information. (3) The control without any changes (the world model's value of the answer minus the group's mean) is
in between (see table): part of the gain is the critic itself, part the counterfactual. (4) Third seeds: seed 2: terminal only 0.55, persons 0.57, pairs 0.88, groups of 3 0.50, whole answer 0.46 at 2 people. Over 3 seeds at 2 people: pairs 0.84/0.93/0.88 (the only one good in every seed), groups of 3 1.00/1.00/0.50, whole answer 0.99/1.00/0.46, critic without changes 0.88/0.53/0.87, persons 0.55/0.51/0.57, terminal only 0.45/0.60/0.55, shaping 0.45/0.46.
(5) With the accepted-edit update everything reaches the plateau fast and stays there: there the credit does not
matter. None of the terminal-reward runs gets past the plateau that supervised transformers leave at 10-15k updates.
(6) Five seeds (exp25l adds seeds 3-4, 2026-12-04), policy gradient, mean at 2/3/4/5 people (2 people per seed):
| credit | 2 people, seeds 0-4 | mean 2/3/4/5 |
|---|---|---|
| terminal only (GRPO-style) | 0.45 0.60 0.55 0.56 0.50 | 0.53/0.36/0.22/0.14 |
| manual shaping (4 seeds) | 0.45 0.46 0.59 0.50 | 0.50/0.32/0.20/0.13 |
| world model as a critic, no changes | 0.88 0.53 0.87 0.57 0.69 | 0.71/0.46/0.27/0.18 |
| Shapley, players = persons | 0.55 0.51 0.57 0.53 0.67 | 0.56/0.35/0.22/0.14 |
| Shapley, players = pairs | 0.84 0.93 0.88 0.76 0.84 | 0.85/0.53/0.32/0.21 |
| Shapley, players = groups of 3 | 1.00 1.00 0.50 0.91 1.00 | 0.88/0.53/0.31/0.20 |
| one player = the whole answer | 0.99 1.00 0.46 1.00 0.89 | 0.87/0.52/0.31/0.21 |
Pairs beat terminal only in every seed (all 5 above all 5: one-sided Mann-Whitney p = 1/252 = 0.004); coarser
players are as good on average but fail in one seed; per-person players are no better than terminal only.
(7) Number of orders M with pairs as players (exp25m adds M 2, 4, 16; seeds 0-4; M 8 from (6)):
| M | 2 people, seeds 0-4 | mean 2/3/4/5 | wall time per run |
|---|---|---|---|
| 2 | 0.94 0.88 0.65 0.80 0.97 | 0.85/0.52/0.31/0.19 | 970-1590 s |
| 4 | 0.85 0.71 0.76 0.70 0.90 | 0.78/0.46/0.28/0.18 | 1090-1850 s |
| 8 | 0.84 0.93 0.88 0.76 0.84 | 0.85/0.53/0.32/0.21 | 1840-3000 s |
| 16 | 0.94 0.94 0.96 0.82 0.91 | 0.91/0.55/0.33/0.21 | 2630-2820 s |
Every M beats terminal only in every seed (M 2: all five above all five). M 16 is the best and the steadiest, but
not significantly better than M 8 at five seeds (one-sided Mann-Whitney p = 0.075); M 2 is as good as M 8 on average
with a larger spread. Times depend on the server's load (other runs shared the GPUs) and only roughly show the cost.
(8) Learning speed and stability (from the curves, test every 1000 updates, 2 people):
| credit | seeds reaching 0.75 | at update (sorted) | mean accuracy over the curve | spread of final (sd) | largest drop from a peak (mean / max) |
|---|---|---|---|---|---|
| terminal only | 0/5 | - | 0.48 | 0.05 | 0.03 / 0.03 |
| manual shaping | 0/4 | - | 0.45 | 0.05 | 0.02 / 0.02 |
| critic, no counterfactuals | 2/5 | 14k, 15k | 0.58 | 0.15 | 0.07 / 0.11 |
| Shapley, single decisions | 0/5 | - | 0.49 | 0.06 | 0.03 / 0.07 |
| Shapley, pairs, M 2 | 4/5 | 10k, 11k, 12k, 17k | 0.70 | 0.11 | 0.04 / 0.08 |
| Shapley, pairs, M 8 | 5/5 | 9k, 12k, 13k, 15k, 25k | 0.71 | 0.06 | 0.03 / 0.07 |
| Shapley, pairs, M 16 | 5/5 | 9k, 12k, 12k, 14k, 17k | 0.74 | 0.05 | 0.03 / 0.08 |
| Shapley, groups of 3 | 4/5 | 5k, 6k, 9k, 16k | 0.74 | 0.19 | 0.04 / 0.15 |
| Shapley, whole answer | 4/5 | 4k, 7k, 11k, 15k | 0.74 | 0.21 | 0.04 / 0.07 |
Reading: pairs are the only setting that reaches 0.75 in every seed; coarser players are faster when they work but fail
in one seed; no regime collapses after learning (largest drops <= 0.15).
(9) How often the credit's sign is right (logged during training: a decision whose answer differs from the truth
should get a negative credit; share over decisions with a non-zero credit; mean over seeds):
| credit | updates <= 5000 | updates > 25000 | share of decisions with a non-zero credit (> 25000) |
|---|---|---|---|
| critic, no counterfactuals | 0.56 | 0.64 | 0.62 |
| one change at a time (2 seeds) | 0.59 | 0.71 | 0.88 |
| Shapley, single decisions | 0.66 | 0.80 | 0.97 |
| Shapley, pairs, M 2 / 8 / 16 | 0.60 / 0.65 / 0.65 | 0.80 / 0.85 / 0.80 | 0.75 / 0.84 / 0.86 |
| Shapley, groups of 3 | 0.65 | 0.79 | 0.86 |
| Shapley, whole answer | 0.62 | 0.77 | 0.85 |
Reading: the sign is about as often right with single decisions as with pairs (0.80 vs 0.80-0.85 late, 0.66 vs 0.65
early), so the sign alone does not explain why single-decision players fail; the explanation is open (candidates:
the size of the credit, or credits of the decisions of one wrong answer cancelling each other).

## exp22 (+ exp22b for the CNNs): CIFAR-10 (cells_cifar.py), 30 epochs, test accuracy, seeds 0/1
| system | params | credit | accuracy | peak memory | time |
|---|---|---|---|---|---|
| loop: one conv block w64, 0..8 rewrites | 93k | gradient | 0.803 / 0.804 | 1225 MB | ~360 s |
| loop w64, 4..8 rewrites | 93k | gradient | 0.831 / 0.832 | 1225 MB | ~400 s |
| loop w96, 0..8 | 207k | gradient | 0.840 / 0.842 | 1743 MB | ~530 s |
| loop w64, 0..8 | 93k | Dreamer, beta 0.1 / 0.3 (batch-mean step) | 0.576-0.595 / 0.571-0.594 | 790 MB | ~265 s |
| loop w64, 0..8 | 93k | Dreamer, per-sample step | 0.325 / 0.343 | 790 MB | |
| loop w96, 0..8 | 207k | Dreamer, beta 0.1 | 0.648 / 0.646 | 1081 MB | ~320 s |
| loop w64, 0..8 / 4..8 | 93k | Dreamer + disputes, learned inverse (DTP-like) | 0.479-0.509 / 0.480-0.481 | 1831 MB | ~580 s |
| CNN w18 (3 stages) | 92k | gradient | 0.832 / 0.829 | 526 MB | 62 s |
| CNN w27 | 206k | gradient | 0.867 / 0.865 | 525 MB | 120 s |
| ViT d64 | 209k | gradient | 0.786 / 0.785 | 489 MB | ~245 s |
| ViT d96 | 461k | gradient | 0.807 / 0.804 | 636 MB | ~245 s |
| ResNet (same block, untied) | 611k | gradient | 0.878 / 0.883 | 1231 MB | ~520 s |
Reading: the loop trained by the gradient beats the ViTs (93k: 0.83 vs 0.81 of the 461k ViT) but only ties the plain
CNN of the same size (0.83 vs 0.83 at 93k; 0.84 vs 0.87 at 206k) at 2-3x the memory and 6x the time. The Dreamer
(only the last rewrite learns) is 25 points below the gradient: with 0 rewrites it already gives 0.52-0.55, so the
rewrites add only ~6 points (the same picture as on K&K: rewrites that are never last get no credit). Disputes with a
learned inverse are worse than none. (CNN first failed: GroupNorm(8, 18); fixed to gcd groups, cnn26 -> cnn27.)
Related work for the disputes: target propagation (Lee et al. 2015, difference TP; Meulemans et al. 2020;
Ernoult et al. 2022): with the exact Jacobian it is the gradient; learned inverses lag the gradient there as here.

## exp26 / exp27 (2026-12-04, night): the Dreamer with gradient hints (the user's request; K&K labels / CIFAR-10)
Request: the Dreamer gets, besides the chain (a rewrite's input x and the wanted change v of its output), a hint:
g = this one rewrite's derivative applied to v (one backward pass through this expert only; for a non-differentiable
expert g = 0 and a flag says so), without being made to use it. Built as --prop dream (cells_kk.py, cells_cifar.py):
D(x, v, g, flag) gives the wanted change u of the rewrite's input, which becomes v of the previous rewrite; D learns
f(x + u) - f(x) = v with u small (--lam 0.1), through this one rewrite; D is training-only (no test-time parameters).
My additions, in the order they were tried: (1) the hint fed as its direction plus log(|g| / |v|) (fed raw it made
NaN: |g| is up to 1e10 |v| at some cells); (2) --check: a proposal is run forward and kept if the output moves
towards v (cosine > c), scaled by the best factor in [0, 1]; (3) --dwarm: D learns for the first 2000 updates with
its answers unused; (4) --dform mix: D's answer is per cell a weight >= 0 of the hint's direction plus a weight >= 0
of v (always a descent direction; D may put the hint's weight to 0); (5) --shap M: Shapley acceptance of all wanted
changes by real forward runs (segments of 2 outputs), learn only where the value is > 0; (6) --size raw: the
readout's gradient as is (no fixed step size): with the exact direction back and --beta 1 the Dreamer is exactly the
gradient (CPU check: identical loss at every step); (7) bug fix: D's loss divided by 0 when every proposal was
refused (NaN, D dead for good).
K&K, one-layer loop d128, 4..8 rewrites, 2/3/4/5 people (seed 0 unless said):
| variant | updates | 2/3/4/5 |
|---|---|---|
| exact direction back (jac), fixed step size (exp24r, 3 seeds) | 60000 | mean 1.00/1.00/0.96/0.79 (gradient: 0.89 at 5) |
| jac + forward check (cos > 0) | 30000 | 0.92/0.49/0.32/0.22 (without the check 1.00/1.00/0.94/0.80) |
| jac + forward check (cos > 0.5), seed 2 | 28000 (stopped) | 0.71/0.41/0.25/0.15 |
| D free, hint, lam 0.1 / 0.01 (4 + 3 seeds) | 2000-4000 (stopped) | constant answer (0.20-0.31 at 2): D's answers grow 17-240x the wanted change along the chain |
| D free, no hint (3 seeds) | 2000-4000 (stopped) | constant answer 0.31 at 2 (= only the last rewrite learning) |
| D free + check 0.5 / 0 + warm-up, hint or not | 4000-12000 (stopped) | constant answer 0.31; during the warm-up D's error is 0.02-0.10, once its answers are used it is 9-41 |
| D mix, hint (4 seeds) | 15000-17000 (stopped) | 0.49/0.30/0.20/0.13; 0.68/0.43/0.27/0.19; 0.54/0.33/0.21/0.14; 0.77/0.33/0.21/0.14 (D's error 0.03-0.13, cos(u, g) 0.8-0.9: it follows the hint) |
| D mix, no hint | 8000 (stopped) | 0.54/0.32/0.19/0.14 |
| D mix + Shapley acceptance (M 2), hint / no hint | 4000-5000 (stopped) | 0.43-0.51 at 2; accepted 98-100% of the changes (no filtering) |
| raw size (exp26f/g): only the last rewrite learns, 0..8 rewrites (2 seeds) | 30000 | 0.99/0.50/0.29/0.21; 0.99/0.51/0.32/0.21 (= the fixed-size root's plateau) |
| raw size: D mix, hint (2 seeds) / D free, no hint | 4000-6000 (stopped) | 0.48-0.50 at 2 (D's error grows to 13-255) / constant answer |
| raw size: D mix, no hint (no derivative anywhere) | 30000 | 0.99/0.56/0.33/0.20 (the early rewrites learn: root alone gives 0.31 at 2 with 4..8 rewrites) |
| raw size: D mix, no hint, seeds 0/2/3/4 | 60000 | 0.97/0.52/0.34/0.21; 0.93/0.47/0.27/0.18; constant 0.31; constant 0.19 (D's error grows to 5-200) |
CIFAR-10 (loop w64, 4..8 rewrites, 30 epochs): jac 0.805 (gradient 0.831, Dreamer root 0.58); D free + check: NaN
(the bug above), then cells blow up (loss 1e12), 0.21-0.22; D mix, hint / no hint: 0.29-0.33 / 0.45 at epoch 18-21
(stopped); D mix, no hint, raw size: 0.47 / 0.53 (2 seeds, 30 epochs).
Reading: (1) a learned D, with or without the hint, does not help: the free form compounds its errors along the
chain (the answers become the next wanted changes), the mix form is stable and follows the hint, but its per-cell
weights (chosen to reproduce v at the next rewrite) are worse than the hint's own sizes and learning stays below the
root's plateau. (2) Any change of the hint's sizes hurts: the forward check (only scaling and dropping) costs the
exact direction most of its gain (0.92 vs 1.00 at 2, 0.22 vs 0.80 at 5 people). (3) My fixed step size was the cause
of the gap between the exact direction back and the gradient (0.79 vs 0.89 at 5 people): with the raw size they are
the same computation. (4) Without any derivative, D mix (no hint) gets credit to the early rewrites (0.97-0.99
at 2 people vs 0.31 for the root alone) but only up to the common plateau, and 2 of 4 seeds collapse by 60000.

## My own additions (the user's design does not have them)
1. Random number of rewrites (lengths) per batch; the last rewrite is the one that learns (root).
2. Wanted change = a step along the readout's derivative: fixed size (S3), or beta times the cells' size; per puzzle
   the same step (sample) or sized by the batch mean (batch: a puzzle that still needs more gets more); absolute
   size (per element 1) for the disputes, because the relative size made the cells grow.
3. Wanted change applied to the expert's output before a non-differentiable write.
4. Shapley acceptance of the Dreamer's edits (an edit is learned only if its Shapley value is positive, exp23).
5. Disputes for loops of transformer layers / conv blocks: the Dreamer's model of a rewrite, learned from forward
   runs only (noise 0.1 of the cells' size): a global inverse (a layer of the same kind, reconstruction), a local
   inverse (input + wanted output change -> input change; identity + learned correction), a sensitivity model
   (G(x, v) fits <v, f(x + dx) - f(x)>, 3000 root-only updates first); the later change's size kept going back
   (--resize keep: harmful) or not; the exact direction (derivative through one rewrite) only as a diagnostic.
6. K&K: text format, embedding (statement-local positions, random statement ids and names), readout from the
   speaker's NAME cell (or the mean of the statement's cells), 4..8 rewrites and a mixed schedule.
7. Terminal reward: the world model = a learned verifier (puzzle + answer -> right?), the edits = flipped answers,
   exploration 0.2 and entropy bonus 0.01 for every arm; the accepted-edit update (credit -> target).
