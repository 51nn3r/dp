# Critique of the recursive Dreamer: what works, what does not, how to fix it, where Shapley fits

2026-12-02, while the author slept. Russian copy: CRITIQUE_rdreamer_ru.md. Checks: the server runs exp12
(runs_server/exp12_recursive_dreamer) and a table version of the same chain without a neural network (toy_em.py, tables
by toy_tables.py, results in runs/exp13_toy_credit/). In the toy only credit assignment is left and the author's search
problem can be solved exactly ("a perfect Dreamer"): step t gives z_t from a table of (its input, the previous value),
one table per step; only the final answer is known; full length; 1500 updates x 256 tasks; 3 seeds; seconds per run.

## Summary
1. The cost accounting is correct: a fully dug tree costs exactly -log of the path's probability. The method is a known
   scheme: "find an explanation of the answer (what the middle values should have been) -> teach each step its value"
   (hard EM / auxiliary coordinates); the Dreamer is a learned search for explanations. A good basis.
2. The main defect: the system learns from one cheapest explanation. While it is untrained the cheapest one is "no
   edits": only the last step learns, a stable trap. Even the perfect search gives exactly what last-step-only gives:
   chain3 0.23 vs 0.23, chain5 0.23 vs 0.23. Neither the Dreamer nor the world model is at fault.
3. Fix: learn from the distribution of explanations, not from the best one. Costs are -log p, so explanations have
   natural probabilities ~ exp(-cost). Two ways:
   - draw an explanation with that probability (the author's forward recursion, every step paying its own -log p,
     draws exactly that, checked): chain2 0.96, chain3 0.90; but chain5 0.25 with one draw per task; with 16 draws per
     task chain5 0.74;
   - soft targets: each step gets the distribution of what it should have output, over all explanations (the
     author's "a direction to shift to", made exact). Learning from them with no gradient between steps equals the
     gradient of log p(right answer) exactly (checked to 1e-9): chain5 0.71, as with the gradient itself.
4. Every step must pay, not only the ends of accepted segments; else the choice leans to "no edits" (tree3 0.31 vs
   0.84).
5. The test does not test credit assignment now: the length curriculum (short tasks give every middle node its right
   answer), one shared expert for all steps (in the toy last-step-only with a shared table solves chain3 at 1.0) and, at
   full length, the last step seeing all inputs (an ordinary transformer solves tree3 at 1.0) make it trivial.
6. A win is possible only where there is no gradient (non-differentiable steps, black boxes); there the competitor is
   REINFORCE: chain2 1.0, chain3 already 0.35.
7. Shapley does not cure the main defect (checked: 0.21). Its place: splitting credit between cells that act only
   together or stand in for each other, and choosing what to edit together in large states, computed in the world
   model's imagination.
8. Plan: section 3.

## 1. The method as a formula
Step t gives p_t(z_t | input) and runs greedily. The Dreamer sets waypoints (wanted states). A tree of waypoints costs
the sum over accepted segments of the mismatches at their ends (-log p). Learning: every accepted end learns its goal
by its own gradient. Full dig to single steps: cost = -log p(path, answer | input), its minimum the most probable path.
An accepted segment: the steps inside run greedily for free, the difference from a probabilistic model (summary point
4). Alternating "best tree -> teach the ends" is hard EM. Close known work: the method of auxiliary coordinates
(Carreira-Perpinan & Wang 2014), target propagation; the recursion over waypoints resembles sub-goal trees in planning.
New here: a learned Dreamer with a world model as the search for explanations, recursive segments, no gradient between
steps.

## 2. The parts
### 2.1 Teaching a step its goal (accept): works
Theory: the M-step of EM, local. Practice: the oracle (true values at wrong steps) 1.0 on the server and in the toy at
every length within 100 updates. Verdict: with the right targets the system learns fast; the difficulty is finding them.

### 2.2 The cost accounting: correct
Optimal substructure: the best tree of a segment = min(accept, min over the waypoint of left + right); the parts are
independent given the waypoint (the state at the cut is complete); 'answer := right' gives exactly 0. The whole-state
mismatch matched enumeration cell by cell (rdreamer.py --check). No errors.

### 2.3 Learning from one cheapest explanation: the main defect
Theory: untrained steps give near-uniform distributions; any edit costs about log 7 = 1.95 nats and gains nothing.
The cheapest explanation is "no edits": only the last step learns, on a garbage input, and learns to ignore it; then
edits are even more useless. A stable fixed point of hard EM (posterior collapse: the decoder stops looking at the
code). More time for the Dreamer does not help: the perfect search ends there too.
Practice: toy, last-step-only / perfect search / one-at-a-time greedy / most probable path (hard EM): chain3
0.23 / 0.23 / 0.23 / 0.24, chain5 0.23 / 0.23 / 0.23 / 0.23. Server: no profitable hard edit found; the main Dreamer did
not edit; the author's old version (without my check) stopped editing within ~100 updates by itself.
Fix: learn from the distribution of explanations.
(a) One explanation drawn ~ exp(-cost / T), T = 1. Not a heuristic: costs are -log probabilities, so this draws
explanations from their own distribution and on average equals the gradient of log p(right answer) (Fisher's
identity). It starts because at first all explanations cost about the same; targets consistent across tasks (the true
mechanism) accumulate, random ones cancel. Toy, the author's objective with a soft choice: T = 1: chain2 0.96, chain3
0.80, chain5 0.24; T = 0.5: 0.81 / 0.27 / 0.23; cooling 3 -> 0.3: 0.96 / 0.41 / 0.23; the author's forward recursion
paying every step (2.4): 0.96 / 0.90 / 0.25. "Soft first" is right, "then strict" down to cold is not: keep T = 1. At
length 5 one draw per task is too noisy; 16 draws per task: chain3 0.88, chain5 0.74. Even after 5000 updates one draw
reaches only 0.37 and the exact gradient 0.74: length 5 from scratch at full length is hard for every method.
(b) Soft targets: each step gets the distribution of what it should have output, over all explanations. Learning from
them with no gradient between steps equals the gradient of log p(answer) exactly (checked: difference 1.4e-9 at size
1e-2): the "an expert can be anything, no differentiable chain" principle does not prevent a full likelihood gradient.
Toy: chain3 0.74, chain5 0.71, as the gradient itself. This is the author's "give the direction to shift to", made
exact.
For the Dreamer: best, predict soft targets (the distribution of "what this step should have output given this
trajectory and this answer"); simpler, draw several trees per task ~ exp(-cost) and average; train with maximum
entropy (entropy weight T = 1, everything in nats; soft critic values -log sum exp(-cost) instead of the mean). The
author's variant has entropy weight 0.01 now, hence its collapse to accept.

### 2.4 Pay for every step, not only the ends
Theory: inside an accepted segment the greedy steps are free; this pulls the choice to "no edits" even at T = 1. If
every step pays its -log p, a tree costs -log p(path); with forward-only cuts (waypoints in order) each path has exactly
one tree and the soft choice is the exact draw of paths. Check: the author's forward recursion paying every step matched
the exact distribution (distance 0.013 at noise 0.025). Practice: tree3, soft choice with free inner steps 0.31, paying
all (the exact draw) 0.84.

### 2.5 One task often cannot tell the culprit
Theory: if the answer can be "tuned" by another cell, a wrong cell is covered by a wrong value of another (always so
for addition and subtraction mod 7); the true explanation only differs by being the same in every task. Practice (tree3,
the answer step right, both leaves confidently wrong; 3 seeds x 20000 tasks): editing one leaf pays in 83% of them;
the exact search fixes both leaves to the truth in only 2-3%, one-at-a-time in 0%. Conclusion: a hard choice teaches
noisy tunings; the distribution of explanations lets the truth accumulate (another argument for 2.3).

### 2.6 Search quality: not the bottleneck now
With the hard choice even the perfect search fails. After the fix the Dreamer approximates the distribution of
explanations or soft targets: an ordinary soft-RL or learned-inference problem. One-at-a-time search is bad where two
edits are needed at once; a soft choice, a soft critic and Shapley (section 4) soften that.

### 2.7 World model and imagination: work
Imagined vs real recomputation cost: 0.85-0.98; the author's old version 0.06-0.74 (random edits change the system
fast). Advice: train the world model more often than the system while the Dreamer edits a lot.

### 2.8 Test task and metrics: they test the wrong thing
- Curriculum: short tasks give every middle node its right answer; last-step-only solves chain5 at 1.0.
- A shared expert for all steps: what the last step learns works in the early ones (toy with a shared table:
  last-step-only solves chain3 at 1.0; with separate tables 0.23). Our system's experts are shared, differing only by
  the clock and the visible part of the program.
- Full length: a step sees all inputs and ops, so the last step can compute the answer itself: an ordinary transformer
  solves tree3 at 1.0, ordinary training of the same system 0.34.
- "Step equals the truth" misleads: the middle code can be relabelled (toy: ordinary training solves chain3 with the
  middle steps matching the truth 0.14).
Fix: a task where the chain is necessary and the steps differ: a step sees only the cells, its op and its own input
(streaming), different modules per step (a heterogeneous chain); metrics: the answer plus interventions ("change a cell
-> the answer changes as it should").

### 2.9 No gradient between steps: the method's niche
The method only needs to run steps, know their probabilities and teach each on its input. Toy, full length, chain2 /
chain3 / chain5 / tree3: ordinary training (straight-through) 0.88 / 0.90 / 0.78 / 0.92; the exact likelihood gradient
0.91 / 0.74 / 0.71 / -; gradient-free soft targets (2.3b) - / 0.74 / 0.71 / -; gradient-free one draw 0.96 / 0.83 /
0.25 / 0.84; reward only (REINFORCE) 1.0 / 0.35 / 0.24 / -. Gradient-free, the method (2.3b) equals the likelihood
gradient mathematically; REINFORCE fails from length 3. Conclusion: a real win is where there is no gradient: discrete
memory, hard routing, tools, frozen LLM blocks with local adapters.

### 2.10 Cost
Server: the Dreamer spends 5-15 M system steps vs 1.5 M for ordinary training. Soft targets need the steps'
probabilities at different inputs: cheap for small states (exact forward-backward), for large ones exactly the
Dreamer's job.

## 3. How to make it sensible
1. The author's variant, code changes (small): every step pays its -log p; the Dreamer chooses ~ exp(-cost) (entropy
   weight 1, soft critic), several trees per task; better, the Dreamer outputs soft targets (a distribution of values
   per step) and the steps learn from them. Run on c3f, t3f next to the current runs.
2. A task where the chain is necessary and the steps differ (streaming input, different modules), plus a black-box
   variant without straight-through. Compare with REINFORCE (the only gradient-free competitor), with exact soft EM (the
   reference when the state is small) and with ordinary training where possible (an upper bound).
3. Metrics: the answer plus interventions.
4. Shapley: section 4.
5. CIFAR / NLP: vector states, cost = -log of a Gaussian with a learned sigma; an edit is a vector shift, the soft
   target the mean shift; the point is the non-differentiable parts.
Is there something better? When the state is small (the registers), exact soft EM does the same without a Dreamer or a
world model, and it equals the likelihood gradient. The Dreamer is justified where exact inference is impossible
(large or continuous states, long chains): then it is a learned inference network (like a VAE's encoder or wake-sleep's
recognition network) predicting soft targets. A strong and honest framing of the topic: "the Dreamer as a learned
inference network (amortized soft EM) assigns credit in chains of non-differentiable modules; with exact inference this
equals the likelihood gradient, while REINFORCE fails there; Shapley splits credit between cells and suggests what to
edit together". Steps 1-2 must confirm it.

## 4. Shapley
Does not cure the main defect: on tree3, weighting the explanations "one cell edited" by Shapley gives 0.21 (=
last-step-only). Nor can it say which value is right: only consistency across many tasks can (2.5).
Where it fits:
1. Inside an edit of several cells: who learns and how much. Game: players = the changed cells, v(S) = the gain of
   applying only the changes in S. With interactions single probes lie (two cells needed together: one gives 0, "remove
   one" gives each the whole gain; with tuning the reverse). Shapley gives fair shares summing to the total gain, exactly
   the author's accounting; without interactions it equals the ordinary single gain. Use: a cell's producer learns with
   weight ~ its share; cells with share <= 0 dropped from the edit (a minimal edit, less damage).
2. Where to edit (the cells' blame): the game "which cells may change": v(S) = the best cost when only the cells in S
   may be edited; for 2-3 cells exhaustive, for large states sampled in the world model's imagination with no real
   recomputation. The Dreamer edits high-blame cells first. This covers the one-at-a-time search's weakness (two edits
   needed at once) and is literally the thesis title: Shapley-based credit assignment computed by the Dreamer in
   imagination.
3. The baseline for absent players: what the system would do itself, not "empty" (as in Counterfactual Shapley CA, Li
   et al., 2026).
To check: 4-6 cells at the cut (tree7, streaming chains with several registers): Shapley's choice of the cell set vs
single edits vs exhaustive search, by quality and by number of recomputations.

## 5. Numbers

Legend: oracle = true values at every step; root = only the last step learns; tree = the author's objective, perfect
search, hard choice; greedy = one-cut-at-a-time search by immediate gain (as the server's exhaustive arm); treeT* = the
author's objective with a soft choice at a temperature; spine = the author's forward recursion, every step pays its own
-log p, soft choice (= the exact draw of explanations); viterbi = the most probable path (hard EM); sample = one
explanation from the exact distribution (stochastic EM); sampleK16 = 16 of them per task; softem = soft targets (exact
soft EM, equal to marg); marg = the gradient of log p(answer); st = ordinary training (straight-through); reinforce =
reward for the answer only. A cell: mean accuracy (per seed).

**Chains, a table per step, 1500 updates**

| method | chain2 | chain3 | chain5 |
|---|---|---|---|
| oracle | 1.00 (1.00, 1.00, 1.00) | 1.00 (1.00, 1.00, 1.00) | 1.00 (1.00, 1.00, 1.00) |
| root | 0.29 (0.26, 0.34, 0.27) | 0.23 (0.22, 0.22, 0.23) | 0.23 (0.23, 0.23, 0.22) |
| tree | 0.74 (0.79, 0.82, 0.62) | 0.23 (0.22, 0.22, 0.25) | 0.23 (0.23, 0.23, 0.22) |
| greedy | 0.74 (0.79, 0.82, 0.62) | 0.23 (0.22, 0.22, 0.25) | 0.23 (0.23, 0.23, 0.22) |
| treeT1 | 0.96 (1.00, 0.87, 1.00) | 0.80 (0.77, 0.88, 0.74) | 0.24 (0.24, 0.24, 0.24) |
| treeT0.5 | 0.81 (0.83, 0.83, 0.78) | 0.26 (0.26, 0.25, 0.28) | 0.23 (0.23, 0.24, 0.23) |
| treeT3to0.3 | 0.96 (1.00, 0.87, 1.00) | 0.41 (0.34, 0.52, 0.37) | 0.23 (0.22, 0.23, 0.23) |
| viterbi | 0.63 (0.67, 0.56, 0.66) | 0.24 (0.23, 0.24, 0.24) | 0.23 (0.22, 0.23, 0.23) |
| sample | 0.96 (1.00, 1.00, 0.88) | 0.83 (0.97, 0.66, 0.86) | 0.25 (0.24, 0.26, 0.26) |
| sample3to1 | 1.00 (1.00, 1.00, 1.00) | 0.37 (0.30, 0.38, 0.42) | 0.23 (0.22, 0.24, 0.22) |
| marg | 0.91 (1.00, 0.72, 1.00) | 0.74 (0.67, 0.77, 0.78) | 0.71 (0.80, 0.65, 0.69) |
| st | 0.88 (0.83, 0.82, 1.00) | 0.90 (1.00, 1.00, 0.70) | 0.78 (0.99, 0.58, 0.76) |
| reinforce | 1.00 (1.00, 0.99, 1.00) | 0.35 (0.36, 0.35, 0.35) | 0.24 (0.24, 0.24, 0.23) |

**The author's forward recursion with both fixes**

| method | chain2 | chain3 | chain5 |
|---|---|---|---|
| spine | 0.96 (0.87, 1.00, 1.00) | 0.90 (0.82, 0.88, 1.00) | 0.25 (0.24, 0.25, 0.26) |

**One draw vs 16 and soft targets**

| method | chain3 | chain5 |
|---|---|---|
| sampleK16 | 0.88 (0.88, 0.87, 0.88) | 0.74 (0.88, 0.70, 0.64) |
| softem | 0.74 (0.67, 0.77, 0.78) | 0.71 (0.80, 0.65, 0.69) |

**chain5, 5000 updates**

| method | chain5 |
|---|---|
| treeT1 | 0.27 (0.27, 0.25, 0.30) |
| sample | 0.37 (0.45, 0.27, 0.39) |
| marg | 0.74 (0.80, 0.64, 0.78) |
| st | 0.83 (1.00, 0.49, 1.00) |

**One table shared by all steps (a shared expert)**

| method | chain3 | chain5 |
|---|---|---|
| root | 1.00 (1.00, 1.00, 1.00) | 1.00 (1.00, 1.00, 1.00) |
| tree | 1.00 (1.00, 1.00, 1.00) | 1.00 (1.00, 1.00, 1.00) |
| treeT1 | 1.00 (1.00, 1.00, 1.00) | 1.00 (1.00, 1.00, 1.00) |
| viterbi | 0.43 (0.28, 0.34, 0.66) |  |
| sample | 1.00 (1.00, 1.00, 1.00) |  |
| marg | 1.00 (1.00, 1.00, 1.00) |  |
| st | 1.00 (1.00, 1.00, 1.00) |  |
| reinforce | 1.00 (1.00, 1.00, 1.00) |  |

**Confident random initialisation (scale 1.0)**

(init1: not finished yet; refresh with python3 toy_tables.py)

**tree3**

| method | tree3 |
|---|---|
| oracle | 1.00 (1.00, 1.00, 1.00) |
| root | 0.21 (0.22, 0.21, 0.21) |
| exact | 0.21 (0.22, 0.21, 0.21) |
| greedy | 0.23 (0.22, 0.26, 0.21) |
| soft1 | 0.31 (0.35, 0.27, 0.31) |
| soft0.5 | 0.35 (0.33, 0.35, 0.36) |
| sample | 0.84 (0.78, 0.88, 0.87) |
| st | 0.92 (1.00, 0.87, 0.88) |

The 'two leaves' example (and_demo, 3 seeds x 20000 tasks; the answer step right, the leaves confidently wrong): both
leaves wrong in 72% of the tasks; editing one leaf pays in 83% of them, two in 84%; Shapley blames both leaves in 79%;
the exact search fixes both leaves to the truth in 2-3%, the one-at-a-time search in 0%.
Checks: the forward recursion paying every step draws exactly the posterior (distance 0.013 at noise 0.025); the soft
EM gradient = the gradient of log p(answer) (difference 1.4e-9 at size 1e-2).
Server (exp12, before the fixes): the oracle at full length 1.0; at full length every variant about 0.25-0.35, the
ordinary transformer 1.0 on tree3; with the curriculum chain5: last-step-only 1.0, ordinary training 1.0, the main
Dreamer 1.0; the world model 0.85-0.98; the author's old version stopped editing within ~100 updates.
