# Experiment 28 (2026-12-04, night): drivers — a SAT solver as a non-differentiable expert (cells_drv.py)
Russian copy: NOTES_exp28_ru.md. Code: cells_drv.py (docstring = the design). Jobs: runs/exp28*_jobs.json.

## Design (formats left to me by the user; the user's idea: the solver also returns one solution)
- Tasks (7 tokens per row): cnf (one CNF formula with one solution; asking = copying the clauses), multi (2-4
  formulas, answer = how many are satisfiable), kk (knights and knaves; asking = translating statements into clauses).
- A step mixes experts per cell: h <- h + w_tf (layer(h) - h) + w_sat d_sat, w = softmax(router(h)).
- Question (typed fields, format errors impossible): every cell may ask one clause: emit?, group (pointer to a FORM
  cell), 3 literals (NONE / POS / NEG + pointer to an entity cell). Read by the reader (the driver's own small net on
  detached cells). Exact solver per group (all assignments of its pointed variables).
- Answer, as learned vectors: at a variable its value in the first solution and fixed / free; at a header the status
  (one / several / none / too many variables).
- Reader credit: dreamer (alternatives sampled from the reader, run through the solver, kept if the first-order
  predicted loss change is negative), reinforce, oracle (true clauses), off (no driver).
My additions: typed fields instead of text; detached reader; the reader asks with chance ~0.05 at first; later
(exp28b/c) the wanted change of the cells after the step instead of the router-scaled driver output; the reader's own
attention layer (it can read any cells); alternatives that change one random row; the share of accepted alternatives
that move the solver's answer closer to / farther from the true clauses' answer (diagnostic).

## Check of the pieces
Solver + true clauses: one solution and the right values in 100% (cnf n 4 and 7, kk 3 and 6), multi count right 100%.

## exp28: oracle and baselines (10000 updates, seed 0; accuracy = whole answer right)
| task | arm | sizes | accuracy | without the driver's output |
|---|---|---|---|---|
| cnf (train 3-6 vars) | oracle (true clauses) | 3/4/5/6/8/10 vars | 1.00 everywhere | 0.12/0.08/0.04/0.01/0.00/0.00 |
| cnf | off (no driver) | | 0.25/0.15/0.08/0.03/0.00/0.00 | |
| kk (train 2-5) | oracle | 2..8 people | 1.00 everywhere (already at update 1000) | 0.30 ... 0.00 |
| kk | off | | 1.00/0.62/0.39/0.25/0.17/0.12/0.06 | |
| multi (train 2-3 formulas) | oracle | 2/3/4 formulas | 1.00/0.99/0.70 | 0.23/0.12/0.09 |
| multi | off | | 0.48/0.42/0.33 | |
Reading: when the questions are right, the rest of the system learns to use the solver's answer within 1000 updates
and solves every size, including sizes never trained on (8-person K&K 1.00 vs 0.06 without the driver).

## Learning to ask (exp28, 28b, 28c, 28e): it does not learn
| arm | after | solver's answer = true clauses' answer | router weight on the driver | note |
|---|---|---|---|---|
| cnf / kk reinforce | 10000 | 0.00 | cnf 0.00-0.08, kk 0.07-0.72 | accuracy = the off baseline |
| cnf dreamer (whole question resampled) | 2000 | 0.00 | 0.00 | all questions contradictory (status "none") |
| kk dreamer (whole question) | 2000 | 0.00-0.02 | 0.02-0.71 | mostly "several solutions" |
| cnf / kk / multi dreamer (one row resampled, reader attention, router-independent wanted change) | 1000-2000 | 0.00-0.15 | 0.00-0.12 | cnf: every question contradictory, so every alternative gives the same answer: no signal (won 0); kk: accepted alternatives move the answer farther from the truth as often or more often than closer (0.43-0.74 vs 0.24-0.43) |
| kk / cnf dreamer, learn only the best of 16 (exp28e) | 20000 | 0.00-0.01 (kk seed 2 at 2 people: 0.05) | 2 people 0.33-0.48, 5+ people 0.00-0.03 | sign stable per seed, questions do not improve; accuracy = off baseline |

## Where it is stuck (diagnosis)
1. Both sides start without a reason to move. The rest of the system learns to use the driver only if its answers
   are informative; the reader gets credit only if the rest uses (or would use) the answers. With a random reader
   the answers are noise, the router turns the driver down (weight -> 0), the answer vectors stay random, and the
   wanted change at the driver's output carries no information about which question is right.
2. The space of questions is large and the useful ones are rare: a clause is useful only if its 3 literals point to
   the right variables with the right signs; a few wrong clauses make the whole formula contradictory (cnf: 100% of
   questions "no solution"), and then every alternative gives the same answer.
3. Without credit the reader drifts (its input, the detached cells, changes while the rest learns): the share of
   asking cells went from 0.05 to 0.2-0.99.
Not forced (as agreed): no supervision of the questions, no term making the system use the driver.

## The Dreamer's signal is right up to a sign (exp28d, K&K, one row resampled, M 8)
Share of accepted alternatives that move the solver's answer closer to / farther from the true answer, and to / from
the answer with true and false swapped:
| run | update | closer | farther | closer (swapped) | farther (swapped) |
|---|---|---|---|---|---|
| train 2-5, seed 2 | 500 / 1000 / 1500 | 0.45 / 0.57 / 0.58 | 0.41 / 0.41 / 0.34 | 0.27 / 0.25 / 0.20 | 0.42 / 0.43 / 0.50 |
| train 2-3, seed 0 | 500 / 1000 / 1500 | 0.32 / 0.40 / 0.28 | 0.64 / 0.50 / 0.63 | 0.41 / 0.58 / 0.46 | 0.31 / 0.37 / 0.29 |
Reading: the wanted change of the cells (minus the readout's gradient, (p - y) times a fixed direction) prefers, for
every variable, the value whose answer vector the readout happens to read as "knight" — a fixed sign set by the
random initialisation. In seed 2 that is the true value, in seed 0 the swapped one; in both the preference is
consistent and grows over time. A swapped code is fine (the reader would write the dual formula), so the credit is
informative; it is weak (about 0.57 vs 0.34) and the reader does not yet ask better questions after 1500 updates.
Next: exp28e (below).

## exp28e (learn only the best of M = 16 alternatives per puzzle, 20000 updates): final
K&K, train 2-5 people, three seeds; cnf seed 0 (the multi run and an all-better acceptance run were stopped to free
the cards). Accuracy at 2/3/4/5/6/7/8 people:
| run | accuracy | accuracy with the driver's output zeroed | solver's answer = true clauses' answer | router weight on the driver (2 / 5+ people) | share asking | statuses at 2 people (one / several / none) |
|---|---|---|---|---|---|---|
| kk seed 0 | 1.00/0.64/0.42/0.23/0.16/0.12/0.07 | same within 0.004 | 0.000-0.002 | 0.33 / 0.00 | 0.42-0.76 | 0.04 / 0.96 / 0.00 |
| kk seed 1 | 1.00/0.66/0.40/0.25/0.18/0.12/0.08 | same within 0.004 | 0.000-0.006 | 0.39 / 0.00 | 0.97-0.99 | 0.48 / 0.12 / 0.41 |
| kk seed 2 | 1.00/0.63/0.41/0.22/0.17/0.12/0.06 | same within 0.004 | 0.054 at 2, else 0.000-0.002 | 0.48 / 0.00-0.03 | 0.84-0.94 | 0.16 / 0.42 / 0.42 |
| kk off (exp28, 10000) | 1.00/0.62/0.39/0.25/0.17/0.12/0.06 | | | | | |
| cnf seed 0 (sizes 3/4/5/6/8/10) | 0.25/0.14/0.09/0.03/0.00/0.00 | same | 0.000-0.010 | 0.24 at 3 vars | 0.89-0.92 | (one 0.25 / several 0.75) |
| cnf off (exp28) | 0.25/0.15/0.08/0.03/0.00/0.00 | | | | | |
Sign of the credit over training (share of accepted alternatives moving the answer closer / farther; plain and
swapped true/false), updates 2000 / 5000 / 10000 / 15000 / 20000:
- seed 2, plain: 0.65/0.61/0.64/0.60/0.58 vs 0.23/0.27/0.23/0.27/0.32 (stable the whole run);
- seed 0, swapped: 0.47/0.72/0.61/0.69/0.57 vs 0.23/0.14/0.15/0.14/0.19 (stable from 5000);
- seed 1: plain early (0.63 vs 0.23 at 2000), swapped from 10000 (0.60/0.68/0.55 vs 0.17/0.12/0.21).
- cnf: no accepted alternative in the whole run (won 0): every alternative gives the same answer.
Verdict: unchanged. With 10x more updates and only the best alternative learned, the credit keeps a stable sign per
seed, but the reader still does not ask the right questions (the solver's answer never matches the true clauses'
answer beyond 2 people), the system's accuracy equals both the run without the driver and the same run with the
driver's output zeroed, and at 5+ people the router turns the driver off. At 2 people the reader often gets the
solver to answer "one solution" (seed 1: 48%), but that solution is not the right one: it pins variables (the echo
below) instead of translating the statements.

## Why local credit cannot teach the reader to translate (my reading)
The credit judges a question by whether the solver's answer moves towards what the rest of the system wants. With an
answer that includes one solution, the cheapest way to make the solver *say* the wanted values is to assert them
(clauses that pin variables), i.e. to use the solver as an echo. An echo carries no information the reader did not
already have, so the system gains nothing, but the local credit cannot tell an echo from a faithful translation: both
move the answer the same way. The solver is worth something only when many translated constraints together determine
the answer, and that joint gain is invisible to a one-row, first-order test.

## Options (for the user to choose; not done)
1. Interface that makes an echo impossible: questions built only from pointers to text cells (copy a name, an
   operator, a polarity from the text), with negation / Tseitin done inside the driver (a gate format
   "X iff OP(+-A, +-B)" whose fields are copied). Also shrinks the search space (pointers to nearby cells).
2. Credit for the joint effect: Shapley over the rows of the question with the real final loss as the worth
   (the thesis method applied to tool calls) instead of a first-order one-row test.
3. The Dreamer models the driver: a learned differentiable surrogate of the solver (question -> answer), trained on
   real calls; the reader learns through it (the user's variant B for non-differentiable experts).
4. A few demonstrations of right questions (standard for tool use), then the Dreamer / RL refines.
1 and 2 keep the user's principles (no question labels, nothing forcing the use of the driver); 4 is supervision.
