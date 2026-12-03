# Experiment 15: the weighted-runs fix where only the chain can give the answer (2026-12-02). Code: rdreamer.py; queue:
# rd3.sh; results: runs/exp15_latin/

Russian copy: NOTES_exp15_ru.md. Before: NOTES_fixed_em.md (exp 14), CRITIQUE_rdreamer.md.

## What exp 14 showed (66 runs, 3 seeds)
- No method except the oracle learned to use the chain: the answer did not depend on the early steps (0.00 by
  intervention; the oracle 0.6-0.86).
- c3h 0.25-0.28 for every method = exactly the best guess from the last input alone (0.267: the last function was
  multiplication, 0 gives 0); c5h 0.45-0.58 = mostly the guess from the last inputs (0.42 from one, 0.49 from two);
  backprop and the plain transformer also learned the last two steps. c3f / t3f: the last step computed the answer from
  all inputs it sees (dreamer_em 0.73 in one seed with the answer independent of the early steps): a bypass, not credit
  assignment. REINFORCE: the same constant answer in every seed, loss exactly 0.
- Cause 1: the last step finds an easy partial answer from its own input and stops looking at the cells; then every
  explanation of the early steps is equal for it (ess 8 of 8 throughout), so no signal reaches them, for backprop too.
  My test tasks had such a partial answer (multiplication, skewed random tables).
- Cause 2: the runs collapsed: with equal weights every middle step learned its own random choice, i.e. sharpened;
  the share of choices differing from the system's fell from 0.75-0.85 to 0 by ~1500 updates (em) and ~200
  (dreamer_em: its proposal learned from the system's increasingly fixed runs and dreams); then all 8 runs are the
  same and learning stops. The toy did not show it (a table learns each input separately; a network sharpens
  everywhere at once).
- The small checks crashed: out of GPU memory (K 16-32 x 8 jobs on one card).

## What changed
- Tasks l3, l5: a random Latin square per position (each a permutation for any fixed input), hidden, each step sees only
  the cells and its next input. Without the chain the answer is guessed with 1/7 (checked: ~0.14 from the last input).
- Middle steps learn with w - v (--center 1): w = the run's weight, v = its weight without the answer's factor; v
  estimates the zero-mean part of the gradient, so the estimate stays the same on average, but when the answer favours
  no run the middle steps get nothing instead of sharpening. With the system as proposal v = 1 / K. The last step learns
  the answer with w.
- A uniform share 0.1 in the proposal (--eps_em 0.1): the runs never all become the same; the weights account for it.
- REINFORCE with the usual entropy bonus 0.01 (--rl_ent): a fair competitor.
- Small checks with 4 jobs per card.

## My own additions this round (listed before launch)
1. The centred weights (w - v) for the middle steps.
2. The uniform share 0.1 in the proposal.
3. REINFORCE's entropy bonus 0.01.
4. The Latin-square tasks (my design for "nothing without the chain"); fixed tables (seed 4242), S = 3 cells.
5. The defaults keep exp 14's behaviour; the new parts are switched on by the queue.

## Hypotheses and criteria (fixed now)
- G1 no collapse: with the fix the share of choices differing from the system's stays > 0.05 to the end; without it
  (em_nofix) it falls to ~0 (small checks).
- G2 the chain is used: for every method that beats 1/7 clearly (> 0.3), answer_depends_on_step > 0.3 for all steps.
- G3 the weighted runs learn: em and dreamer_em on l3 > 0.5 (mean of 3 seeds), above reinforce and root.
- G4 the Dreamer's proposal pays: dreamer_em > em on l5 by >= 0.1.
- G5 against the gradient: dreamer_em within 0.1 of backprop on l3, or above it.
