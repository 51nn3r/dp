# Knights and knaves with ModernBERT, step = block (2026-11-29)

Code: kkroute.py (own ModernBERT in mbert.py, puzzles in kk.py). Weights: weights.sh. Queue: kk.sh.
Model: dllm-hub/ModernBERT-large-chat-v0.1 (0.45B, 28 blocks, Apache-2.0), revision pinned.
Window: the puzzle text, then "Alice is a[MASK]. Bob is a[MASK]. ..."; readout = knight vs knave at the masks.
Step = one block applied to the hidden state of the whole window; the gate picks a move (2026-11-30: next / repeat /
skip / back / STOP relative to the last block, past block 27 = STOP; before: any of 28 blocks, see gate_v2), at most
100 steps; reward = 1[all right] - 0.003 * blocks. The gate gets a fixed bonus for "the next block of the plain
order", so it starts near the plain model (28 blocks then STOP).

Hypotheses (fixed before the run):
- K0 zero-shot the model is near chance (0.5^n) on 2-5 inhabitants (probe).
- K1 fine-tuning learns the puzzles: plain route accuracy well above chance for every size (sft TEST lines).
- K2 the blocks work as experts after fine-tuning on random routes: skipping a quarter of the blocks or repeating a
  stretch costs little; extra blocks (full+...) help the larger puzzles.
- K3 the learned gate beats every fixed route in reward (acc - lam * blocks) and uses more blocks on larger puzzles.
- K4 credit: phi (mix or lag) >= terminal; noop below; phi self fades (phi_abs -> 0) as in the toy.

Commands (server): ./weights.sh ; mkdir -p runs/kk && nohup ./kk.sh --gpu 0,1 > runs/kk/all.out 2>&1 &
Progress: runs/kk/queue.txt, runs/kk/NAME.log. Here: ./pull.sh (pulls runs/, including runs/kk).

## Part 2 (2026-11-30 night, kk2.sh, results in runs/kk2)
Why: in part 1 every arm learned "always next" (the plain route was near-optimal: 0.97 accuracy, extra blocks did
not pay), so the arms could not differ. Changes: puzzles 2..8 inhabitants, sizes growing 5 -> 8 during fine-tuning
(up by one when the plain route solves 85 % of the largest); the answer is trained at every pass end (after block 27)
and read only there; random routes include loops after the last block (rewind 6 back = the last 7 blocks again);
gate moves next / repeat / skip / back / rewind / STOP; credit scaled by the spread of R and clipped at +-5.
- K5 fine-tuning reaches the larger sizes, and one or two extra loops (full+loop7, full+loop7x2) raise accuracy on
  7-8 inhabitants more than their cost (0.021 per loop); small puzzles do not need them.
- K6 the gate beats the plain route (reward +0.01 on both seeds) by looping on hard puzzles only:
  steps_by_n grows with the size.
- K7 credit: phi (mix) >= terminal; noop below; progress helps the arms it is added to.
