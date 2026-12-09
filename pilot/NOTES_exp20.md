# Experiments 20-21: the author's recursive Dreamer on continuous cells (2026-12-03). Code: cells_tp.py; jobs:
# exp20*_jobs.py, exp21_jobs.py -> GPU gate; results: runs_server/exp20*/, exp21/. Russian copy: NOTES_exp20_ru.md.

Goal (the user): beat other architectures (a transformer trained by gradient descent) on the same task with the same
or fewer resources; every expert may be non-differentiable and that must not hurt; nothing that will not work for an
NLP agent (cells are [batch, time_steps, depth] tensors; no enumeration of options).
System: cells h (S slots x d), one expert applied once per input (h_t = norm(h_t-1 + f(h_t-1, x_t))), a readout.
Task: word problem over S3 / S5 (the product g_1 ... g_L); terminal label only.
Credit (--method dreamer): the readout (one expert, its own gradient) gives the wanted final cells; the Dreamer's
inverse of the step (learned from forward runs of the expert only) carries wanted states back; every step learns
towards its wanted output (accept) while the wanted state goes on back (dispute), both at once.
## Findings so far
- Fixed length 8 (exp20): nothing learns from the final label alone: gradient through all steps 0.17 (chance 1/6),
  transformer 0.15-0.18, Dreamer 0.17. Same lesson as the mod-7 chains: no partial signal.
- Random length 1..L per batch (exp20b, 10000 updates, 2 seeds): the system by gradient (42k parameters): 1.00 at L,
  2L, 4L for L 8 and 16; transformer 2x64 (117k): 0.18-0.32 at L, chance beyond; transformer 4x128 (828k, 20x
  larger): 0.17-0.45 at L, chance beyond. S5 (120 elements): everything at chance in this budget.
- The Dreamer at first learned nothing: the wanted final step was tiny (the readout's derivative is small at the
  start) and the untrained inverse shrinks a change about 20x per step back (input change 3.8 -> output 0.17), so
  wanted states vanish going back (target propagation's own vanishing).
- With a wanted final step of fixed size and the last step only learning (exp20c root_norm): 1.00 at 8, 16, 32 by
  ~2000 updates, gradient descent's level, no derivative through the experts. With random lengths every step is the
  last step of some tasks, so the backward part is not needed there.
## My own additions (listed late: exp21 was launched with them)
1. Random length 1..L per batch (a curriculum by mixture); tests at L, 2L, 4L.
2. The wanted final cells = h_L - beta * sqrt(S d) * g / |g| (g the readout's derivative): a step of fixed size.
3. --prop tpnorm: going back, the inverse gives the direction, the size of the later step's change is kept.
4. The inverse learns by reconstruction with noise 0.1, one step per update, on a random step of the run.
5. --quant sign: the cells keep only the signs of what the expert computes (a write with no derivative); st: the same
   with a straight-through derivative (gradient descent through a relaxation, the soft-writer analogue).
## exp21 (running): S3 L 8 and 16, 3 seeds: bptt, dreamer (root 0.1 / 0.5, tpnorm 0.5), transformers 2x64 / 4x128,
and with the sign write: bptt (no derivative), bptt_st (relaxed), dreamer root / tpnorm; S5 with a wider system
(d 128, width 256, 30000 updates): bptt, dreamer root, transformer 4x128.
