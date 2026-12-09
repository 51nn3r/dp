# exp44: the author's RSSM Shapley experiments, larger, on harder tasks

Source: the author's `dreamer_shapley_cv.py` and `dreamer_shapley_pair.py` (dp/outer/261205, archive
`all_shapley_experiments.zip`, report section 9). Ported to `dp/pilot/rssm_shapley.py` (one run per call),
jobs from `dp/pilot/exp44_jobs.py`. Logs: `c44_<task><H>_<family>_<method>_s<seed>.log`, final json in the
`@@RESULT` line (`.json` next to it when the gate extracts it).

## Grid (264 jobs, seed-major order)
- tasks: modsum H 6/8/12/16 (A=3, cap 4, the author's default); kk (knights and knaves) with 3/4/5/6/8
  inhabitants; cifar with 2 and 4 images per episode
- families: cv terminal/q/banzhaf/shapley; pair uniform/changed_uniform/order/shapley
- seeds 0, 1, 2
- size: width 256, latent 16x16 (author's CPU pilots: 48, 4x4; author's GPU default: 96, 8x8), batch 256,
  imag_batch 128; steps 8000 (cifar 15000, eval every 500, replay 64 batches)
- everything else: the author's Config defaults, with openloop_weight 0 and balance_reward False (the standard
  pilot, as section 12 of the report recommends starting with)

## What differs from the author's files (my changes)
1. No file writes (the gate forbids them): stdout log + `@@RESULT` json instead of csv/results.json/.pt.
2. argv (`--family --method --task --H --seed --set key=value`) instead of editing CONFIG.
3. Replay stores (goal, actions, reward) on the GPU and rebuilds the same observations (`Task.obs_seq`)
   instead of storing the observations on the CPU. Same data.
4. RSSM takes the observation size and outcome count from the task (`T.O`, `T.space`) instead of K+H and A^K
   (same values for modsum).
5. New tasks (own code):
   - `kk`: H inhabitants, action t = role of inhabitant t, R=1 only if every role is right; puzzles from
     `kk.py` (unique solution), 20000 training puzzles per seed, 2048 fixed test puzzles; observation = up to
     2H statements encoded as one-hot slots (speaker, kind, arguments) + the action prefix.
   - `cifar`: H CIFAR-10 images, action t = class of image t, R=1 only if all H are right; training images
     for episodes, test images for evaluation. The observation holds the raw images, so the RSSM encoder gets
     a small CNN in front of the author's Linear+LayerNorm+SiLU (`ImageEncoder`); the decoder still
     reconstructs the whole observation (as in the author's code).
6. Evaluation (accuracy, holdout) uses held-out puzzles / test images (`T.goals(..., test=True)`); for
   modsum nothing changes.
7. Extra logs at every evaluation (evaluation only; the true rewards of hybrids never reach training):
   WM open-loop errors (author's `wm_diagnostic`), the author's credit diagnostic `diag` (sign accuracy of
   order/Shapley credits against MC-oracle and, for H<=10, exact Shapley; also uniform/changed_uniform),
   and sample trajectories: greedy answer, one sampled pair with learned Shapley credits and true credits.

## Changes during the run
- 2026-12-06 ~09:15: stop requested for seeds 1 and 2 of kk8 and cifar4 (32 jobs: on seed 0 all 8 methods
  stayed at chance, kk8 0.010, cifar4 0.000) to give the GPU time to exp45 (longer training). Only 10 of them
  were cancelled (list in `_status.json`); the other 22 ran.
