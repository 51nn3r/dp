Research experiments: crossover and sequential control variates

All scripts are CPU/CUDA PyTorch + NumPy. No full Dreamer implementation yet.
Crossover default: 5 and 7 operations, 6 actors, 4 permutations, 10000 updates,
5 seeds, 4 modes. Heavy run; start smaller for a 4GB GPU if necessary.
python shapley_recombine.py --device cuda --ops 5 7 --steps 10000 --seeds 0 1 2 3 4 --save
Oracle diagnostic (not a training method):
python shapley_recombine.py --device cuda --ops 3 5 7 10 --diagnostic-only --perms 8 --diagnostic-batches 60 --diagnostic-batch 128
CPU training pilot (completed, 1 seed):
python shapley_recombine.py --ops 5 --steps 350 --seeds 0 --actors 4 --batch 48 --width 64 --perms 2 --test 1000 --holdout 3000 --every 100 --threads 1
Sequential CV diagnostic:
python shapley_sequential_cv.py --checkpoint n3_independent_s0.pt --tasks 256 --baseline model --out sequential_cv.json
Checkpoint training recipe:
python shapley_recombine.py --ops 3 --steps 400 --seeds 0 --actors 4 --batch 64 --width 64 --perms 2 --test 1000 --holdout 3000 --every 200 --threads 1 --modes independent --save

The sequential diagnostic uses exact enumeration of a 3-action tabular autoregressive
policy's logits, not end-to-end training of a neural recurrent policy. The WM is learned
from real programs. 'oracle_plus_future_noise' is artificial model error, not a trained WM.
Calibration weights are estimated using 16 real trajectory draws per calibration task;
exact enumeration on different tasks measures gradient MSE. All methods use the same
model/critic and policy. Model credit functions use complete conditional expectations,
so the result does not establish matched-compute practical performance. All three
control variates are detached action-dependent functions plus the exact correction.
Crossover methods share the same auxiliary imitation and query budget; the extra
trial is used for teacher/WM training, not for policy-gradient loss even in independent.
Oracle-best-of-sampled-coalitions is the 'wm_best' column in oracle JSON.
Population oracle accuracy is an upper bound requiring the correct answer for selection.
CPU pilots only; CUDA and full default run not validated. No unique Shapley advantage
established. The full-cube sign property holds for exactly one successful distinct
hybrid of two failed endpoint programs; full-cube argmax can also find it.
