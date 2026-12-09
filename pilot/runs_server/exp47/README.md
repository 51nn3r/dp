# exp47: re-check of the author's own RSSM settings with many seeds

Settings copied from `dreamer_shapley_results.json` (dp/outer/261205/x): small model (width 48, latent 4x4),
batch 64, imag_batch 32, warmup 50, cv_start 100, openloop 0, balance_reward False.
- `cvstd`: cv_standard (H6, 600 steps, cv_draws 1, eval every 200), 4 cv methods, seeds 0..19 (GPU)
- `pairstd`: pair_standard + pair_changed_uniform (H6, 750 steps, cv_draws 2, pair_perms 4, credit_mix 0.5),
  4 pair methods, seeds 0..19 (GPU)
- `cpu_*`: the same for seeds 0..2 on the server CPU with one thread, as the author ran them
- `prioA_h6`, `prioA_h8`: report section 12 priority A: the same small model, 3000 steps, eval every 250,
  all 8 methods, seeds 0..9 (GPU)
Code `dp/pilot/rssm_shapley.py` (since exp46: `--threads`), jobs `dp/pilot/exp47_jobs.py`, analysis
`python3 dp/pilot/exp47_analyze.py dp/pilot/runs_server/exp47 dp/outer/261205/x/dreamer_shapley_results.json`.
