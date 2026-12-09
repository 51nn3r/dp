# exp49: Shapley vs the fixed-order coalition credit, with power

The author's small model (width 48, latent 4x4, batch 64), modsum H8, 3000 steps, pair family: shapley (4 random
permutations, as the author), order (2 fixed antithetic orders), shapley with 16 random permutations; seeds
10..39 (exp47 priority A had seeds 0..9 for shapley and order). Jobs `dp/pilot/exp49_jobs.py`, analysis
`python3 dp/pilot/exp49_analyze.py dp/pilot/runs_server` (output in SUMMARY.txt).
