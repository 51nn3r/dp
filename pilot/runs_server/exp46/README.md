# exp46: modsum H 12/16, 20000 steps, 5 seeds

Follow-up of exp44, where the long horizons separated the methods (pair-shapley solved H12 on 3/3 seeds,
pair-order 2/3, every other method 1/3; H16: pair-order 1/3 with two more seeds rising at 8000, pair-shapley 1/3,
all others 0/3). Pair family (uniform, changed_uniform, order, shapley) + cv terminal, seeds 0..4, 20000 steps,
eval every 500; exp44 settings otherwise (README of exp44). Code `dp/pilot/rssm_shapley.py`, jobs
`dp/pilot/exp46_jobs.py`, summary `python3 dp/pilot/exp44_summary.py dp/pilot/runs_server/exp46`.
