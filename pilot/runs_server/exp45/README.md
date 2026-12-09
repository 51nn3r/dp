# exp45: exp44 settings, 24000 steps

Where exp44 seed 0 was still learning at step 8000/15000: kk with 4 and 5 inhabitants, cifar with 2 images;
all 8 methods, seeds 0 and 1. Plus cifar with 1 image (cv terminal only, frozen gradient diagnostic off: it
needs at least 2 actions) as the learnability reference of the image encoder under terminal reward.
Code `dp/pilot/rssm_shapley.py` (since exp44: credit diagnostics skipped for one-action tasks), jobs
`dp/pilot/exp45_jobs.py`, summary `python3 dp/pilot/exp44_summary.py dp/pilot/runs_server/exp45`.
Everything else as in exp44 (see exp44/README.md).
