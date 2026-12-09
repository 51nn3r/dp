"""Experiment 48: exp46 (modsum H12/16, 20000 steps, seeds 0..4, big model) for pair shapley with 16 random
permutations instead of 4 (pair_perms). In exp46 Shapley (4 random orders) = order (2 fixed antithetic orders);
with 12-16 players 4 random orders is a noisy Shapley estimate. Entry rssm_shapley.py."""
import json

BIG = ["width=256", "groups=16", "classes=16", "batch=256", "imag_batch=128", "steps=20000", "eval_every=500"]
jobs = []
for seed in range(5):
    for H in (12, 16):
        jobs.append({"name": f"c48_modsum{H}_pair_shapley_p16_s{seed}", "mem_mb": 3000, "hours": 8,
                     "args": ["--family", "pair", "--method", "shapley", "--task", "modsum", "--H", str(H),
                              "--seed", str(seed), "--set"] + BIG + ["pair_perms=16"]})
print(json.dumps({"hours": 8, "mem_mb": 3000, "jobs": jobs}, indent=1))
