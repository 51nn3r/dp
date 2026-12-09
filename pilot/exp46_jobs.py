"""Experiment 46: modsum H 12 and 16 (cap 4), where exp44 (8000 steps, 3 seeds) separated the methods: pair-shapley
solved H12 on 3/3 seeds, pair-order 2/3, every other method 1/3; at H16 only pair-order (1/3, two more seeds rising
at the end) and pair-shapley (1/3). Here 20000 steps, seeds 0..4, the pair family and cv terminal (the plain
baseline; the other cv methods cost 3-4x more at H16 and were not better in exp44). exp44 settings otherwise.
Entry rssm_shapley.py."""
import json

BIG = ["width=256", "groups=16", "classes=16", "batch=256", "imag_batch=128", "steps=20000", "eval_every=500"]
methods = [("pair", m) for m in ("uniform", "changed_uniform", "order", "shapley")] + [("cv", "terminal")]
jobs = []
for seed in range(5):
    for H in (12, 16):
        for fam, m in methods:
            args = ["--family", fam, "--method", m, "--task", "modsum", "--H", str(H), "--seed", str(seed)]
            jobs.append({"name": f"c46_modsum{H}_{fam}_{m}_s{seed}", "args": args + ["--set"] + BIG,
                         "mem_mb": 2500, "hours": 8})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
