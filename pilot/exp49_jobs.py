"""Experiment 49: Shapley vs the fixed-order coalition credit, with power. exp47 priority A (the author's small
model, H8, 3000 steps) gave pair shapley 9/10 and pair order 9/10 solved, AUC 0.498 vs 0.415 (paired p 0.12).
Here 30 new seeds (10..39) for pair shapley (4 random orders, as the author), pair order, and pair shapley with
16 random orders. Entry rssm_shapley.py."""
import json

SMALL = ["batch=64", "imag_batch=32", "width=48", "groups=4", "classes=4", "replay_batches=128", "warmup=50",
         "cv_start=100", "test=768", "holdout=2048", "openloop_weight=0", "balance_reward=false",
         "diagnostic_batches=64", "diagnostic_batch=32", "steps=3000", "cv_draws=2", "eval_every=250",
         "credit_mix=0.5"]
jobs = []
for seed in range(10, 40):
    for name, m, perms in (("shapley", "shapley", 4), ("order", "order", 4), ("shapley_p16", "shapley", 16)):
        jobs.append({"name": f"c49_h8_pair_{name}_s{seed}", "mem_mb": 1500, "hours": 4,
                     "args": ["--family", "pair", "--method", m, "--task", "modsum", "--H", "8", "--seed", str(seed),
                              "--set"] + SMALL + [f"pair_perms={perms}"]})
print(json.dumps({"hours": 4, "mem_mb": 1500, "jobs": jobs}, indent=1))
