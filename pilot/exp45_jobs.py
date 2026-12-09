"""Experiment 45: exp44 settings, longer training (24000 steps) where exp44 seed 0 was still learning at the end:
knights and knaves with 4 and 5 inhabitants, CIFAR-10 with 2 images; all 8 methods, seeds 0 and 1. Plus CIFAR with
1 image (cv terminal only) as the learnability reference of the image encoder under terminal reward.
Entry rssm_shapley.py. argv[1] = the CIFAR folder."""
import json
import sys

data = sys.argv[1]
BIG = ["width=256", "groups=16", "classes=16", "batch=256", "imag_batch=128", "steps=24000"]
families = {"cv": ["terminal", "q", "banzhaf", "shapley"], "pair": ["uniform", "changed_uniform", "order", "shapley"]}
tasks = [("kk", 4, ["eval_every=500"], 2500), ("kk", 5, ["eval_every=500"], 2500),
         ("cifar", 2, ["eval_every=1000", "replay_batches=64"], 6000)]
jobs = []
for seed in range(2):
    for task, H, extra, mem in tasks:
        for fam, methods in families.items():
            for m in methods:
                args = ["--family", fam, "--method", m, "--task", task, "--H", str(H), "--seed", str(seed)]
                if task == "cifar":
                    args += ["--data", data]
                jobs.append({"name": f"c45_{task}{H}_{fam}_{m}_s{seed}", "args": args + ["--set"] + BIG + extra,
                             "mem_mb": mem, "hours": 8})
    jobs.append({"name": f"c45_cifar1_cv_terminal_s{seed}", "mem_mb": 6000, "hours": 8,
                 "args": ["--family", "cv", "--method", "terminal", "--task", "cifar", "--H", "1", "--seed", str(seed),
                          "--data", data, "--set"] + BIG + ["eval_every=1000", "replay_batches=64", "diagnostic_batches=0"]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
