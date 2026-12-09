"""Experiment 44: the author's last RSSM experiments (dreamer_shapley_cv.py, dreamer_shapley_pair.py from
dp/outer/261205) on the GPU, larger (width 256, 16x16 latent, batch 256) and on harder tasks: modsum H 6/8/12/16
(cap 4, the author's default), knights and knaves with 3..8 inhabitants, CIFAR-10 with 2 and 4 images per episode;
CV family terminal/q/banzhaf/shapley and pair family uniform/changed_uniform/order/shapley; seeds 0..2, seed-major
order so that every task gets seed 0 first. Entry rssm_shapley.py. argv[1] = the CIFAR folder (optional)."""
import json
import sys

data = sys.argv[1] if len(sys.argv) > 1 else ""
BIG = ["width=256", "groups=16", "classes=16", "batch=256", "imag_batch=128"]
families = {"cv": ["terminal", "q", "banzhaf", "shapley"], "pair": ["uniform", "changed_uniform", "order", "shapley"]}
tasks = [("modsum", H, ["steps=8000"], 2500) for H in (6, 8, 12, 16)]
tasks += [("kk", H, ["steps=8000"], 2500) for H in (3, 4, 5, 6, 8)]
if data:
    tasks += [("cifar", H, ["steps=15000", "eval_every=500", "replay_batches=64"], 6000) for H in (2, 4)]
jobs = []
for seed in range(3):
    for task, H, extra, mem in tasks:
        for fam, methods in families.items():
            for m in methods:
                name = f"c44_{task}{H}_{fam}_{m}_s{seed}"
                args = ["--family", fam, "--method", m, "--task", task, "--H", str(H), "--seed", str(seed)]
                if task == "cifar":
                    args += ["--data", data]
                jobs.append({"name": name, "args": args + ["--set"] + BIG + extra, "mem_mb": mem, "hours": 8})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
