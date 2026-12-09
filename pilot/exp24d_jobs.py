"""Experiment 24d for the GPU gate: K&K with labels (cells_kk.py): the Dreamer's wanted change sized by the batch's
mean (a puzzle that still needs more gets a larger step, as with the loss itself) instead of the same step for all."""
import json

jobs = []
L4 = ["--d", "64", "--per", "4", "--kmin", "1", "--kmax", "4"]
L2 = ["--d", "96", "--per", "2", "--kmin", "1", "--kmax", "8"]
arms = {"loop64x4_dr0.3_bn": ["--method", "dreamer", "--beta", "0.3", "--norm", "batch"] + L4,
        "loop64x4_dr1_bn": ["--method", "dreamer", "--beta", "1.0", "--norm", "batch"] + L4,
        "loop64x4_dr0.1_bn": ["--method", "dreamer", "--beta", "0.1", "--norm", "batch"] + L4,
        "loop96x2_dr0.3_bn": ["--method", "dreamer", "--beta", "0.3", "--norm", "batch"] + L2,
        "loop128_dr0.3_bn": ["--method", "dreamer", "--beta", "0.3", "--norm", "batch"]}
for s in (0,):
    for arm, a in arms.items():
        name = f"c24d_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2500, "jobs": jobs}, indent=1))
