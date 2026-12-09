"""Experiment 24 for the GPU gate: Knights and Knaves from scratch (cells_kk.py): the looped cell system (one
transformer block rewriting the cells) trained by the Dreamer or by gradient descent, against standard transformers
(untied layers) trained by gradient descent. Train on 2..5 people, test on 2..8."""
import json

jobs = []
arms = {"loop_dr0.1": ["--method", "dreamer", "--beta", "0.1"],
        "loop_dr0.3": ["--method", "dreamer", "--beta", "0.3"],
        "loop_bptt": ["--method", "bptt"],
        "tf_d64_L4": ["--method", "tf", "--d", "64", "--layers", "4"],
        "tf_d128_L4": ["--method", "tf", "--layers", "4"],
        "tf_d128_L8": ["--method", "tf", "--layers", "8"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c24_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2000, "jobs": jobs}, indent=1))
