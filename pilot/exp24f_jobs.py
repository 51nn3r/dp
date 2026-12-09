"""Experiment 24f for the GPU gate: more seeds for the architecture comparison on K&K (labels, gradient descent):
the one-layer loop with 4..8 rewrites (204k) against the transformers d64 x 4 (203k) and d128 x 4 (799k)."""
import json

jobs = []
arms = {"loop_bptt_k4": ["--method", "bptt", "--kmin", "4"],
        "tf_d64_L4": ["--method", "tf", "--d", "64", "--layers", "4"],
        "tf_d128_L4": ["--method", "tf", "--layers", "4"]}
for s in (1, 2):
    for arm, a in arms.items():
        if arm != "loop_bptt_k4" and s == 1:
            continue                                   # exp24 has seed 1 of the transformers
        name = f"c24f_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2000, "jobs": jobs}, indent=1))
