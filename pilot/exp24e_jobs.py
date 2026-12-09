"""Experiment 24e for the GPU gate: K&K with labels (cells_kk.py): the author's model with disputes (wanted states
carried back through the Dreamer's learned inverse of a rewrite) where only-the-last-rewrite learning fails (4..8
rewrites: the embedding and the first rewrites are never the last) and the gradient reaches 1.00/1.00/0.96."""
import json

jobs = []
T = ["--method", "dreamer", "--prop", "tp", "--norm", "batch"]
arms = {"loop_tp0.3_k4": T + ["--beta", "0.3", "--kmin", "4"],
        "loop_tp0.1_k4": T + ["--beta", "0.1", "--kmin", "4"],
        "loop_tp0.3_k4_dec0.5": T + ["--beta", "0.3", "--kmin", "4", "--decay", "0.5"],
        "loop_tp0.3_k4_sn": ["--method", "dreamer", "--prop", "tp", "--norm", "sample", "--beta", "0.3", "--kmin", "4"],
        "loop_tp0.3": T + ["--beta", "0.3"],
        "loop64x4_tp0.3": T + ["--beta", "0.3", "--d", "64", "--per", "4", "--kmin", "1", "--kmax", "4"]}
for s in (0,):
    for arm, a in arms.items():
        name = f"c24e_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
