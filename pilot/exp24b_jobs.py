"""Experiment 24b for the GPU gate: K&K with labels (cells_kk.py): why the looped system stalls. Fixed 8 rewrites,
4..8 rewrites (never asked for an answer after 0..3), and the answer read from all cells of a person's statement."""
import json

jobs = []
arms = {"loop_bptt_fixed": ["--method", "bptt", "--mix", "0"],
        "loop_bptt_k4": ["--method", "bptt", "--kmin", "4"],
        "loop_bptt_k4_stmt": ["--method", "bptt", "--kmin", "4", "--read", "statement"],
        "loop_dr0.3_k4": ["--method", "dreamer", "--beta", "0.3", "--kmin", "4"],
        "loop_dr0.3_stmt": ["--method", "dreamer", "--beta", "0.3", "--read", "statement"],
        "loop_dr0.3_k4_stmt": ["--method", "dreamer", "--beta", "0.3", "--kmin", "4", "--read", "statement"],
        "loop_dr1_k4_stmt": ["--method", "dreamer", "--beta", "1.0", "--kmin", "4", "--read", "statement"],
        "tf_d64_L4_stmt": ["--method", "tf", "--d", "64", "--layers", "4", "--read", "statement"]}
for s in (0,):
    for arm, a in arms.items():
        name = f"c24b_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2000, "jobs": jobs}, indent=1))
