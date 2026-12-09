"""Experiment 24k for the GPU gate: K&K (cells_kk.py, one-layer loop d128, 4..8 rewrites): the author's disputes
with the Dreamer's LOCAL inverse of a rewrite (input x and wanted output change dy -> input change; learned from
forward runs with small random input changes only), with and without keeping the later change's size."""
import json

jobs = []
B = ["--method", "dreamer", "--prop", "ltp", "--norm", "batch", "--kmin", "4", "--size", "abs"]
arms = {"loop_ltp0.3_k4": B + ["--beta", "0.3", "--resize", "none", "--inv_steps", "2"],
        "loop_ltp0.3_k4_keep": B + ["--beta", "0.3", "--resize", "keep", "--inv_steps", "2"],
        "loop_ltp1_k4": B + ["--beta", "1.0", "--resize", "none", "--inv_steps", "2"],
        "loop_ltp0.3_k4_inv4": B + ["--beta", "0.3", "--resize", "none", "--inv_steps", "4"]}
for arm, a in arms.items():
    name = f"c24k_kk_{arm}_s0"
    jobs.append({"name": name, "args": a + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
