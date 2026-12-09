"""Experiment 24h for the GPU gate: K&K (cells_kk.py, one-layer loop d128, 4..8 rewrites): a diagnostic of the
disputes: the direction back from the derivative through one rewrite (what a perfect inverse would give) instead of
the Dreamer's learned inverse; absolute and relative step sizes. If this escapes the plateau, the inverse is the
weak part; if not, the wanted-state scheme itself."""
import json

jobs = []
J = ["--method", "dreamer", "--prop", "jac", "--norm", "batch", "--kmin", "4"]
arms = {"loop_jac0.3abs_k4": J + ["--size", "abs", "--beta", "0.3"],
        "loop_jac1abs_k4": J + ["--size", "abs", "--beta", "1.0"],
        "loop_jac0.3rel_k4": J + ["--size", "rel", "--beta", "0.3"]}
for arm, a in arms.items():
    name = f"c24h_kk_{arm}_s0"
    jobs.append({"name": name, "args": a + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
