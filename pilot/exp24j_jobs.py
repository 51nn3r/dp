"""Experiment 24j for the GPU gate: K&K (cells_kk.py, one-layer loop d128, 4..8 rewrites), the disputes without my
size-keeping: the change going back takes its own size. jac (diagnostic, derivative through one rewrite) without
resizing is the gradient itself in target form; tp is the Dreamer's learned inverse without resizing."""
import json

jobs = []
B = ["--method", "dreamer", "--resize", "none", "--norm", "batch", "--kmin", "4"]
arms = {"loop_jacraw0.3abs_k4": B + ["--prop", "jac", "--size", "abs", "--beta", "0.3"],
        "loop_tpraw0.3abs_k4": B + ["--prop", "tp", "--size", "abs", "--beta", "0.3"],
        "loop_tpraw1abs_k4": B + ["--prop", "tp", "--size", "abs", "--beta", "1.0"],
        "loop_tpraw0.3rel_k4": B + ["--prop", "tp", "--size", "rel", "--beta", "0.3"]}
for arm, a in arms.items():
    name = f"c24j_kk_{arm}_s0"
    jobs.append({"name": name, "args": a + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
