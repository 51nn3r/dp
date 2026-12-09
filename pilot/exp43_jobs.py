"""Experiment 43: the thesis model as in exp42 (exp41 training settings) on arithmetic WITHOUT modulo: the answer is
the exact integer as sign + magnitude bits, soft reward exp(-BCE of the bits); terminal-only vs Shapley; 2 seeds."""
import json

jobs = []
for seed in range(2):
    for cr, extra in (("terminal", []), ("shapley", ["--M", "8", "--seg", "5"])):
        name = f"c43_arith_bits_{cr}_s{seed}"
        jobs.append({"name": name, "args": ["--task", "arith", "--answer", "bits", "--arm", "cells", "--credit", cr]
                     + extra + ["--every", "1000", "--seed", str(seed), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 24, "mem_mb": 14000, "jobs": jobs}, indent=1))
