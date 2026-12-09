"""Experiment 38: the thesis model (Dreamer, the author's world model, experts learning) on arithmetic (up to 20
operations, 50 steps), 3-SAT (3..10 variables, 30 steps) and CIFAR-10 (16 steps); terminal-only vs Shapley credit;
trajectories and credits are printed at every evaluation. The CIFAR folder is passed by the caller."""
import json, sys

data = sys.argv[1] if len(sys.argv) > 1 else ""
jobs = []
tasks = {"arith": ["--task", "arith"],
         "sat": ["--task", "sat", "--ops_min", "3", "--ops_max", "10", "--cur_start", "3", "--test_ops", "3,4,5,6,8,10",
                 "--t_max", "30"],
         "cifar": ["--task", "cifar", "--data", data, "--t_max", "16"]}
for t, targs in tasks.items():
    if t == "cifar" and not data:
        continue
    for cr, extra in (("terminal", []), ("shapley", ["--M", "8", "--seg", "5"])):
        name = f"c38_{t}_{cr}_s0"
        jobs.append({"name": name, "args": targs + ["--arm", "cells", "--credit", cr] + extra +
                     ["--every", "1000", "--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 20, "mem_mb": 12000, "jobs": jobs}, indent=1))
