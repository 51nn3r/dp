"""Experiment 42: the thesis model (Dreamer, the author's world model, experts) with the training settings of exp41
(Post-LN, GELU, d 128, dropout 0.1 in experts / output head, AdamW wd 0.01, warmup 500, the author's curriculum rule)
and balanced 3-SAT; arithmetic, 3-SAT, CIFAR-10; terminal-only vs Shapley; 2 seeds. argv[1] = the CIFAR folder."""
import json
import sys

data = sys.argv[1] if len(sys.argv) > 1 else ""
tasks = {"arith": ["--task", "arith"],
         "sat": ["--task", "sat", "--ops_min", "3", "--ops_max", "10", "--cur_start", "3", "--test_ops", "3,4,5,6,8,10",
                 "--t_max", "30"],
         "cifar": ["--task", "cifar", "--data", data, "--t_max", "16"]}
jobs = []
for seed in range(2):
    for t, targs in tasks.items():
        if t == "cifar" and not data:
            continue
        for cr, extra in (("terminal", []), ("shapley", ["--M", "8", "--seg", "5"])):
            name = f"c42_{t}_{cr}_s{seed}"
            jobs.append({"name": name, "args": targs + ["--arm", "cells", "--credit", cr] + extra +
                         ["--every", "1000", "--seed", str(seed), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 24, "mem_mb": 14000, "jobs": jobs}, indent=1))
