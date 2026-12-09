"""Experiment 31: (a) the Dreamer part alone on a grid world (dreamer_check.py); (b) the thesis model again with the
output head fixed (4 answers at the submit state, entropy 0.1)."""
import json, sys

if sys.argv[1] == "grid":
    jobs = []
    for n, T in ((6, 20), (8, 30)):
        for s in (0, 1):
            name = f"c31_grid{n}_s{s}"
            jobs.append({"name": name, "args": ["--n", str(n), "--t_max", str(T), "--seed", str(s), "--device", "cuda:0",
                                                "--name", name]})
    print(json.dumps({"hours": 4, "mem_mb": 9000, "jobs": jobs}, indent=1))
else:
    jobs = []
    for cr in ("terminal", "shapley"):
        name = f"c31_cells_{cr}_s0"
        jobs.append({"name": name, "args": ["--arm", "cells", "--credit", cr, "--seed", "0", "--device", "cuda:0",
                                            "--name", name]})
    print(json.dumps({"hours": 10, "mem_mb": 8000, "jobs": jobs}, indent=1))
