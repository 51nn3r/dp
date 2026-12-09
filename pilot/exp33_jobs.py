"""Experiment 33: a plain DreamerV3 (dreamerv3.py) on cartpole and on the 6x6 grid with a terminal reward."""
import json

jobs = []
for env, extra in (("cartpole", []), ("grid", ["--n", "6", "--t_max", "20"])):
    for s in (0, 1):
        name = f"c33_dv3_{env}_s{s}"
        jobs.append({"name": name, "args": ["--env", env] + extra + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 6000, "jobs": jobs}, indent=1))
