"""Experiment 30 for the GPU gate: checks of the parts of the thesis model, one at a time (cell_checks.py)."""
import json

jobs = []
for check, extra in [("head_sup", []), ("head_sup", ["--noise", "1"]), ("head_rl", []), ("head_rl", ["--noise", "1"]),
                     ("route_sup", []), ("route_sup", ["--steps", "4"]), ("route_rl", [])]:
    tag = check + ("_noise" if "--noise" in extra else "") + ("_steps4" if "--steps" in extra else "")
    name = f"c30_{tag}_s0"
    jobs.append({"name": name, "args": ["--check", check] + extra + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 3, "mem_mb": 3000, "jobs": jobs}, indent=1))
