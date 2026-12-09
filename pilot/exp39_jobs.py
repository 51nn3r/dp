"""Experiment 39 (mod 10) and 40 (exact answers, default) for the GPU gate: a chain of 12 blocks with their own weights,
labels; digit head vs regression head. argv[1] = mod (10 or 0)."""
import json
import sys

mod = int(sys.argv[1]) if len(sys.argv) > 1 else 10
pre = "c39" if mod else "c40"

jobs = []
for check, extra in [("stack_sup", ["--steps", "12"]), ("route_sup", ["--steps", "12", "--n_exp", "12"]),
                     ("head_sup", [])]:
    for reg in (0, 1):
        name = f"{pre}_{check}{'_12' if extra else ''}_{'reg' if reg else 'cls'}_s0"
        jobs.append({"name": name, "args": ["--check", check] + extra + ["--reg", str(reg), "--mod", str(mod),
                                                                        "--seed", "0", "--device", "cuda:0",
                                                                        "--name", name]})
print(json.dumps({"hours": 3, "mem_mb": 4000, "jobs": jobs}, indent=1))
