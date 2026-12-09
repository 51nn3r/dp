"""Experiment 20, first wave, for the GPU gate (python3 exp20_jobs.py > runs/exp20_jobs.json; cells_tp.py)."""
import json

jobs = []
for g in ("S3", "S5"):
    for L in (8, 16):
        for s in (0, 1):
            base = ["--group", g, "--L", str(L), "--seed", str(s), "--updates", "5000", "--device", "cuda:0"]
            arms = {"bptt": ["--method", "bptt"], "dreamer_b0.3": ["--method", "dreamer", "--beta", "0.3"],
                    "dreamer_b3": ["--method", "dreamer", "--beta", "3"], "transformer": ["--method", "transformer"]}
            for arm, a in arms.items():
                name = f"c20_{g}_L{L}_{arm}_s{s}"
                jobs.append({"name": name, "args": base + a + ["--name", name]})
print(json.dumps({"hours": 4, "mem_mb": 1500, "jobs": jobs}, indent=1))
