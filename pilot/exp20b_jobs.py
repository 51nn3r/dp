"""Experiment 20b for the GPU gate: random training lengths 1..L, test at L, 2L, 4L (cells_tp.py --mix 1)."""
import json

jobs = []
for g in ("S3", "S5"):
    for L in (8, 16):
        for s in (0, 1):
            base = ["--group", g, "--L", str(L), "--seed", str(s), "--updates", "10000", "--mix", "1", "--device", "cuda:0"]
            arms = {"bptt": ["--method", "bptt"], "dreamer_b0.3": ["--method", "dreamer", "--beta", "0.3"],
                    "dreamer_b3": ["--method", "dreamer", "--beta", "3"],
                    "tf_2x64": ["--method", "transformer", "--t_layers", "2", "--t_d", "64"],
                    "tf_4x128": ["--method", "transformer", "--t_layers", "4", "--t_d", "128"]}
            for arm, a in arms.items():
                name = f"c20b_{g}_L{L}_{arm}_s{s}"
                jobs.append({"name": name, "args": base + a + ["--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2000, "jobs": jobs}, indent=1))
