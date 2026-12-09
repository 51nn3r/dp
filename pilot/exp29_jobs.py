"""Experiment 29 for the GPU gate: the thesis model (cell_dreamer.py: cells + expert pool + latent world model, the
author's architecture) on arithmetic trees, terminal-only vs Shapley credit, and the plain-transformer comparison."""
import json

jobs = []
arms = {"cells_terminal": ["--arm", "cells", "--credit", "terminal"],
        "cells_shapley_M8": ["--arm", "cells", "--credit", "shapley", "--M", "8"],
        "tf_rl": ["--arm", "tf_rl"],
        "tf_sup": ["--arm", "tf_sup"]}
for arm, a in arms.items():
    for s in ((0,) if arm == "tf_sup" else (0, 1)):
        name = f"c29_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name],
                     "mem_mb": 8000 if arm.startswith("cells") else 2000})
print(json.dumps({"hours": 8, "mem_mb": 8000, "jobs": jobs}, indent=1))
