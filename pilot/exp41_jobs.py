"""Experiment 41 for the GPU gate (arith_cells.py): plain Transformer vs one recurrent expert vs several experts with a
fixed routing; five output types; 3 seeds; d 128, batch 128, 25000 steps, curriculum."""
import json

jobs = []
for seed in range(3):
    for arm in ("tf", "rec", "multi"):
        for out in ("mod10_ce", "scalar_mse", "bin_bce", "bin_mse", "bin_hybrid"):
            name = f"c41_{arm}_{out}_s{seed}"
            jobs.append({"name": name, "args": ["--arm", arm, "--out", out, "--seed", str(seed), "--device", "cuda:0",
                                                "--name", name]})
print(json.dumps({"hours": 12, "mem_mb": 3000, "jobs": jobs}, indent=1))
