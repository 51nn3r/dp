"""Experiment 32: where the Dreamer part breaks on the 6x6 grid: imagination with the real grid (true_sim) and
actor-critic on real episodes (model_free), next to the full dreamer (exp31g2)."""
import json

jobs = []
for mode in ("true_sim", "model_free"):
    for s in (0, 1):
        name = f"c32_grid6_{mode}_s{s}"
        jobs.append({"name": name, "args": ["--mode", mode, "--n", "6", "--t_max", "20", "--seed", str(s),
                                            "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 4, "mem_mb": 9000, "jobs": jobs}, indent=1))
