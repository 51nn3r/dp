"""Experiment 34 (step 1 to the thesis model): plain DreamerV3 on the cells task with frozen pretrained experts."""
import json

jobs = []
for s in (0, 1):
    name = f"c34_dv3_cells_s{s}"
    jobs.append({"name": name, "args": ["--env", "cells", "--t_max", "8", "--steps", "20000", "--buffer", "2000", "--seed", str(s),
                                        "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 9000, "jobs": jobs}, indent=1))
