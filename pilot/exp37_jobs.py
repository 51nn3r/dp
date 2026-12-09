"""Experiment 37: the thesis model with Dreamer on arithmetic, the author's world model (4/4/6 blocks), experts learning
(rule 1.2), up to 50 steps, expressions up to 20 operations with a curriculum (from 2)."""
import json

jobs = []
for cr, extra in (("terminal", []), ("shapley", ["--M", "8", "--seg", "5"])):
    name = f"c37_cells_{cr}_s0"
    jobs.append({"name": name, "args": ["--arm", "cells", "--credit", cr] + extra +
                 ["--every", "1000", "--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 20, "mem_mb": 12000, "jobs": jobs}, indent=1))
