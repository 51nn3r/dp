"""Experiment 25f for the GPU gate: the segmentation ablation of the Shapley credit on K&K with a terminal reward
(cells_kk_rl.py, transformer actor d64 x 4): players = groups of 2, 3 or all persons, for the policy-gradient update
(25c has groups of 1 and 2) and for the accepted-edit update (25e has groups of 1)."""
import json

jobs = []
A = ["--actor", "tf", "--d", "64", "--layers", "4", "--credit", "wmshap"]
arms = {"pg_seg3": ["--update", "pg", "--seg", "3"], "pg_segall": ["--update", "pg", "--seg", "8"],
        "tgt_seg2": ["--update", "target", "--seg", "2"], "tgt_seg3": ["--update", "target", "--seg", "3"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c25f_kkrl_{arm}_s{s}"
        jobs.append({"name": name, "args": A + a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
