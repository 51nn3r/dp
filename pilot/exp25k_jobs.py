"""Experiment 25k for the GPU gate: K&K with a terminal reward (cells_kk_rl.py, transformer actor d64 x 4, policy
gradient): the control 'the world model as a critic' (no changes asked) and third seeds of the segmentation ablation."""
import json

jobs = []
A = ["--actor", "tf", "--d", "64", "--layers", "4", "--update", "pg"]
arms = {"pg_wmq": ["--credit", "wmq"], "pg_reinforce": ["--credit", "reinforce"], "pg_seg1": ["--credit", "wmshap"],
        "pg_seg2": ["--credit", "wmshap", "--seg", "2"], "pg_seg3": ["--credit", "wmshap", "--seg", "3"],
        "pg_segall": ["--credit", "wmshap", "--seg", "8"]}
for arm, a in arms.items():
    for s in ((0, 1, 2) if arm == "pg_wmq" else (2,)):
        name = f"c25k_kkrl_{arm}_s{s}"
        jobs.append({"name": name, "args": A + a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
