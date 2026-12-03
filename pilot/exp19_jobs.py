"""Jobs of experiment 19 for the GPU gate (python3 exp19_jobs.py > runs/exp19_jobs.json; NOTES_exp19.md)."""
import json

TASKS = {"t3s2": ["--program", "tree", "--nodes", "3", "--S", "2", "--updates", "3000"],
         "t7s4": ["--program", "tree", "--nodes", "7", "--S", "4", "--updates", "8000"]}
COMMON = ["--view", "own", "--curriculum", "1", "--dep", "1", "--eval_every", "200", "--device", "cuda:0", "--out", "-"]
ARMS = {"backprop": ["--arm", "backprop"], "backprop_sw": ["--arm", "backprop", "--soft_writer", "1"],
        "want": ["--arm", "want"], "want_w": ["--arm", "want", "--soft_writer", "1"]}
jobs = [{"name": f"rd_{t}_{a}_s{s}", "args": TASKS[t] + v + COMMON + ["--seed", str(s), "--name", f"rd_{t}_{a}_s{s}"]}
        for t in TASKS for s in (0, 1, 2) for a, v in ARMS.items()]
print(json.dumps({"hours": 8, "mem_mb": 3000, "jobs": jobs}, indent=1))
