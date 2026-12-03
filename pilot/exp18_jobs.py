"""Jobs of experiment 18 for the GPU gate (python3 exp18_jobs.py > runs/exp18_jobs.json; NOTES_exp18.md)."""
import json

TASKS = {"t3s2": ["--program", "tree", "--nodes", "3", "--S", "2", "--updates", "3000"],
         "t7s4": ["--program", "tree", "--nodes", "7", "--S", "4", "--updates", "8000"]}
COMMON = ["--view", "own", "--curriculum", "1", "--dep", "1", "--eval_every", "200", "--device", "cuda:0", "--out", "-"]
ARMS = {"backprop": (["--arm", "backprop"], 4000), "backprop_sw": (["--arm", "backprop", "--soft_writer", "1"], 4000),
        "dgrad": (["--arm", "dgrad"], 9000), "dgrad_sw": (["--arm", "dgrad", "--soft_writer", "1"], 9000),
        "backprop_wrl": (["--arm", "backprop", "--writer_rl", "1", "--rl_ent", "0.01"], 4000)}
jobs = []
for task in ("t3s2", "t7s4"):
    for seed in (0, 1, 2):
        for arm, (a, mem) in ARMS.items():
            name = f"rd_{task}_{arm}_s{seed}"
            jobs.append({"name": name, "args": TASKS[task] + a + COMMON + ["--seed", str(seed), "--name", name],
                         "mem_mb": mem})
print(json.dumps({"hours": 8, "jobs": jobs}, indent=1))
