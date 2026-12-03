"""Experiment 18b for the GPU gate: the weighted-runs arms on tree7 with 4 cells, run to the end (exp 17 stopped them
midway), next to exp 18's gradient arms (python3 exp18b_jobs.py > runs/exp18b_jobs.json; NOTES_exp18.md)."""
import json

T = ["--program", "tree", "--nodes", "7", "--S", "4", "--updates", "8000", "--view", "own", "--curriculum", "1", "--dep", "1",
     "--eval_every", "200", "--device", "cuda:0", "--out", "-"]
FIX = ["--center", "1", "--eps_em", "0.1"]
ARMS = {"em": ["--arm", "em"] + FIX, "em_ucell": ["--arm", "em"] + FIX + ["--cell_prior", "uniform"],
        "dreamer_em_ucell": ["--arm", "dreamer", "--em", "1"] + FIX + ["--cell_prior", "uniform"]}
jobs = [{"name": f"rd_t7s4_{a}_s{s}", "args": T + v + ["--seed", str(s), "--name", f"rd_t7s4_{a}_s{s}"]}
        for s in (0, 1, 2) for a, v in ARMS.items()]
print(json.dumps({"hours": 8, "mem_mb": 7000, "jobs": jobs}, indent=1))
