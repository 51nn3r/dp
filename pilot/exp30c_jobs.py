"""Experiment 30c: the output head's policy gradient with a stronger entropy bonus, alone and with the fixed routing,
20000 updates."""
import json

jobs = []
for check, extra, tag in [("head_rl", ["--G", "4", "--ent", "0.05"], "head_rl_G4_ent05"),
                          ("head_rl", ["--G", "4", "--ent", "0.1"], "head_rl_G4_ent10"),
                          ("head_rl", ["--G", "1", "--ent", "0.05"], "head_rl_G1_ent05"),
                          ("route_rl", ["--G", "4", "--ent", "0.05", "--steps", "4"], "route_rl_G4_ent05_steps4")]:
    name = f"c30c_{tag}_s0"
    jobs.append({"name": name, "args": ["--check", check] + extra + ["--updates", "20000", "--seed", "0",
                                                                        "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 3, "mem_mb": 3000, "jobs": jobs}, indent=1))
