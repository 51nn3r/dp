"""Experiment 30b: the output head's policy-gradient rule with a group baseline (G answers per task), alone and with
the fixed routing."""
import json

jobs = []
for check, extra, tag in [("head_rl", ["--G", "4"], "head_rl_G4"), ("head_rl", ["--G", "4", "--noise", "1"], "head_rl_G4_noise"),
                          ("head_rl", ["--G", "4", "--ent", "0.05"], "head_rl_G4_ent05"),
                          ("route_rl", ["--G", "4", "--steps", "4"], "route_rl_G4_steps4")]:
    name = f"c30b_{tag}_s0"
    jobs.append({"name": name, "args": ["--check", check] + extra + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 3, "mem_mb": 3000, "jobs": jobs}, indent=1))
