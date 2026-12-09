"""Experiment 25d for the GPU gate: as 25c (K&K, terminal reward only, transformer actor d64 x 4), but every credit is
used as the Dreamer's accepted edit: a per-decision target (--update target) instead of a policy gradient."""
import json

jobs = []
A = ["--actor", "tf", "--d", "64", "--layers", "4", "--update", "target"]
arms = {"tgt_reinforce": ["--credit", "reinforce"], "tgt_shaped": ["--credit", "shaped"],
        "tgt_wm1": ["--credit", "wm1"], "tgt_wmshap": ["--credit", "wmshap"],
        "tgt_wmshap_M2": ["--credit", "wmshap", "--M", "2"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c25d_kkrl_{arm}_s{s}"
        jobs.append({"name": name, "args": A + a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
