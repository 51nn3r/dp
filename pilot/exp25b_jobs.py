"""Experiment 25b for the GPU gate: K&K with a terminal reward only (cells_kk_rl.py), the credit regimes compared on
one actor that learns K&K (a transformer d64 x 4 layers, ~200k parameters): terminal only (GRPO-style), manual
shaping, the Dreamer's world model one flip at a time, Shapley over flips (M 2/8/32, segments 1/2)."""
import json

jobs = []
A = ["--actor", "tf", "--d", "64", "--layers", "4"]
arms = {"tf64_reinforce": ["--credit", "reinforce"],
        "tf64_shaped": ["--credit", "shaped"],
        "tf64_wm1": ["--credit", "wm1"],
        "tf64_wmshap": ["--credit", "wmshap"],
        "tf64_wmshap_M2": ["--credit", "wmshap", "--M", "2"],
        "tf64_wmshap_M32": ["--credit", "wmshap", "--M", "32"],
        "tf64_wmshap_seg2": ["--credit", "wmshap", "--seg", "2"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c25b_kkrl_{arm}_s{s}"
        jobs.append({"name": name, "args": A + a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
