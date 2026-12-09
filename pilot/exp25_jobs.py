"""Experiment 25 for the GPU gate: Knights and Knaves with a terminal reward only (cells_kk_rl.py): terminal only
(GRPO-style), manual shaping (per-person reward), the Dreamer's world model asked one change at a time, and Shapley over
changes (with ablations of the number of orders and of the segmentation); the looped system trained by the Dreamer,
the same with gradient descent, and a transformer."""
import json

jobs = []
arms = {"dr_reinforce": ["--actor", "dreamer", "--credit", "reinforce"],
        "dr_shaped": ["--actor", "dreamer", "--credit", "shaped"],
        "dr_wm1": ["--actor", "dreamer", "--credit", "wm1"],
        "dr_wmshap": ["--actor", "dreamer", "--credit", "wmshap"],
        "dr_wmshap_M2": ["--actor", "dreamer", "--credit", "wmshap", "--M", "2"],
        "dr_wmshap_M32": ["--actor", "dreamer", "--credit", "wmshap", "--M", "32"],
        "dr_wmshap_seg2": ["--actor", "dreamer", "--credit", "wmshap", "--seg", "2"],
        "bptt_wmshap": ["--actor", "bptt", "--credit", "wmshap"],
        "tf_reinforce": ["--actor", "tf", "--credit", "reinforce"],
        "tf_wmshap": ["--actor", "tf", "--credit", "wmshap"]}
for s in (0, 1):
    for arm, a in arms.items():
        name = f"c25_kkrl_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 2500, "jobs": jobs}, indent=1))
