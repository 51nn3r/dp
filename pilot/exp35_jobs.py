"""Experiment 35: world-model study on the cells task with frozen experts (wm_study.py), DreamerV3 RSSM."""
import json

jobs = [{"name": f"c35_wm_v3_s{s}", "args": ["--wm", "v3", "--seed", str(s), "--device", "cuda:0", "--name", f"c35_wm_v3_s{s}"]}
        for s in (0, 1)]
print(json.dumps({"hours": 6, "mem_mb": 8000, "jobs": jobs}, indent=1))
