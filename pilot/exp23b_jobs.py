"""Experiment 23b for the GPU gate: more seeds for the one place where Shapley acceptance changed the outcome
(S3, lengths 1..16: the Dreamer's wanted states carried back with step 0.5 fail when all edits are accepted)."""
import json

DR = ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "tpnorm"]
arms = {"dr_tpn0.5": DR, "dr_tpn0.5_shap4": DR + ["--shap", "4"], "dr_tpn0.5_shap8": DR + ["--shap", "8"],
        "dr_tpn0.5_shap16": DR + ["--shap", "16"], "dr_tpn0.5_shap4_seg2": DR + ["--shap", "4", "--seg", "2"]}
jobs = []
for s in (3, 4, 5, 6, 7):
    b = ["--group", "S3", "--L", "16", "--seed", str(s), "--updates", "10000", "--mix", "1", "--device", "cuda:0"]
    for arm, a in arms.items():
        name = f"c23b_S3_L16m1_{arm}_s{s}"
        jobs.append({"name": name, "args": b + a + ["--name", name]})
print(json.dumps({"hours": 8, "mem_mb": 1500, "jobs": jobs}, indent=1))
