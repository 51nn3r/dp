"""Experiment 23 for the GPU gate: the thesis's three regimes on the cell system (cells_tp.py, S3 word problem), in
settings where the first steps are never the last one (lengths min_len..L), so the terminal answer must be carried
back: terminal only (the last step / the Dreamer's wanted states carried back), manual shaping (every prefix's label),
Shapley over the Dreamer's edits (accept an edit when its Shapley value is positive), with ablations of the number of
Shapley samples and of the segmentation; gradient descent and a transformer as references."""
import json

jobs = []
def add(name, args):
    jobs.append({"name": name, "args": args + ["--name", name]})

DR = ["--method", "dreamer", "--target", "norm"]
arms = {"bptt": ["--method", "bptt"],
        "bptt_prefix": ["--method", "bptt", "--shaping", "prefix"],
        "tf_2x64": ["--method", "transformer", "--t_layers", "2", "--t_d", "64"],
        "dr_root0.5": DR + ["--beta", "0.5", "--prop", "none"],
        "dr_tpn0.1": DR + ["--beta", "0.1", "--prop", "tpnorm"],
        "dr_tpn0.5": DR + ["--beta", "0.5", "--prop", "tpnorm"],
        "dr_prefix0.5": DR + ["--beta", "0.5", "--shaping", "prefix"],
        "dr_tpn0.1_shap4": DR + ["--beta", "0.1", "--prop", "tpnorm", "--shap", "4"],
        "dr_tpn0.5_shap4": DR + ["--beta", "0.5", "--prop", "tpnorm", "--shap", "4"],
        "dr_tpn0.5_shap16": DR + ["--beta", "0.5", "--prop", "tpnorm", "--shap", "16"],
        "dr_tpn0.5_shap4_seg2": DR + ["--beta", "0.5", "--prop", "tpnorm", "--shap", "4", "--seg", "2"],
        "dr_tpn0.5_shap4_seg4": DR + ["--beta", "0.5", "--prop", "tpnorm", "--shap", "4", "--seg", "4"]}
for (L, mn) in ((8, 4), (16, 8)):
    for s in (0, 1, 2):
        b = ["--group", "S3", "--L", str(L), "--min_len", str(mn), "--seed", str(s), "--updates", "10000", "--mix", "1",
             "--device", "cuda:0"]
        for arm, a in arms.items():
            add(f"c23_S3_L{L}m{mn}_{arm}_s{s}", b + a)
for s in (0, 1, 2):                       # lengths 1..16, where carrying wanted states back failed (exp21 dr_tpn0.5)
    b = ["--group", "S3", "--L", "16", "--seed", str(s), "--updates", "10000", "--mix", "1", "--device", "cuda:0"]
    for arm in ("dr_tpn0.1", "dr_tpn0.5_shap4", "dr_tpn0.5_shap16"):
        add(f"c23_S3_L16m1_{arm}_s{s}", b + arms[arm])
print(json.dumps({"hours": 8, "mem_mb": 1500, "jobs": jobs}, indent=1))
