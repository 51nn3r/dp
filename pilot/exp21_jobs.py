"""Experiment 21 for the GPU gate: the Dreamer's wanted states vs gradient descent vs transformers, with and without a
non-differentiable write (cells_tp.py; random lengths 1..L, test at L, 2L, 4L)."""
import json

jobs = []
def add(name, args, mem=1500):
    jobs.append({"name": name, "args": args + ["--name", name], "mem_mb": mem})

for L in (8, 16):
    for s in (0, 1, 2):
        b = ["--group", "S3", "--L", str(L), "--seed", str(s), "--updates", "10000", "--mix", "1", "--device", "cuda:0"]
        arms = {"bptt": ["--method", "bptt"],
                "dr_root0.1": ["--method", "dreamer", "--target", "norm", "--beta", "0.1", "--prop", "none"],
                "dr_root0.5": ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "none"],
                "dr_tpn0.5": ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "tpnorm"],
                "tf_2x64": ["--method", "transformer", "--t_layers", "2", "--t_d", "64"],
                "tf_4x128": ["--method", "transformer", "--t_layers", "4", "--t_d", "128"],
                "sign_bptt": ["--method", "bptt", "--quant", "sign"],
                "sign_bptt_st": ["--method", "bptt", "--quant", "st"],
                "sign_dr_root0.5": ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "none", "--quant", "sign"],
                "sign_dr_tpn0.5": ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "tpnorm", "--quant", "sign"]}
        for arm, a in arms.items():
            add(f"c21_S3_L{L}_{arm}_s{s}", b + a)
for s in (0, 1):
    b = ["--group", "S5", "--L", "8", "--seed", str(s), "--updates", "30000", "--mix", "1", "--device", "cuda:0",
         "--d", "128", "--width", "256"]
    for arm, a in {"bptt": ["--method", "bptt"],
                   "dr_root0.5": ["--method", "dreamer", "--target", "norm", "--beta", "0.5", "--prop", "none"],
                   "tf_4x128": ["--method", "transformer", "--t_layers", "4", "--t_d", "128"]}.items():
        add(f"c21_S5w_L8_{arm}_s{s}", b + a, 2500)
print(json.dumps({"hours": 8, "jobs": jobs}, indent=1))
