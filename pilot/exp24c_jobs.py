"""Experiment 24c for the GPU gate: K&K with labels (cells_kk.py): the expert is a small transformer (several layers,
its own gradient inside), the loop applies it K times. d64 x 4 layers = exactly the reference transformer tf_d64_L4
(203k parameters) at K = 1; d96 x 2 layers (228k)."""
import json

jobs = []
L4 = ["--d", "64", "--per", "4", "--kmin", "1", "--kmax", "4"]
L2 = ["--d", "96", "--per", "2", "--kmin", "1", "--kmax", "8"]
arms = {"loop64x4_dr0.3": ["--method", "dreamer", "--beta", "0.3"] + L4,
        "loop64x4_dr1": ["--method", "dreamer", "--beta", "1.0"] + L4,
        "loop64x4_dr0.3_stmt": ["--method", "dreamer", "--beta", "0.3", "--read", "statement"] + L4,
        "loop64x4_bptt": ["--method", "bptt"] + L4,
        "loop96x2_dr0.3": ["--method", "dreamer", "--beta", "0.3"] + L2,
        "loop96x2_bptt": ["--method", "bptt"] + L2}
for s in (0,):
    for arm, a in arms.items():
        name = f"c24c_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 2500, "jobs": jobs}, indent=1))
