"""Experiment 24l for the GPU gate: K&K (cells_kk.py, one-layer loop d128, 4..8 rewrites): the author's disputes
with the Dreamer's local inverse parametrised as "the same change" plus a learned correction (0 at first; a rewrite
is residual); inv_steps 0 = the same change carried back unchanged (no inverse learned at all)."""
import json

jobs = []
B = ["--method", "dreamer", "--prop", "ltp", "--norm", "batch", "--kmin", "4", "--size", "abs"]
arms = {"loop_ltpres0.3_k4": B + ["--beta", "0.3", "--resize", "none", "--inv_steps", "2"],
        "loop_ltpres0.3_k4_keep": B + ["--beta", "0.3", "--resize", "keep", "--inv_steps", "2"],
        "loop_ltpres1_k4": B + ["--beta", "1.0", "--resize", "none", "--inv_steps", "2"],
        "loop_ident0.3_k4": B + ["--beta", "0.3", "--resize", "none", "--inv_steps", "0"]}
for arm, a in arms.items():
    name = f"c24l_kk_{arm}_s0"
    jobs.append({"name": name, "args": a + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
