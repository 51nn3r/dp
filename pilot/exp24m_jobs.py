"""Experiment 24m for the GPU gate: K&K (cells_kk.py, one-layer loop d128, 4..8 rewrites): the author's disputes
with the Dreamer's sensitivity model G(x, v) of a rewrite, learned from forward runs only (random small input changes:
<G(x, v), dx> fits <v, f(x + dx) - f(x)>); the first 3000 updates only the last rewrite learns."""
import json

jobs = []
B = ["--method", "dreamer", "--prop", "sens", "--norm", "batch", "--kmin", "4", "--size", "abs", "--inv_steps", "2"]
arms = {"loop_sens0.3_k4": B + ["--beta", "0.3", "--resize", "none"],
        "loop_sens0.3_k4_keep": B + ["--beta", "0.3", "--resize", "keep"],
        "loop_sens1_k4": B + ["--beta", "1.0", "--resize", "none"],
        "loop_sens0.3_k4_p16": B + ["--beta", "0.3", "--resize", "none", "--probes", "16"]}
for arm, a in arms.items():
    name = f"c24m_kk_{arm}_s0"
    jobs.append({"name": name, "args": a + ["--seed", "0", "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
