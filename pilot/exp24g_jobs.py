"""Experiment 24g for the GPU gate: K&K with labels (cells_kk.py, one-layer loop d128): (1) a mixed schedule: 4..8
rewrites in 90% of batches and 0..3 in 10% (the early rewrites learn sometimes), for the Dreamer (only the last
rewrite learns, batch-mean step) and for the gradient; (2) the author's disputes with absolute step sizes (the relative
size made the cells grow); (3) a second seed of the Dreamer with batch-mean steps and 0..8 rewrites."""
import json

jobs = []
arms = {"loop_dr0.3_bn_k4mix": ["--method", "dreamer", "--beta", "0.3", "--norm", "batch", "--kmin", "4", "--kmix", "0.1"],
        "loop_dr1_bn_k4mix": ["--method", "dreamer", "--beta", "1.0", "--norm", "batch", "--kmin", "4", "--kmix", "0.1"],
        "loop_bptt_k4mix": ["--method", "bptt", "--kmin", "4", "--kmix", "0.1"],
        "loop_tp0.3abs_k4": ["--method", "dreamer", "--prop", "tp", "--size", "abs", "--norm", "batch", "--beta", "0.3",
                             "--kmin", "4"],
        "loop_tp0.3abs_k4mix": ["--method", "dreamer", "--prop", "tp", "--size", "abs", "--norm", "batch", "--beta",
                                "0.3", "--kmin", "4", "--kmix", "0.1"],
        "loop_dr0.3_bn": ["--method", "dreamer", "--beta", "0.3", "--norm", "batch"]}
for arm, a in arms.items():
    for s in ((0, 1) if arm == "loop_dr0.3_bn" else (0,)):
        name = f"c24g_kk_{arm}_s{s}"
        jobs.append({"name": name, "args": a + ["--seed", str(s), "--device", "cuda:0", "--name", name]})
print(json.dumps({"hours": 6, "mem_mb": 3000, "jobs": jobs}, indent=1))
