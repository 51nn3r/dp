"""Experiment 47: re-check of the author's own RSSM settings (dreamer_shapley_results.json) with many seeds.
A1: cv_standard as archived (H6, 600 steps, width 48, 4x4 latent, batch 64, cv_draws 1), seeds 0..19, 4 cv methods.
A2: pair_standard / pair_changed_uniform as archived (H6, 750 steps, cv_draws 2, pair_perms 4), seeds 0..19.
C:  A1 and A2 for seeds 0..2 on the CPU with one thread, as the author ran them (exact reproduction check).
B:  report section 12, priority A: the same small model, H 6 and 8, 3000 steps, all 8 methods, seeds 0..9.
Entry rssm_shapley.py."""
import json

SMALL = ["batch=64", "imag_batch=32", "width=48", "groups=4", "classes=4", "replay_batches=128", "warmup=50",
         "cv_start=100", "test=768", "holdout=2048", "openloop_weight=0", "balance_reward=false",
         "diagnostic_batches=64", "diagnostic_batch=32"]
CV_STD = SMALL + ["steps=600", "cv_draws=1", "eval_every=200"]
PAIR_STD = SMALL + ["steps=750", "cv_draws=2", "eval_every=250", "pair_perms=4", "credit_mix=0.5"]
CV_M = ["terminal", "q", "banzhaf", "shapley"]
PAIR_M = ["uniform", "changed_uniform", "order", "shapley"]
jobs = []


def add(name, fam, m, H, seed, cfg, extra=()):
    jobs.append({"name": name, "mem_mb": 1500, "hours": 4,
                 "args": ["--family", fam, "--method", m, "--task", "modsum", "--H", str(H), "--seed", str(seed),
                          *extra, "--set", *cfg]})


for seed in range(3):                                   # C first: small and quick
    for m in CV_M:
        add(f"c47_cpu_cvstd_{m}_s{seed}", "cv", m, 6, seed, CV_STD, ("--device", "cpu", "--threads", "1"))
    for m in PAIR_M:
        add(f"c47_cpu_pairstd_{m}_s{seed}", "pair", m, 6, seed, PAIR_STD, ("--device", "cpu", "--threads", "1"))
for seed in range(20):
    for m in CV_M:
        add(f"c47_cvstd_{m}_s{seed}", "cv", m, 6, seed, CV_STD)
    for m in PAIR_M:
        add(f"c47_pairstd_{m}_s{seed}", "pair", m, 6, seed, PAIR_STD)
for seed in range(10):
    for H in (6, 8):
        for m in CV_M:
            add(f"c47_prioA_h{H}_cv_{m}_s{seed}", "cv", m, H, seed, SMALL + ["steps=3000", "cv_draws=1", "eval_every=250"])
        for m in PAIR_M:
            add(f"c47_prioA_h{H}_pair_{m}_s{seed}", "pair", m, H, seed,
                SMALL + ["steps=3000", "cv_draws=2", "eval_every=250", "pair_perms=4", "credit_mix=0.5"])
print(json.dumps({"hours": 4, "mem_mb": 1500, "jobs": jobs}, indent=1))
