"""Shapley vs order (and Shapley with 16 permutations) on the author's small model, modsum H8, 3000 steps:
exp49 seeds 10..39, plus exp47 priority-A seeds 0..9 for shapley and order. Paired sign-flip tests over seeds
(Monte Carlo above 20 seeds), bootstrap 95% CI of the mean paired difference.
Usage: python3 exp49_analyze.py RUNS_SERVER_DIR"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def runs(d, pattern, label):
    out = {}
    for f in Path(d).glob(pattern):
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("@@RESULT "):
                r = json.loads(line[9:])
                h = r["history"]
                out[r["seed"]] = dict(hold=r["holdout"], auc=st.mean(x["accuracy"] for x in h),
                                      first=next((x["step"] for x in h if x["accuracy"] >= 0.95), None),
                                      sec=h[-1]["seconds"])
    return label, out


def paired(d, rng):
    d = np.asarray(d)
    n = len(d)
    if n <= 20:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = rng.choice([-1, 1], size=(200000, n))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main():
    d = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    R = dict([runs(d / "exp49", "c49_h8_pair_shapley_s*.log", "shapley"),
              runs(d / "exp49", "c49_h8_pair_order_s*.log", "order"),
              runs(d / "exp49", "c49_h8_pair_shapley_p16_s*.log", "shapley_p16")])
    _, s47 = runs(d / "exp47", "c47_prioA_h8_pair_shapley_s*.log", "")
    _, o47 = runs(d / "exp47", "c47_prioA_h8_pair_order_s*.log", "")
    R["shapley"].update(s47)
    R["order"].update(o47)
    for k, v in R.items():
        f = [x["first"] for x in v.values() if x["first"]]
        print(f"{k:12s} seeds {len(v):2d} solved {sum(x['hold'] >= 0.95 for x in v.values()):2d}  holdout "
              f"{st.mean(x['hold'] for x in v.values()):.3f}  AUC {st.mean(x['auc'] for x in v.values()):.3f} ± "
              f"{st.stdev(x['auc'] for x in v.values()):.3f}  first95 {st.mean(f):.0f} (n={len(f)})  "
              f"sec {st.mean(x['sec'] for x in v.values()):.0f}")
    for a, b in (("shapley", "order"), ("shapley_p16", "order"), ("shapley_p16", "shapley")):
        common = sorted(set(R[a]) & set(R[b]))
        for key in ("auc", "hold"):
            diff = np.array([R[a][s][key] - R[b][s][key] for s in common])
            boot = diff[rng.integers(0, len(diff), (20000, len(diff)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{a} - {b} ({len(common)} seeds) {key:4s}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] paired p "
                  f"{paired(diff, rng):.4f}  wins {int((diff > 0).sum())} losses {int((diff < 0).sum())}")


if __name__ == "__main__":
    main()
