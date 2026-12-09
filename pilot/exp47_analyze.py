"""Analysis of exp47 (re-check of the author's RSSM settings). Groups runs by setting, prints per method the holdout
and AUC (mean test accuracy over the evaluations) as mean ± sd over seeds, and tests against the family baseline
(cv: terminal, pair: uniform) and Shapley against every other method: an unpaired permutation test of the mean
difference and a paired sign-flip test over seeds (the same seed = the same initial weights and task stream at
the start). Also compares the CPU reproduction with the author's archived holdouts.
Usage: python3 exp47_analyze.py RUN_DIR [ARCHIVE_JSON]"""
import itertools
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

BASE = {"cv": "terminal", "pair": "uniform"}
ORDER = {"cv": ["terminal", "q", "banzhaf", "shapley"], "pair": ["uniform", "changed_uniform", "order", "shapley"]}
NAME = re.compile(r"c47_(cpu_cvstd|cpu_pairstd|cvstd|pairstd|prioA_h(\d+)_(cv|pair))_(\w+?)_s(\d+)$")


def load(d):
    runs = {}
    for f in Path(d).glob("c47_*.log"):
        m = NAME.match(f.stem)
        res = None
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("@@RESULT "):
                res = json.loads(line[9:])
        if m is None or res is None:
            continue
        setting = m.group(1)
        fam = "cv" if "cv" in setting.split("_")[-1] or setting in ("cpu_cvstd", "cvstd") else "pair"
        if setting.startswith("prioA"):
            fam = m.group(3)
            setting = f"prioA_h{m.group(2)}"
        runs[(setting, fam, res["method"], int(m.group(5)))] = res
    return runs


def unpaired(a, b, rng, n=20000):
    a, b = np.asarray(a), np.asarray(b)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    if len(allv) <= 16:
        c = t = 0
        for idx in itertools.combinations(range(len(allv)), len(a)):
            mask = np.zeros(len(allv), bool)
            mask[list(idx)] = True
            t += 1
            c += abs(allv[mask].mean() - allv[~mask].mean()) >= obs - 1e-12
        return c / t
    perm = np.array([rng.permutation(len(allv)) for _ in range(n)])
    x = allv[perm[:, :len(a)]].mean(1)
    y = allv[perm[:, len(a):]].mean(1)
    return float((np.abs(x - y) >= obs - 1e-12).mean())


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    obs = abs(d.mean())
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())


def ms(x):
    return f"{st.mean(x):.3f} ± {st.stdev(x):.3f}" if len(x) > 1 else f"{x[0]:.3f}"


def main():
    runs = load(sys.argv[1])
    rng = np.random.default_rng(0)
    print(f"{len(runs)} finished runs")
    settings = sorted({(k[0], k[1]) for k in runs})
    for setting, fam in settings:
        if setting.startswith("cpu"):
            continue
        print(f"\n## {setting} {fam}")
        print("| method | seeds | holdout | AUC | vs " + BASE[fam] + " (holdout: unpaired p / paired p) | "
              "shapley vs this (AUC: unpaired p / paired p) |")
        print("|---|---|---|---|---|---|")
        per = {}
        for m in ORDER[fam]:
            seeds = sorted(s for (a, f, mm, s) in runs if a == setting and f == fam and mm == m)
            per[m] = {s: runs[(setting, fam, m, s)] for s in seeds}
        for m in ORDER[fam]:
            if not per[m]:
                continue
            hold = [per[m][s]["holdout"] for s in sorted(per[m])]
            auc = [st.mean(h["accuracy"] for h in per[m][s]["history"]) for s in sorted(per[m])]
            vs = sh = "-"
            common = sorted(set(per[m]) & set(per[BASE[fam]]))
            if m != BASE[fam] and len(common) > 2:
                a = [per[m][s]["holdout"] for s in common]
                b = [per[BASE[fam]][s]["holdout"] for s in common]
                vs = f"{unpaired(a, b, rng):.3f} / {paired(a, b):.3f}"
            common = sorted(set(per[m]) & set(per["shapley"]))
            if m != "shapley" and len(common) > 2:
                a = [st.mean(h["accuracy"] for h in per["shapley"][s]["history"]) for s in common]
                b = [st.mean(h["accuracy"] for h in per[m][s]["history"]) for s in common]
                sh = f"{unpaired(a, b, rng):.3f} / {paired(a, b):.3f}"
            print(f"| {m} | {len(hold)} | {ms(hold)} | {ms(auc)} | {vs} | {sh} |")
    if len(sys.argv) > 2:
        arch = json.load(open(sys.argv[2]))
        ref = {}
        for key, fam in (("cv_standard", "cv"), ("pair_standard", "pair"), ("pair_changed_uniform", "pair")):
            for e in arch[key]:
                for r in e["runs"]:
                    if r["horizon"] == 6:
                        ref[(fam, r["method"], r["seed"])] = r["holdout"]
        print("\n## CPU reproduction of the archived runs (holdout: archive / now)")
        for (setting, fam, m, s), r in sorted(runs.items()):
            if setting.startswith("cpu"):
                a = ref.get((fam, m, s))
                print(f"  {fam} {m} s{s}: {a if a is None else round(a, 4)} / {r['holdout']:.4f}"
                      + ("  same" if a is not None and abs(a - r["holdout"]) < 1e-6 else ""))


if __name__ == "__main__":
    main()
