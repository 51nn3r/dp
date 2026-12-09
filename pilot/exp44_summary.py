"""Summary of exp44 (or a later run of rssm_shapley.py): per task and method, holdout mean +- sd over seeds,
mean accuracy over the curve (AUC), first step at 90% of the final best, and the credit diagnostic at the end
(sign accuracy vs exact Shapley for H<=10, else vs MC-oracle). Usage: python3 exp44_summary.py DIR [--md]"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ORDER = {"cv": ["terminal", "q", "banzhaf", "shapley"], "pair": ["uniform", "changed_uniform", "order", "shapley"]}


def load(d):
    runs = []
    for f in sorted(Path(d).glob("*.log")):
        res = None
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("@@RESULT "):
                res = json.loads(line[9:])
        if res is None:
            hist = [ln for ln in f.read_text(errors="replace").splitlines() if " acc=" in ln and "/" in ln.split()[1]]
            runs.append(dict(name=f.stem, partial=hist[-1][:120] if hist else "started"))
            continue
        res["name"] = f.stem
        runs.append(res)
    return runs


def ms(xs):
    if not xs:
        return "-"
    m = statistics.mean(xs)
    return f"{m:.3f}" + (f" ± {statistics.stdev(xs):.3f}" if len(xs) > 1 else "") + f" ({len(xs)})"


def credit_curve(r):
    """Mean over evaluations (where defined) of the sign accuracy of each credit vs exact Shapley (H<=10) or
    vs MC-oracle (order, shapley only)."""
    acc = defaultdict(list)
    for h in r.get("history") or []:
        c = (h.get("report") or {}).get("credit")
        if not c:
            continue
        ex = c.get("exact_reference")
        items = {k: v["sign_accuracy"] for k, v in ex["methods"].items()} if ex else \
            {"order": c["order"]["own_sign_accuracy"], "shapley": c["shapley"]["own_sign_accuracy"]}
        for k, v in items.items():
            if v is not None:
                acc[k].append(v)
    return {k: statistics.mean(v) for k, v in acc.items()}


def collapsed(r):
    """Reached >= 95% test accuracy and later fell by more than 50 points."""
    best = 0.0
    for h in r["history"]:
        best = max(best, h["accuracy"])
        if best >= 0.95 and h["accuracy"] < best - 0.5:
            return True
    return False


def main():
    d = sys.argv[1]
    runs = load(d)
    done = [r for r in runs if "holdout" in r]
    print(f"{len(done)} finished, {len(runs) - len(done)} running or cut")
    groups = defaultdict(list)
    for r in done:
        groups[(r["task"], r["horizon"], r["family"], r["method"])].append(r)
    for task, H in sorted({(k[0], k[1]) for k in groups}):
        print(f"\n## {task} H={H}")
        print("| family | method | holdout (final) | test acc, last quarter | AUC | step to 90% of best | collapses | "
              "credit sign acc, mean over evals: shapley / order / changed_uniform / oracle_mc |")
        print("|---|---|---|---|---|---|---|---|")
        for fam, methods in ORDER.items():
            for m in methods:
                rs = groups.get((task, H, fam, m), [])
                if not rs:
                    continue
                hold = [r["holdout"] for r in rs]
                auc = [statistics.mean(h["accuracy"] for h in r["history"]) for r in rs]
                last = [statistics.mean(h["accuracy"] for h in r["history"][-max(1, len(r["history"]) // 4):]) for r in rs]
                steps = []
                for r in rs:
                    best = max(h["accuracy"] for h in r["history"])
                    if best > 0:
                        steps.append(next(h["step"] for h in r["history"] if h["accuracy"] >= 0.9 * best))
                cr = [credit_curve(r) for r in rs]

                def avg(key):
                    xs = [c[key] for c in cr if key in c]
                    return f"{statistics.mean(xs):.2f}" if xs else "-"
                st = f"{statistics.mean(steps):.0f}" if steps else "-"
                print(f"| {fam} | {m} | {ms(hold)} | {ms(last)} | {ms(auc)} | {st} | {sum(map(collapsed, rs))}/{len(rs)} | "
                      f"{avg('shapley')} / {avg('order')} / {avg('changed_uniform')} / {avg('oracle_mc')} |")


if __name__ == "__main__":
    main()
