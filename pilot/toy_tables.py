"""Markdown tables of the toy results (runs/exp13_toy_credit/*.json) for the critique."""

import json
import sys
from pathlib import Path

D = Path("runs/exp13_toy_credit")


def chain_table(name, labels=None):
    p = D / f"{name}.json"
    if not p.exists():
        return f"({name}: not finished yet; refresh with python3 toy_tables.py)"
    rs = json.loads(p.read_text())
    ns = sorted({r["n"] for r in rs})
    order = []
    for r in rs:
        if r["label"] not in order:
            order.append(r["label"])
    if labels:
        order = [x for x in labels if x in order]
    lines = ["| method | " + " | ".join(f"chain{n}" for n in ns) + " |", "|---" * (len(ns) + 1) + "|"]
    for lab in order:
        cells = []
        for n in ns:
            acc = [r["acc"] for r in rs if r["label"] == lab and r["n"] == n]
            cells.append(f"{sum(acc) / len(acc):.2f} ({', '.join(f'{a:.2f}' for a in acc)})" if acc else "")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tree3_table():
    p = D / "tree3.json"
    if not p.exists():
        return "(tree3: not run)"
    rs = json.loads(p.read_text())
    order = []
    for r in rs:
        if r["label"] not in order:
            order.append(r["label"])
    lines = ["| method | tree3 |", "|---|---|"]
    for lab in order:
        acc = [r["acc"] for r in rs if r["label"] == lab]
        lines.append(f"| {lab} | {sum(acc) / len(acc):.2f} ({', '.join(f'{a:.2f}' for a in acc)}) |")
    return "\n".join(lines)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["main", "spine", "long5", "shared", "init1"]:
        print(f"### {name}\n{chain_table(name)}\n")
    print(f"### tree3\n{tree3_table()}")
