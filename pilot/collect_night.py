"""Tables for NOTES_exp21_25: reads runs_server/exp2*/NAME.json (results streamed back by the GPU gate).
  python3 collect_night.py            all experiments
  python3 collect_night.py exp24 ...  some"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "runs_server"


def rows(exp):
    out = collections.defaultdict(list)
    for f in sorted((ROOT / exp).glob("c*.json")):
        r = json.loads(f.read_text())
        m = re.match(r"c\w+?_(?:kk|kkrl|S\dw?_L[\dm]+)_(.+)_s(\d+)$", f.stem) or re.match(r"c\w+?_(.+)_s(\d+)$", f.stem)
        out[m.group(1)].append((int(m.group(2)), r))
    return out


def fmt(v):
    return "/".join(f"{x:.2f}" for x in v.values())


def table(exp):
    data = rows(exp)
    if not data:
        return
    print(f"\n### {exp}")
    for arm, runs in sorted(data.items()):
        runs.sort(key=lambda t: t[0])
        p = runs[0][1].get("params")
        mem = [r.get("peak_mem_mb") for _, r in runs if r.get("peak_mem_mb")]
        line = f"| {arm} | {p} | " + " ; ".join(f"s{s}: {fmt(r['final'])}" for s, r in runs)
        if mem:
            line += f" | mem {max(mem)} MB"
        print(line + " |")


if __name__ == "__main__":
    exps = sys.argv[1:] or sorted(d.name for d in ROOT.iterdir() if d.is_dir() and d.name.startswith("exp2"))
    for e in exps:
        table(e)
