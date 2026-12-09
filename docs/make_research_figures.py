"""Figures of the Research chapter (thesis/chapters/research.tex), redrawn with English or Slovak labels after the
author's Russian originals (kept in thesis/images/research/ru/). Curves: pilot/runs_server/exp47 (priority A,
modsum H8, seeds 0-9) and exp49 (seeds 10-39), mean test accuracy at every evaluation.
Output: thesis/images/research/*.png (English) or thesis/images/research/sk/*.png with the argument sk."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "thesis" / "images" / "research" / ("sk" if LANG == "sk" else "")
RUNS = ROOT / "pilot" / "runs_server"
OUT.mkdir(parents=True, exist_ok=True)
L = {"en": {"terminal": "Terminal", "uniform": "Uniform", "changed": "Changed uniform", "order": "Fixed order",
            "shapley4": "Shapley, M=4", "shapley16": "Shapley, M=16", "acc": "Mean accuracy",
            "updates": "Parameter updates", "hybrid": "Hybrid sequence", "reward": "Reward", "contrib": "Contribution",
            "foot1": "Replacement order: 1 → 2 → 3; the intermediate rewards are predicted by the model.",
            "foot2": "The end rewards are known; the inner numbers are illustrative.", "free": "free"},
     "sk": {"terminal": "Terminálny", "uniform": "Rovnomerný", "changed": "Podľa rozdielov", "order": "Pevné poradie",
            "shapley4": "Shapley, M=4", "shapley16": "Shapley, M=16", "acc": "Priemerná presnosť",
            "updates": "Aktualizácie parametrov", "hybrid": "Hybridná postupnosť", "reward": "Odmena",
            "contrib": "Príspevok",
            "foot1": "Poradie nahrádzania: 1 → 2 → 3; vnútorné odmeny predpovedá model.",
            "foot2": "Krajné odmeny sú známe; čísla vo vnútri sú ilustračné.", "free": "voľná"}}[LANG]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.fontset": "dejavuserif"})


def curve(pattern, seeds):
    """Mean test accuracy over seeds at every evaluation step."""
    sums = {}
    for s in seeds:
        for line in (RUNS / pattern.format(s)).read_text().splitlines():
            if line.startswith("@@RESULT "):
                for h in json.loads(line[9:])["history"]:
                    sums.setdefault(h["step"], []).append(h["accuracy"])
    steps = sorted(sums)
    assert all(len(sums[x]) == len(seeds) for x in steps), pattern
    return steps, [sum(sums[x]) / len(seeds) for x in steps]


STYLE = {"terminal": ("#1f77b4", "--", "o"), "uniform": ("#ff7f0e", ":", "s"), "changed": ("#2ca02c", "-.", "^"),
         "order": ("#d62728", "--", "D"), "shapley4": ("#9467bd", "-", "o"), "shapley16": ("#8c564b", "-", "o")}


def plot(series, name, ncol=2):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for key, (x, y) in series.items():
        c, ls, m = STYLE[key]
        ax.plot(x, y, color=c, linestyle=ls, marker=m, markersize=4.5, linewidth=2, label=L[key])
    ax.set_xlim(0, 3050)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_xlabel(L["updates"])
    ax.set_ylabel(L["acc"])
    ax.legend(loc="upper left", ncol=ncol, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


A = range(10)
plot({"terminal": curve("exp47/c47_prioA_h8_cv_terminal_s{}.log", A),
      "uniform": curve("exp47/c47_prioA_h8_pair_uniform_s{}.log", A),
      "changed": curve("exp47/c47_prioA_h8_pair_changed_uniform_s{}.log", A),
      "order": curve("exp47/c47_prioA_h8_pair_order_s{}.log", A),
      "shapley4": curve("exp47/c47_prioA_h8_pair_shapley_s{}.log", A)}, "modsum_h8_exp47.png", ncol=1)
B = range(10, 40)
plot({"order": curve("exp49/c49_h8_pair_order_s{}.log", B),
      "shapley4": curve("exp49/c49_h8_pair_shapley_s{}.log", B),
      "shapley16": curve("exp49/c49_h8_pair_shapley_p16_s{}.log", B)}, "modsum_h8_exp49.png")


def box(ax, x, y, text, face, edge, w=0.9, h=0.62, size=18):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


BLUE, BLUE_E, GREY, GREY_E = "#dce8f5", "#5b7189", "#eeeeee", "#9a9a9a"

# Modsum dependencies, H = 8
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.set_xlim(0.3, 8.7)
ax.set_ylim(-0.75, 3.2)
ax.axis("off")
for t in range(1, 9):
    free = t in (4, 8)
    box(ax, t, 0, f"$a_{t}$", GREY if free else BLUE, GREY_E if free else BLUE_E)
    ax.text(t, -0.55, L["free"] if free else str(t), ha="center", va="center", fontsize=12)
for (i, j, y, c, ls) in ((1, 5, 1.0, "#1f77b4", "-"), (2, 6, 1.75, "#ff7f0e", "--"), (3, 7, 2.5, "#2ca02c", ":")):
    ax.plot([i, i, j, j], [0.32, y, y, 0.32], color=c, linestyle=ls, linewidth=2.2)
    ax.text((i + j) / 2, y + 0.2, f"$(a_{i}+a_{j})\\ \\mathrm{{mod}}\\ 3=g_{i}$", ha="center", va="bottom", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "modsum_dependencies.png", dpi=200)
plt.close(fig)

# One permutation of the pair game, H = 3
fig, ax = plt.subplots(figsize=(9, 5))
ax.set_xlim(0, 9.4)
ax.set_ylim(-1.3, 4.6)
ax.axis("off")
ax.text(2.6, 4.25, L["hybrid"], ha="center", fontsize=16)
ax.text(6.3, 4.25, L["reward"], ha="center", fontsize=16)
ax.text(8.2, 4.25, L["contrib"], ha="center", fontsize=16)
rows = [("$B$", "bbb", "0", ""), ("$\\{1\\}$", "abb", "0.2", "+0.2"), ("$\\{1,2\\}$", "aab", "0.9", "+0.7"),
        ("$A$", "aaa", "1", "+0.1")]
for r, (lab, pat, rew, con) in enumerate(rows):
    y = 3.4 - r * 1.05
    ax.text(0.45, y, lab, ha="center", va="center", fontsize=16)
    for k, ch in enumerate(pat):
        box(ax, 1.5 + 1.1 * k, y, f"${ch}_{k + 1}$", BLUE if ch == "a" else GREY, BLUE_E if ch == "a" else GREY_E)
    ax.text(6.3, y, rew, ha="center", va="center", fontsize=16)
    ax.text(8.2, y, con, ha="center", va="center", fontsize=16)
    if r < 3:
        ax.annotate("", xy=(5.05, y - 0.62), xytext=(5.05, y - 0.43),
                    arrowprops={"arrowstyle": "-|>", "color": "#555555", "lw": 1.4})
ax.text(4.7, -0.55, L["foot1"], ha="center", fontsize=13)
ax.text(4.7, -1.0, L["foot2"], ha="center", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "pair_permutation.png", dpi=200)
plt.close(fig)
print("written to", OUT)
