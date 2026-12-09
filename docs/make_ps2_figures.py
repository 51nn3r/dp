"""Figures for the PS2 slides and the thesis. K&K: read from pilot/runs_server (exp25c/j/k/l/m, seeds 0-4);
registers: counts from pilot/NOTES_exp21_25.md (exp23/23h). Output: thesis/images/ps2/*.png (English) or
thesis/images/ps2/sk/*.png with the argument sk (Slovak labels)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
OUT = Path(__file__).resolve().parent.parent / "thesis" / "images" / "ps2" / ("sk" if LANG == "sk" else "")
SK = {"terminal only\n(GRPO-style)": "iba terminálna\nodmena (GRPO)", "manual\nshaping": "ručné\ntvarovanie",
      "world model\nas critic": "model sveta\nako kritik", "Shapley\nper person": "Shapley\npo osobách",
      "Shapley\npairs": "Shapley\ndvojice", "Shapley\ngroups of 3": "Shapley\ntrojice",
      "Shapley\nwhole answer": "Shapley\ncelá odpoveď", "puzzles solved (2 people)": "vyriešené hádanky (2 ľudia)",
      "Knights and Knaves, terminal reward only: credit per decision (dots = seeds, bar = mean)":
          "Rytieri a klamári, iba terminálna odmena: kredit rozhodnutí (body = seedy, čiara = priemer)",
      "terminal only": "iba terminálna odmena", "per person": "po osobách", "pairs": "dvojice",
      "groups of 3": "trojice", "whole answer": "celá odpoveď", "people in the puzzle": "počet ľudí v hádanke",
      "puzzles solved (mean of 5 seeds)": "vyriešené hádanky (priemer 5 seedov)",
      "Shapley players: segmentation of the answer": "Hráči Shapleyho hry: segmentácia odpovede",
      "all edits\naccepted": "všetky úpravy\nprijaté", "Shapley M = 4\npairs of steps": "Shapley M = 4\ndvojice krokov",
      "runs solved (>= 0.99 at length 16, 32, 64)": "vyriešené behy (≥ 0.99 pri dĺžke 16, 32, 64)",
      "Register task: accept or dispute each edit by its Shapley value":
          "Úloha s registrami: prijatie alebo zamietnutie úpravy podľa Shapleyho hodnoty",
      "Number of sampled orders M (players = pairs)": "Počet navzorkovaných poradí M (hráči = dvojice)"}
T = (lambda x: SK.get(x, x)) if LANG == "sk" else (lambda x: x)
OUT.mkdir(parents=True, exist_ok=True)
ACCENT, GREY, DARK = "#4477AA", "#999999", "#222222"
plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})

import json
RUNS = Path(__file__).resolve().parent.parent / "pilot" / "runs_server"
SRC = {"reinforce": ["exp25c/c25c_kkrl_tf64_reinforce_s{}", "exp25k/c25k_kkrl_pg_reinforce_s{}", "exp25l/c25l_kkrl_pg_reinforce_s{}"],
       "shaped": ["exp25c/c25c_kkrl_tf64_shaped_s{}", "exp25l/c25l_kkrl_pg_shaped_s{}"],
       "wmq": ["exp25k/c25k_kkrl_pg_wmq_s{}", "exp25l/c25l_kkrl_pg_wmq_s{}"],
       "seg1": ["exp25c/c25c_kkrl_tf64_wmshap_s{}", "exp25k/c25k_kkrl_pg_seg1_s{}", "exp25l/c25l_kkrl_pg_seg1_s{}"],
       "seg2": ["exp25c/c25c_kkrl_tf64_wmshap_seg2_s{}", "exp25k/c25k_kkrl_pg_seg2_s{}", "exp25l/c25l_kkrl_pg_seg2_s{}"],
       "seg3": ["exp25j/c25j_kkrl_pg_seg3_s{}", "exp25k/c25k_kkrl_pg_seg3_s{}", "exp25l/c25l_kkrl_pg_seg3_s{}"],
       "segall": ["exp25j/c25j_kkrl_pg_segall_s{}", "exp25k/c25k_kkrl_pg_segall_s{}", "exp25l/c25l_kkrl_pg_segall_s{}"]}


def finals(arm):
    out = []
    for s in range(5):
        for pat in SRC[arm]:
            f = RUNS / (pat.format(s) + ".json")
            if f.exists():
                out.append(json.loads(f.read_text())["final"])
                break
    return out


R = {arm: finals(arm) for arm in SRC}
at = lambda arm, n: [r[str(n)] for r in R[arm]]
kk = [(T("terminal only\n(GRPO-style)"), at("reinforce", 2), GREY), (T("manual\nshaping"), at("shaped", 2), GREY),
      (T("world model\nas critic"), at("wmq", 2), GREY), (T("Shapley\nper person"), at("seg1", 2), ACCENT),
      (T("Shapley\npairs"), at("seg2", 2), ACCENT), (T("Shapley\ngroups of 3"), at("seg3", 2), ACCENT),
      (T("Shapley\nwhole answer"), at("segall", 2), ACCENT)]
fig, ax = plt.subplots(figsize=(14, 6.5))
for i, (name, v, c) in enumerate(kk):
    ax.scatter([i] * len(v), v, s=90, color=c, alpha=0.8, zorder=3)
    m = sum(v) / len(v)
    ax.plot([i - 0.3, i + 0.3], [m, m], color=DARK, lw=3, zorder=4)
    ax.text(i, 1.06, f"{m:.2f}", ha="center", fontsize=15, color=DARK)
ax.set_xticks(range(len(kk)))
ax.set_xticklabels([k[0] for k in kk], fontsize=13)
ax.set_ylim(0.3, 1.12)
ax.set_ylabel(T("puzzles solved (2 people)"))
ax.set_title(T("Knights and Knaves, terminal reward only: credit per decision (dots = seeds, bar = mean)"), fontsize=16)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "kk_terminal_credit.png", dpi=150)
plt.close(fig)

# segmentation ablation: mean at 2/3/4/5 people
mean = lambda v: sum(v) / len(v)
seg = {T(name): [mean(at(arm, n)) for n in (2, 3, 4, 5)] for name, arm in
       (("terminal only", "reinforce"), ("per person", "seg1"), ("pairs", "seg2"), ("groups of 3", "seg3"),
        ("whole answer", "segall"))}
fig, ax = plt.subplots(figsize=(10, 6))
for name, v in seg.items():
    st = dict(color=GREY, ls="--") if name == T("terminal only") else {}
    ax.plot([2, 3, 4, 5], v, marker="o", lw=2.5, label=name, **st)
ax.set_xticks([2, 3, 4, 5])
ax.set_xlabel(T("people in the puzzle"))
ax.set_ylabel(T("puzzles solved (mean of 5 seeds)"))
ax.set_title(T("Shapley players: segmentation of the answer"), fontsize=16)
ax.legend(frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "kk_segmentation.png", dpi=150)
plt.close(fig)

# registers: Shapley acceptance of carried-back edits, solved runs
reg = [(T("all edits\naccepted"), 0, 8), ("Shapley\nM = 4", 5, 8), ("Shapley\nM = 8", 3, 5), ("Shapley\nM = 16", 2, 8),
       (T("Shapley M = 4\npairs of steps"), 3, 5)]
fig, ax = plt.subplots(figsize=(11, 6))
xs = range(len(reg))
ax.bar(xs, [s / n for _, s, n in reg], color=[GREY] + [ACCENT] * 4, width=0.6)
for i, (_, s, n) in enumerate(reg):
    ax.text(i, s / n + 0.03, f"{s}/{n}", ha="center", fontsize=16)
ax.set_xticks(list(xs))
ax.set_xticklabels([r[0] for r in reg], fontsize=14)
ax.set_ylim(0, 1)
ax.set_ylabel(T("runs solved (>= 0.99 at length 16, 32, 64)"))
ax.set_title(T("Register task: accept or dispute each edit by its Shapley value"), fontsize=16)
fig.tight_layout()
fig.savefig(OUT / "registers_acceptance.png", dpi=150)
plt.close(fig)
print("written to", OUT)

# number of orders M with pairs as players (exp25m; M = 8 from exp25c/k/l)
SRC_M = {2: ["exp25m/c25m_kkrl_pg_seg2_M2_s{}"], 4: ["exp25m/c25m_kkrl_pg_seg2_M4_s{}"], 8: SRC["seg2"],
         16: ["exp25m/c25m_kkrl_pg_seg2_M16_s{}"]}
fig, ax = plt.subplots(figsize=(10, 6))
term = mean(at("reinforce", 2))
for i, (M, pats) in enumerate(SRC_M.items()):
    v = []
    for s in range(5):
        for pat in pats:
            f = RUNS / (pat.format(s) + ".json")
            if f.exists():
                v.append(json.loads(f.read_text())["final"]["2"])
                break
    ax.scatter([i] * len(v), v, s=90, color=ACCENT, alpha=0.8, zorder=3)
    ax.plot([i - 0.3, i + 0.3], [mean(v)] * 2, color=DARK, lw=3)
    ax.text(i, 1.04, f"{mean(v):.2f}", ha="center", fontsize=15)
ax.axhline(term, color=GREY, ls="--", lw=2)
ax.text(3.45, term + 0.015, T("terminal only"), color=GREY, ha="right", fontsize=13)
ax.set_xticks(range(4))
ax.set_xticklabels([f"M = {M}" for M in SRC_M])
ax.set_ylim(0.4, 1.1)
ax.set_ylabel(T("puzzles solved (2 people)"))
ax.set_title(T("Number of sampled orders M (players = pairs)"), fontsize=16)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "kk_orders_M.png", dpi=150)
plt.close(fig)
print("M figure written")
