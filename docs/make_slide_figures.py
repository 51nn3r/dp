from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = Path("/home/user/PycharmProjects/dp/thesis/images/slides")
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "#222222"
GREY = "#888888"
LIGHT = "#dddddd"
ACCENT = "#4477AA"

plt.rcParams.update({
    "font.size": 20,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})


def new_canvas():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)
    print(f"wrote {name}.png")


def slide_02_efficiency():
    fig, ax = new_canvas()
    big = mpatches.Circle((4.5, 5.5), 1.8, fc=LIGHT, ec=PRIMARY, lw=2.5)
    ax.add_patch(big)
    ax.text(4.5, 5.5, "LLM", ha="center", va="center", fontsize=28, color=PRIMARY)

    small = mpatches.Circle((11.5, 5.5), 1.0, fc=ACCENT, ec=PRIMARY, lw=2.5)
    ax.add_patch(small)
    ax.text(11.5, 5.5, "LLM", ha="center", va="center", fontsize=22, color="white")

    ax.annotate("", xy=(10.3, 5.5), xytext=(6.5, 5.5),
                arrowprops=dict(arrowstyle="->", lw=2.5, color=PRIMARY))

    star = mpatches.RegularPolygon((8, 1.8), numVertices=5, radius=0.7,
                                   orientation=0, fc=ACCENT, ec=PRIMARY, lw=1.5)
    ax.add_patch(star)

    ax.annotate("", xy=(8, 2.4), xytext=(4.5, 3.6),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=GREY, ls="--"))
    ax.annotate("", xy=(8, 2.4), xytext=(11.5, 4.4),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=GREY, ls="--"))

    save(fig, "slide_02_efficiency")


def slide_03_terminal_reward():
    fig, ax = new_canvas()
    xs = [2.5, 4.5, 6.5, 8.5, 10.5]
    for i, x in enumerate(xs):
        c = mpatches.Circle((x, 5.0), 0.65, fc=LIGHT, ec=PRIMARY, lw=2)
        ax.add_patch(c)
        ax.text(x, 5.0, f"$a_{i+1}$", ha="center", va="center", fontsize=24, color=PRIMARY)
        if i < len(xs) - 1:
            ax.annotate("", xy=(xs[i+1]-0.7, 5.0), xytext=(x+0.7, 5.0),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color=PRIMARY))
        ax.text(x, 6.9, "?", ha="center", va="center", fontsize=36, color=GREY)

    ax.annotate("", xy=(12.4, 5.0), xytext=(11.2, 5.0),
                arrowprops=dict(arrowstyle="->", lw=1.8, color=PRIMARY))
    big_r = mpatches.Circle((13.4, 5.0), 1.0, fc=ACCENT, ec=PRIMARY, lw=2.5)
    ax.add_patch(big_r)
    ax.text(13.4, 5.0, "$R$", ha="center", va="center", fontsize=36, color="white")

    save(fig, "slide_03_terminal_reward")


def slide_04_shapley_split():
    fig, ax = new_canvas()
    xs = [2.5, 4.5, 6.5, 8.5, 10.5]
    phis = [0.25, 0.10, 0.30, 0.20, 0.15]
    for i, (x, phi) in enumerate(zip(xs, phis)):
        c = mpatches.Circle((x, 5.0), 0.65, fc=LIGHT, ec=PRIMARY, lw=2)
        ax.add_patch(c)
        ax.text(x, 5.0, f"$a_{i+1}$", ha="center", va="center", fontsize=22, color=PRIMARY)
        ax.text(x, 6.8, fr"$\varphi_{i+1}$", ha="center", va="center",
                fontsize=24, color=ACCENT, fontweight="bold")
        if i < len(xs) - 1:
            ax.annotate("", xy=(xs[i+1]-0.7, 5.0), xytext=(x+0.7, 5.0),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color=PRIMARY))

    ax.annotate("", xy=(12.4, 5.0), xytext=(11.2, 5.0),
                arrowprops=dict(arrowstyle="->", lw=1.8, color=PRIMARY))
    big_r = mpatches.Circle((13.4, 5.0), 1.0, fc=ACCENT, ec=PRIMARY, lw=2.5)
    ax.add_patch(big_r)
    ax.text(13.4, 5.0, "$R$", ha="center", va="center", fontsize=30, color="white")

    ax.text(8, 2.4, r"$\sum_i \varphi_i = R$", ha="center", va="center",
            fontsize=36, color=PRIMARY)
    save(fig, "slide_04_shapley_split")


def slide_05_world_model_oracle():
    fig, ax = new_canvas()
    xs = [3, 5, 7, 9, 11]
    for i, x in enumerate(xs):
        c = mpatches.Circle((x, 7.5), 0.5, fc=LIGHT, ec=PRIMARY, lw=2)
        ax.add_patch(c)
        ax.text(x, 7.5, f"$a_{i+1}$", ha="center", va="center", fontsize=18, color=PRIMARY)

    S = [True, False, True, False, True]
    for i, (x, in_s) in enumerate(zip(xs, S)):
        if in_s:
            c = mpatches.Circle((x, 5.4), 0.5, fc=ACCENT, ec=PRIMARY, lw=2)
            ax.add_patch(c)
            ax.text(x, 5.4, f"$a_{i+1}$", ha="center", va="center", fontsize=18, color="white")
        else:
            c = mpatches.Circle((x, 5.4), 0.5, fc="white", ec=GREY, lw=2, ls="--")
            ax.add_patch(c)
            ax.text(x, 5.4, r"$\perp$", ha="center", va="center", fontsize=22, color=GREY)
    ax.text(1.0, 5.4, "$S$", ha="center", va="center", fontsize=26, color=ACCENT, fontweight="bold")

    ax.annotate("", xy=(7, 3.5), xytext=(7, 4.7),
                arrowprops=dict(arrowstyle="->", lw=2, color=PRIMARY))

    wm = mpatches.FancyBboxPatch((4.5, 2.1), 5, 1.4, boxstyle="round,pad=0.1",
                                 fc=LIGHT, ec=PRIMARY, lw=2)
    ax.add_patch(wm)
    ax.text(7, 2.8, "World model", ha="center", va="center",
            fontsize=22, color=PRIMARY, fontstyle="italic")

    ax.annotate("", xy=(12.4, 2.8), xytext=(9.6, 2.8),
                arrowprops=dict(arrowstyle="->", lw=2, color=PRIMARY))
    ax.text(13.6, 2.8, "$v(S)$", ha="center", va="center", fontsize=32, color=ACCENT, fontweight="bold")
    save(fig, "slide_05_world_model_oracle")


def slide_06_cells():
    fig, ax = new_canvas()
    cells = ["8 + 5", "13", ""]
    xs = [3.5, 8, 12.5]
    for i, (x, content) in enumerate(zip(xs, cells)):
        is_target = i == 1
        cell = mpatches.FancyBboxPatch((x-1.7, 3.8), 3.4, 2.2, boxstyle="round,pad=0.12",
                                       fc="white", ec=ACCENT if is_target else PRIMARY,
                                       lw=3 if is_target else 2.5)
        ax.add_patch(cell)
        ax.text(x, 4.9, content if content else "·", ha="center", va="center",
                fontsize=28, color=PRIMARY)

    pen = mpatches.FancyBboxPatch((6.8, 7.0), 2.4, 0.9, boxstyle="round,pad=0.1",
                                  fc=ACCENT, ec=PRIMARY, lw=2)
    ax.add_patch(pen)
    ax.text(8, 7.45, "write", ha="center", va="center", fontsize=20, color="white",
            fontweight="bold", fontstyle="italic")
    ax.annotate("", xy=(8, 6.1), xytext=(8, 6.95),
                arrowprops=dict(arrowstyle="->", lw=2.5, color=ACCENT))
    save(fig, "slide_06_cells")


def slide_09_cot_bloat():
    fig, ax = new_canvas()
    n_blocks = 32
    block_w = 0.36
    start_x = 1.2
    for i in range(n_blocks):
        x = start_x + i * (block_w + 0.04)
        active = i >= n_blocks - 3
        rect = mpatches.Rectangle((x, 4.4), block_w, 0.6,
                                  fc=ACCENT if active else LIGHT, ec="none")
        ax.add_patch(rect)
    last_x = start_x + (n_blocks - 1.5) * (block_w + 0.04)
    ax.annotate("", xy=(last_x, 4.2), xytext=(last_x, 3.0),
                arrowprops=dict(arrowstyle="->", lw=2, color=ACCENT))
    ax.text(last_x, 2.5, "active", ha="center", va="center", fontsize=20,
            color=ACCENT, fontweight="bold", fontstyle="italic")
    save(fig, "slide_09_cot_bloat")


def slide_10_small_vs_large():
    fig, ax = new_canvas()
    big = mpatches.Circle((3.5, 6.5), 1.5, fc=LIGHT, ec=PRIMARY, lw=2.5)
    ax.add_patch(big)
    ax.text(3.5, 6.5, "LLM", ha="center", va="center", fontsize=26, color=PRIMARY)
    n = 18
    for i in range(n):
        x = 1.0 + i * 0.32
        rect = mpatches.Rectangle((x, 3.7), 0.25, 0.5,
                                  fc=ACCENT if i >= n - 2 else LIGHT, ec="none")
        ax.add_patch(rect)

    small = mpatches.Circle((12.5, 6.5), 1.0, fc=ACCENT, ec=PRIMARY, lw=2.5)
    ax.add_patch(small)
    ax.text(12.5, 6.5, "LLM", ha="center", va="center", fontsize=22, color="white")
    for i in range(3):
        rect = mpatches.FancyBboxPatch((10.0 + i*1.8, 3.6), 1.4, 0.7,
                                       boxstyle="round,pad=0.05",
                                       fc="white", ec=PRIMARY, lw=2)
        ax.add_patch(rect)

    star = mpatches.RegularPolygon((8, 1.4), numVertices=5, radius=0.6,
                                   orientation=0, fc=ACCENT, ec=PRIMARY, lw=1.5)
    ax.add_patch(star)
    ax.text(8.9, 1.4, "?", ha="left", va="center", fontsize=32, color=PRIMARY)

    ax.annotate("", xy=(7, 1.6), xytext=(3.5, 2.9),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=GREY, ls="--"))
    ax.annotate("", xy=(9, 1.6), xytext=(12.5, 2.9),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=GREY, ls="--"))
    save(fig, "slide_10_small_vs_large")


def slide_11_near_term():
    fig, ax = new_canvas()
    ax.plot([2, 14], [4.5, 4.5], color=PRIMARY, lw=3, zorder=1)
    xs = [3, 8, 13]
    labels = ["Arithmetic", "XGBLoRA", "Chapters"]
    nums = ["1", "2", "3"]
    for x, label, n in zip(xs, labels, nums):
        circ = mpatches.Circle((x, 4.5), 0.7, fc=ACCENT, ec=PRIMARY, lw=2.5, zorder=2)
        ax.add_patch(circ)
        ax.text(x, 4.5, n, ha="center", va="center", fontsize=28, color="white", fontweight="bold")
        ax.text(x, 3.0, label, ha="center", va="center", fontsize=24,
                color=PRIMARY, fontstyle="italic")
    save(fig, "slide_11_near_term")


def slide_12_competitors():
    fig, ax = new_canvas()
    methods = [("AgeMem", "2026"), ("MemAct", "2025"), ("RUDDER", "2019")]
    xs = [3.2, 8, 12.8]
    for x, (name, year) in zip(xs, methods):
        card = mpatches.FancyBboxPatch((x-2, 3.5), 4, 3, boxstyle="round,pad=0.15",
                                       fc="white", ec=PRIMARY, lw=2.5)
        ax.add_patch(card)
        ax.text(x, 5.4, name, ha="center", va="center", fontsize=32,
                color=ACCENT, fontweight="bold")
        ax.text(x, 4.2, year, ha="center", va="center", fontsize=20, color=GREY)
    save(fig, "slide_12_competitors")


if __name__ == "__main__":
    slide_02_efficiency()
    slide_03_terminal_reward()
    slide_04_shapley_split()
    slide_05_world_model_oracle()
    slide_06_cells()
    slide_09_cot_bloat()
    slide_10_small_vs_large()
    slide_11_near_term()
    slide_12_competitors()
    print("\nall figures written to", OUT)