"""Figure 2: (a) root gap of the linear relaxation of the standard formulation against the bound M; (b) root gap and (c) number of
nodes of the open-source solver HiGHS against the strength of the decision effect in Class C. The data come from root_gap.py."""

import os

import numpy as np

import root_gap
from common import RECORDED, figure_path, read

TITLE = "Figure 2: strength of the linear relaxations"
RUNTIME = "1 hour"
STYLE = {"A": ("#0072B2", "o"), "B": ("#D55E00", "s"), "C": ("#3B3B3B", "^")}


def run(folder, workers):
    root_gap.run(folder, workers)


def draw(folder=RECORDED):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42}
    plt.rcParams.update(size)
    d, w = read(folder, root_gap.FILE), read(folder, root_gap.FILE_SWITCH)
    fig = plt.figure(figsize=(4.62, 2.95), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.08])
    ax, bx = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1])
    cx = fig.add_subplot(grid[1, 1], sharex=bx)

    # (a) root gap against the bound
    x, ends, ends_ours = np.array(root_gap.FACTORS, float), [], []
    for kind, g in d.groupby("kind"):
        color, marker = STYLE[kind]
        v = 100 * g[[root_gap.LABEL(k) for k in root_gap.FACTORS]].median().to_numpy()
        ax.plot(x, v, color=color, marker=marker, ms=3, lw=1.1)
        ax.plot([0.7, 1e4], [100 * g.ours.median()] * 2, color=color, ls=(0, (4, 2)), lw=1.1)
        ax.plot((g.proved_bound / g.needed_bound).median(), 100 * g.gap_proved.median(), marker="x", color=color, ms=6.5, mew=1.6, zorder=5)
        ends.append((v[-1], kind))
        ends_ours.append((100 * g.ours.median(), kind))
    for e in (ends, ends_ours):  # labels at the right ends, moved apart where they would overlap
        last = -np.inf
        for v, kind in sorted(e):
            last = max(np.log10(v), last + 0.42)
            ax.text(1.6e4, 10**last, kind, color=STYLE[kind][0], va="center", fontweight="bold")
    ax.text(11.0, 5.2, "ours, no bound", va="bottom", color="#3B3B3B")
    ax.set(xscale="log", yscale="log", xlim=(0.7, 3.6e4), xlabel="bound $M$ as a multiple of $M^*$", ylabel="root gap (%)")
    ax.set_title("(a) Loss against the bound", loc="left")

    # (b), (c) root gap and number of nodes against the strength of the decision effect
    t = w.groupby("S").median(numeric_only=True)
    blue, dark, grey = "#0072B2", "#111111", "#7A7A7A"
    end = t.index[-1] + 0.012
    ours = 100 * w.groupby("S").ours.max()
    for a, series in (
        (bx, ((100 * t.M10000, dark, "^", "-", "$M=10^4$"), (100 * t.M10, grey, "v", "-", "$M=10$"), (ours, blue, "", (0, (4, 2)), "ours (max)"))),
        (cx, ((t.nodes_M10000, dark, "^", "-", "$M=10^4$"), (t.nodes_proved, grey, "v", "-", "proved $M$"), (t.nodes_ours, blue, "", (0, (4, 2)), "ours"))),
    ):
        last = np.inf
        for v, color, marker, line, name in series:
            a.plot(v.index, v, color=color, marker=marker, ms=2.6, lw=1.1, ls=line)
            y = np.log10(v.iloc[-1])
            top, bottom = (5.6, -0.6) if a is bx else (3.6, 0.0)
            y = min(y, last - 0.17 * (top - bottom))
            last = y
            a.text(end, 10**y, name, color=color, va="center")
        a.axvline(6 / 13, color="black", ls=":", lw=0.9)
        a.set(yscale="log")
    bx.set(xlim=(t.index[0] - 0.008, t.index[-1] + 0.125), ylabel="root gap (%)")
    cx.set(ylabel="nodes", xlabel="strength $S$ of the decision effect", xticks=[0.3, 0.4, 0.5, 0.6])
    bx.text(6 / 13 - 0.006, 10 ** (0.72 * np.log10(100 * t.M10000.max())), "predicted:\n$S=6/13$", ha="right", va="center", linespacing=0.95)
    bx.tick_params(labelbottom=False)
    bx.set_title("(b) Class C: root gap", loc="left")
    cx.set_title("(c) Class C: search effort of HiGHS", loc="left")
    for a in (ax, bx, cx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(which="minor", left=False, bottom=False)
    return fig


def show(folder=RECORDED):
    fig = draw(folder)
    path = figure_path(folder, "figure2.pdf")
    fig.savefig(path, metadata={"CreationDate": None})
    fig.savefig(path[:-3] + "png", dpi=220)
    print("Figure written to %s (the figure of the paper is results/recorded/figure2.pdf)" % os.path.relpath(path, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace(os.sep, "/"))
    root_gap.show(folder)


def check_new():
    return root_gap.check_new()
