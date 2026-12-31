"""Figure 1: (a) one instance with the bound of 100; (b) share of incorrect results for several bounds, on 48 generated instances."""

import os

import numpy as np

import class_a_model as am
import instances as ins
import lists
from common import RECORDED, compare, figure_path, parallel, read, write

TITLE = "Figure 1: effect of the bound on the multipliers"
RUNTIME = "3 minutes"
FILE = "figure1.csv"


def one(job):
    I, seed, S, variant = job
    info, rows, _ = am.analyse(ins.class_a(I, seed, S), variant, lists.FIGURE1_BOUNDS)
    return [
        dict(
            I=I,
            S=S,
            seed=seed,
            revenue="inside" if variant == "in" else "outside",
            M=r["M"],
            optimal_cost=info["F_star"],
            smallest_sufficient_bound=info["M_crit"],
            reported=r["value_under_cap"],
            true_cost=r["true_value_of_y_under_cap"],
            value_wrong=r["value_wrong"],
            set_wrong=r["decision_wrong"],
        )
        for r in rows
    ]


def run(folder, workers):
    jobs = [j + (v,) for j in lists.FIGURE1 for v in ("in", "out")]
    rows = [r for part in parallel(one, jobs, workers, "instances") for r in part]
    write(folder, FILE, rows, ["revenue", "I", "S", "seed", "M"])


def show(folder=RECORDED):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = read(folder, FILE)
    e = read(RECORDED, "table2.csv")
    e = e[(e.I == 5) & (e.S == 0.9) & (e.seed == 1)].iloc[0]  # the instance described in the introduction
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.titlesize": 8,
            "axes.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    blue, orange, grey = "#1F5FA8", "#B85C00", "#8A8A8A"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.62, 1.95), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.12]))
    # (a) one instance: what the bounded model promises, what its plan earns, and what the best plan earns
    profit = [-e.inside_reported, -e.inside_true, -e.optimal_cost]
    names = ["Computed plan,\nreported value", "Computed plan,\ntrue value", "Optimal plan,\ntrue value"]
    ax.barh([2, 1, 0], profit, height=0.55, color=[orange, grey, blue])
    for y, v in zip([2, 1, 0], profit):
        ax.text(v + 500, y, "{:,.0f}".format(v), va="center", ha="left")
    ax.set_yticks([2, 1, 0], names)
    ax.set(xlim=(0, 28500), ylim=(-0.5, 2.5), xlabel="Worst-case profit")
    ax.set_xticks([0, 10000, 20000], ["0", "10,000", "20,000"])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) One instance, $M=100$", loc="left")
    # (b) share of incorrect results against the bound, revenue inside the worst case
    for rev in ("inside", "outside"):
        g = d[d.revenue == rev]
        need = np.sort(g.drop_duplicates(["I", "S", "seed"]).smallest_sufficient_bound.values)
        t = 100 * g.groupby("M")[["value_wrong", "set_wrong"]].mean()
        assert np.allclose([100 * (need > m).mean() for m in t.index], t.value_wrong)  # the step curve agrees with the direct sweep
        print(
            "Revenue %s: value wrong %s %%, set wrong %s %% at M = %s; smallest sufficient bound %.0f to %.0f."
            % (rev, t.value_wrong.round(1).tolist(), t.set_wrong.round(1).tolist(), [int(m) for m in t.index], need.min(), need.max())
        )
        if rev == "inside":
            grid = np.unique(np.r_[10.0, need, 1000.0])
            bx.step(grid, [100 * (need > m).mean() for m in grid], where="post", color=blue, lw=1.6)
            bx.plot(t.index, t.set_wrong, color=orange, lw=1.1, ls=(0, (4, 2)), marker="o", ms=4, mfc="white", mew=1.1)
            ticks = [int(m) for m in t.index]
    bx.set(xscale="log", xlim=(8.5, 1500), ylim=(-6, 108), yticks=[0, 50, 100], xlabel="Bound $M$ on the multipliers", ylabel="Instances (%)")
    bx.set_xticks(ticks, ["%d" % m for m in ticks])
    bx.minorticks_off()
    bx.grid(axis="y", color="0.9", lw=0.6)
    bx.set_axisbelow(True)
    bx.text(330, 78, "Incorrect\noptimal value", color=blue, va="center", ha="left")
    bx.text(11, 48, "Suboptimal\nfacility set", color="#9A4C00", va="center", ha="left")
    bx.set_title("(b) 48 instances", loc="left")
    print("Instance of the introduction: reported %.0f, true profit of that plan %.0f, best plan %.0f; plans %s and %s." % (*profit, e.inside_y, e.optimal_y))
    out = figure_path(folder, "figure1.pdf")
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    print("Figure written to %s (the figure of the paper is results/recorded/figure1.pdf)" % os.path.relpath(out, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace(os.sep, "/"))


def check_new():
    return compare(FILE, ["revenue", "I", "S", "seed", "M"], ["optimal_cost", "smallest_sufficient_bound", "reported", "true_cost"], 1e-4)
