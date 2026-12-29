"""Table 5: Class B, BFBC against Gurobi on the standard formulation (part B of timing.py)."""

import numpy as np

import timing
from common import RECORDED, print_rows, whole

TITLE = "Table 5: comparison on Class B"
RUNTIME = "10 hours, needs Gurobi"
METHODS = ["ours", "M=10", "M=100", "M=1e4", "ind", "direct"]


def run(folder, workers=1):
    timing.run(folder, ["B"])


def mean_time(g):
    """shifted geometric mean, shift 10 seconds; an instance that is not solved counts with the time limit"""
    t = np.where(g.correct, np.minimum(g.seconds, g.time_limit), g.time_limit)
    return np.exp(np.log(t + 10.0).mean()) - 10.0


def show(folder=RECORDED):
    d = timing.load(folder, "B")
    rows = []
    for I, g in list(d.groupby("I")) + [("All", d)]:
        cells = [str(I)]
        for m in METHODS:
            h = g[g.method == m]
            cells += [str(int(h.correct.sum())), whole(mean_time(h)) if len(h) else "--"]
        rows.append(" & ".join(cells) + "\\\\")
    print_rows(["I"] + [t for m in METHODS for t in (m + " solved", "time")], rows)
    nodes = [whole(d[(d.method == m) & d.correct].nodes.median()) for m in METHODS]
    rows.append("Nodes & " + " & ".join("\\multicolumn{2}{c}{%s}" % n for n in nodes) + "\\\\")
    print("  median nodes over solved instances:", ", ".join("%s %s" % t for t in zip(METHODS, nodes)))
    p = d.pivot_table(index=["I", "S", "seed"], columns="method", values=["seconds", "correct"], aggfunc="first")
    for m in METHODS[1:]:
        if m not in p["seconds"]:
            continue
        both = (p["correct"]["ours"] == True) & (p["correct"][m] == True)  # noqa: E712
        r = p["seconds"][m][both] / p["seconds"]["ours"][both]
        print(
            "  against %-6s both solve %d, ours faster on %d, ratio of times: median %.1f, range %.2f to %.1f"
            % (m, both.sum(), (r > 1).sum(), r.median(), r.min(), r.max())
        )
    print("  largest multiplier in a correct solution: %.1f" % d[d.correct].Lmax.max())
    print("  incorrect results reported as optimal: %d" % int((d.optimal & ~d.correct).sum()))
    g = d[(d.method == "direct") & d.correct]
    if len(g):
        for I, h in g.groupby("I"):
            print("  products without a bound, I = %d: complete tree of %s nodes on %d of %d solved instances" % (I, whole(2 ** (I + 1) - 1), (h.nodes == 2 ** (I + 1) - 1).sum(), len(h)))
    if "ours_split" in set(d.method):
        g = d[d.no_root_rule == 1]
        print("  instances whose root node has no rule, seconds:")
        print(g.pivot_table(index=["I", "S", "seed"], columns="method", values="seconds").round(0).to_string())
    print("  speed check: %.2f to %.2f s" % (d.speed_check.min(), d.speed_check.max()))
    return rows


def check_new():
    return timing.check_new("B")
