"""Runs that complete Tables 4 and 5 (parts BT, W and AX of timing.py): Class B with ambiguity sets of different width, the time to
compute a proved bound, and Class A with 8, 12 and 15 facilities for both ways of writing the revenue."""

import numpy as np

import timing
from common import RECORDED, read, whole

TITLE = "Class B, sets of different width; time to compute the bounds; Class A, all versions (Sections 4.3 and 4.4)"
RUNTIME = "7 hours, needs Gurobi"
PARTS = ["BT", "W", "AX"]


def run(folder, workers=1):
    timing.run(folder, PARTS)


def part(folder, p):
    try:
        return timing.load(folder, p)
    except SystemExit:
        print("\nNo runs of part %s yet." % p)


def bounds(folder):
    """part BT, and the runs of part BV with the time to compute the bound added to the time of Gurobi"""
    d = part(folder, "BT")
    if d is None:
        return
    print("Seconds to compute the bound that is proved in advance:")
    for m, g in d.groupby("method"):
        h = g[g.optimal]
        print("  %-10s %2d instances, %2d with a bound: %.1f to %.1f s, median %.1f s" % (m, len(g), len(h), h.seconds.min(), h.seconds.max(), h.seconds.median()))
    v = part(folder, "BV") if folder == RECORDED else None
    if v is not None:
        key = ["I", "N", "S", "seed"]
        t = d[(d.method == "class B") & d.optimal].set_index(key).seconds.rename("t_bound")
        a = v[v.method == "ours"].set_index(key).seconds.rename("ours")
        b = v[v.method == "valid"].set_index(key)[["seconds", "correct"]]
        j = b.join(a).join(t)
        j["total"] = np.where(j.correct, j.seconds + j.t_bound, 600.0)
        mean = lambda x: np.exp(np.log(x + 10).mean()) - 10
        print("  The %d instances of part BV: mean time %.1f s for BFBC, %.1f s for Gurobi, %.1f s with the time for the bound; BFBC is faster on %d" % (len(j), mean(j.ours), mean(j.seconds.where(j.correct, 600.0)), mean(j.total), (j.ours < j.total).sum()))


def width(folder):
    d = part(folder, "W")
    if d is None:
        return
    d["width"] = d.method.str.extract(r"e=([0-9.]+)")[0].astype(float)
    d["who"] = d.method.str.split().str[0]
    key = ["I", "S", "seed", "width"]
    d["best"] = d.groupby(key).true_value.transform("min")  # the instances differ in the width
    d["correct"] = d.optimal & ((d.true_value - d.best) <= timing.COST_TOL * d.best.abs()) & ((d.reported - d.best).abs() <= timing.VALUE_TOL * d.best.abs())
    a, b = (d[d.who == w].set_index(key) for w in ("ours", "valid"))
    p = a[["seconds", "nodes", "correct"]].join(b[["seconds", "nodes", "correct"]], rsuffix="_gurobi").join(read(RECORDED, "width.csv").set_index(key).common)
    p["ratio"] = p.seconds_gurobi / p.seconds
    print("\nClass B, ambiguity sets of different width: BFBC against Gurobi with the proved bound (%d of %d runs correct)" % (d.correct.sum(), len(d)))
    for c, name in ((1, "with"), (0, "without")):
        g = p[p.common == c]
        text = "  %-7s a common member: %2d problems, BFBC faster on %2d, ratio of times: median %.1f, %.2f to %.1f; mean times %.1f and %.1f s; nodes of Gurobi: median %s, %s to %s; of BFBC: %s, %s to %s"
        t = [float(np.exp(np.log(x[k] + 10).mean()) - 10) for x, k in ((g, "seconds"), (g, "seconds_gurobi"))]
        n = [whole(f(g[k])) for k in ("nodes_gurobi", "nodes") for f in (np.median, np.min, np.max)]
        print(text % ((name, len(g), (g.ratio > 1).sum(), g.ratio.median(), g.ratio.min(), g.ratio.max()) + tuple(t) + tuple(n)))


def class_a(folder):
    d = part(folder, "AX")
    if d is None:
        return
    d = d.join(d[d.method == "ours"].set_index(["I", "S", "seed"]).seconds.rename("t_ours"), on=["I", "S", "seed"])
    print("\nClass A, all correct treatments of the products; 'out': the revenue is written outside the worst case")
    for I, g in d.groupby("I"):
        o = g[g.method == "ours"]
        print("  %d facilities, %d instances. BFBC-S: %.2f to %.2f s" % (I, len(o), o.seconds.min(), o.seconds.max()))
        for m, h in g[g.method != "ours"].groupby("method"):
            text = "    %-17s %2d solved, %5.1f to %5.1f s, nodes %5.0f to %5.0f, at least %.0f times as long as BFBC-S"
            print(text % (m, h.correct.sum(), h.seconds.min(), h.seconds.max(), h.nodes.min(), h.nodes.max(), (h.seconds / h.t_ours).min()))


def show(folder=RECORDED):
    bounds(folder)
    width(folder)
    class_a(folder)


def check_new():
    return timing.check_new("AX")
