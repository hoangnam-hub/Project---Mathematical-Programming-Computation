"""Table 5, column "Proved": Class B, Gurobi on the standard formulation with the smallest bound that we can prove in advance (part BV of timing.py).

The bound comes from a distribution rule with a slack (valid_bound_shared.py). It exists for the instances of Table 5 in
which no decision is forbidden. BFBC is run again next to it, so that both times come from one session."""

import timing
from common import RECORDED, whole
from table5 import METHODS, mean_time

TITLE = "Table 5: Class B, bound proved in advance"
RUNTIME = "70 minutes, needs Gurobi"


def run(folder, workers=1):
    timing.run(folder, ["BV"])


def show(folder=RECORDED):
    try:
        v = timing.load(folder, "BV")
    except SystemExit:
        return print("No runs with a bound proved in advance are recorded yet (part BV of the timing runs).")
    key = ["I", "S", "seed"]
    M = v[v.method == "valid"].note.str.extract(r"M=([0-9.e+]+)")[0].astype(float)
    print("%d instances; bounds proved in advance: M from %.0f to %.0f, median %.0f" % (len(M), M.min(), M.max(), M.median()))
    b = timing.load(RECORDED, "B").merge(v[key].drop_duplicates(), on=key)
    name = "Gurobi" if (v.solver == "gurobi").any() else "HiGHS"
    rows = [(name + ", proved bound", v[v.method == "valid"]), ("BFBC", v[v.method == "ours"])]
    rows += [("runs of Table 5, " + m, b[b.method == m]) for m in METHODS]
    for label, g in rows:
        nodes = whole(g[g.correct].nodes.median())
        print("  %-26s solved %2d of %d, mean time %6.1f s, median nodes %s" % (label, g.correct.sum(), len(g), mean_time(g), nodes))
    p = v.pivot_table(index=key, columns="method", values=["seconds", "correct"], aggfunc="first")
    both = (p["correct"]["ours"] == True) & (p["correct"]["valid"] == True)  # noqa: E712
    r = p["seconds"]["valid"][both] / p["seconds"]["ours"][both]
    print("  both solve %d, ours faster on %d, ratio of times: median %.2f, range %.2f to %.1f" % (both.sum(), (r > 1).sum(), r.median(), r.min(), r.max()))
    print("  incorrect results reported as optimal: %d" % int((v.optimal & ~v.correct).sum()))
    print("  speed check: %.2f to %.2f s" % (v.speed_check.min(), v.speed_check.max()))


def check_new():
    return timing.check_new("BV")
