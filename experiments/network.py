"""Table 5, Class C (network hardening): BFBC against Gurobi on the standard formulation (parts CS and C of timing.py).

Part CS runs every method on the 30 small instances of hardening.py, whose optimum is known from complete enumeration, and
adds the bound 10^6. Part C runs the methods on 12 instances with 32 candidate lines and 8 candidate generator nodes. The
method "valid" is the standard formulation with a bound that is proved in advance (valid_bound_shared.py)."""

import timing
from common import RECORDED, num, print_rows, whole
from table5 import mean_time

METHODS = ["ours", "valid", "M=100", "M=1e4", "M=1e4 IF", "ind", "direct"]

TITLE = "Table 5, rows of Class C (network hardening)"
RUNTIME = "4.5 hours, needs Gurobi"


def run(folder, workers=1):
    timing.run(folder, ["CS", "C"])


def show(folder=RECORDED):
    try:
        d = timing.load(folder, "C")
    except SystemExit:
        print("No runs of Class C are recorded yet (part C of the timing runs).")
        small(folder)
        return []
    rows = []
    for N, g in list(d.groupby("N")) + [("All", d)]:
        cells = [N if N == "All" else num(N)]
        for m in METHODS:
            h = g[g.method == m]
            cells += [str(int(h.correct.sum())), whole(mean_time(h)) if len(h) else "--"]
        rows.append(" & ".join(cells) + "\\\\")
    print_rows(["scenarios"] + [t for m in METHODS for t in (m + " solved", "time")], rows)
    nodes = [whole(d[(d.method == m) & d.correct].nodes.median()) for m in METHODS]
    rows.append("Nodes & " + " & ".join("\\multicolumn{2}{c}{%s}" % n for n in nodes) + "\\\\")
    print("  median nodes over solved instances:", ", ".join("%s %s" % t for t in zip(METHODS, nodes)))
    p = d.pivot_table(index=["N", "S", "seed"], columns="method", values=["seconds", "correct"], aggfunc="first")
    for m in METHODS[1:]:
        if m not in p["seconds"]:
            continue
        both = (p["correct"]["ours"] == True) & (p["correct"][m] == True)  # noqa: E712
        r = p["seconds"][m][both] / p["seconds"]["ours"][both]
        if both.sum():
            print(
                "  against %-6s both solve %d, ours faster on %d, ratio of times: median %.2f, range %.2f to %.1f"
                % (m, both.sum(), (r > 1).sum(), r.median(), r.min(), r.max())
            )
    for N, g in d[d.method == "ours"].groupby("N"):
        print("  BFBC, %s scenarios: %.1f to %.1f s, median nodes %s" % (num(N).replace("{,}", ","), g.seconds.min(), g.seconds.max(), whole(g.nodes.median())))
    ok = d[d.correct]
    print("  largest multiplier in a correct solution: %.2f" % ok.Lmax.max())
    M = d[d.method == "valid"].note.str.extract(r"M=([0-9.e+]+)")[0].astype(float)
    print("  bounds proved in advance: M from %.1f to %.1f" % (M.min(), M.max()))
    v = d[d.method == "valid"]
    print("  with these bounds, Gurobi solves %d of %d instances at the root node with 529 scenarios, %d of %d with 5,489" % tuple(f(v[v.N == N]) for N in (529, 5489) for f in (lambda g: (g.nodes <= 1).sum(), len)))
    print("  incorrect results reported as optimal: %d" % int((d.optimal & ~d.correct).sum()))
    print("  speed check: %.2f to %.2f s" % (d.speed_check.min(), d.speed_check.max()))
    small(folder)
    return None  # the rows of Class C in the layout of the paper are printed by the command table5


def small(folder):
    """the 30 small instances: every method against the enumerated optimum of hardening.py"""
    from common import read

    try:
        d = timing.load(folder, "CS")
    except SystemExit:
        return print("\n  No runs on the small instances yet (part CS).")
    e = read(RECORDED, "hardening.csv").rename(columns={"scenarios": "N"})
    e["I"] = e.Ih + e.Ig
    d = d.merge(e[["I", "N", "S", "seed", "optimal_cost"]], on=["I", "N", "S", "seed"])
    tol = timing.VALUE_TOL * d.optimal_cost.abs()
    d["value_bad"] = (d.reported - d.optimal_cost).abs() > tol
    d["below"] = d.reported < d.optimal_cost - tol
    d["set_bad"] = (d.true_value - d.optimal_cost) > timing.COST_TOL * d.optimal_cost.abs()
    print("\n  The %d small instances, against the enumerated optimum:" % d.groupby(["I", "N", "S", "seed"]).ngroups)
    print("  method   runs  reported optimal  incorrect value  of these below the optimum  suboptimal decision  largest error of the value")
    for m in METHODS[:5] + ["M=1e6", "M=1e6 IF", "ind", "direct"]:
        g = d[d.method == m]
        if not len(g):
            continue
        err = ((g.reported - g.optimal_cost).abs() / g.optimal_cost.abs()).max()
        print("  %-8s %4d %17d %16d %27d %20d %26.2f%%" % (m, len(g), g.optimal.sum(), g.value_bad.sum(), g.below.sum(), g.set_bad.sum(), 100 * err))


def check_new():
    return timing.check_new("CS", "C")
