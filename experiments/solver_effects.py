"""Section 4.3 with Gurobi: does the predicted threshold appear in its search, and do its cuts repair the relaxation?

Part TH of timing.py: the 80 runs of Figure 2 (16 strengths S, 5 instances) with several valid bounds and with our
method: number of nodes, and errors through the tolerances of the solver. Parts RA, RB, RC: the 36 instances of Figure 2(a), stopped after the root node, so that the bound includes Gurobi's
presolve and cuts. The same question for the open-source solver HiGHS is answered by the command figure2."""

import timing
from common import RECORDED, read

TITLE = "Section 4.3: threshold and root bound with Gurobi"
RUNTIME = "30 minutes, needs Gurobi"


def run(folder, workers=1):
    timing.run(folder, ["TH", "TO", "RC"])


def show(folder=RECORDED):
    try:
        d = timing.load(folder, "TH")
        print("Median number of nodes on five instances; the predicted threshold is S = 6/13 = 0.46154")
        t = d.pivot_table(index="S", columns="method", values="nodes", aggfunc="median")
        name = "Gurobi" if (d.solver == "gurobi").any() else "HiGHS"
        t = t[[c for c in ("ours", "valid", "M=1e4") if c in t]]
        t.columns = [{"M=1e4": name + ", M=10^4", "valid": name + ", proved bound", "ours": "BFBC"}[c] for c in t.columns]
        print(t.round(0).astype(int).to_string())
        print("\nErrors through the tolerances of the solver (every bound here is valid, so the exact optimum of each model is the same):")
        print("  method    runs  reported optimal  incorrect value  median / largest error  suboptimal decision  median / largest extra cost  shown by re-evaluation")
        for m in ["valid", "M=100", "M=1e3", "M=1e4", "M=1e4 IF", "ours"]:
            g = d[d.method == m]
            if not len(g):
                continue
            e, x = 100 * ((g.reported - g.best) / g.best.abs()).abs(), 100 * (g.true_value - g.best) / g.best.abs()
            bad, sub = ~g.value_ok, ~g.set_ok
            shown = (sub & ((g.reported - g.true_value).abs() > timing.VALUE_TOL * g.true_value.abs())).sum()
            pair = lambda v, w: "%.2f%% / %.2f%%" % (v[w].median(), v[w].max()) if w.any() else "-"  # noqa: E731
            print("  %-8s %5d %17d %16d %23s %20d %28s %23s" % (m, len(g), g.optimal.sum(), bad.sum(), pair(e, bad), sub.sum(), pair(x, sub), "%d of %d" % (shown, sub.sum())))
        products(folder, d)
    except SystemExit:
        print("No runs of the threshold with Gurobi are recorded yet (part TH of the timing runs).")
    r = read(RECORDED, "root_gap.csv")
    for kind in "ABC":
        try:
            d = timing.load(folder, "R" + kind)
        except SystemExit:
            print("No root bounds of Gurobi are recorded yet for Class %s (part RC of the timing runs)." % kind)
            continue
        g = d.merge(r[r.kind == kind][["I", "N", "S", "seed", "optimal_cost", "ours", "gap_x1", "gap_proved"]], on=["I", "N", "S", "seed"])
        g["gap"] = (g.optimal_cost - g["bound"]) / g.optimal_cost.abs()
        a, b = g[g.method == "root M*"], g[g.method == "root proved"]
        text = "Class %s, %d instances, median root gap: linear relaxation with M* %.1f%%, after Gurobi's cuts %.1f%%; ours %.1f%% (smaller on %d)"
        print(text % (kind, len(a), 100 * a.gap_x1.median(), 100 * a.gap.median(), 100 * a.ours.median(), (a.ours < a.gap).sum()))
        if len(b):
            print("   with the proved bound: %.0f%%, after Gurobi's cuts %.0f%%; ours is smaller on %d" % (100 * b.gap_proved.median(), 100 * b.gap.median(), (b.ours < b.gap).sum()))


def products(folder, d):
    """the errors of Gurobi, ordered by M times the integrality tolerance"""
    import pandas as pd

    try:
        d = pd.concat([d, timing.load(folder, "TO")])
    except SystemExit:
        pass
    pairs = {"valid": None, "M=100": (1e2, 1e-5), "M=1e3": (1e3, 1e-5), "M=1e4": (1e4, 1e-5), **timing.TOLERANCES}
    best = d[d.method == "valid"].set_index(["S", "seed"]).best
    d = d.join(best.rename("optimum"), on=["S", "seed"])
    print("\nThe same errors, ordered by the product of M and the integrality tolerance of Gurobi:")
    print("  M       tolerance  product  runs  incorrect value  median / largest error  suboptimal decision  largest extra cost  shown by re-evaluation")
    total = shown = 0
    for m, (M, tol) in sorted(((k, v) for k, v in pairs.items() if v), key=lambda t: (t[1][0] * t[1][1], t[1][0])):
        g = d[d.method == m]
        if len(g):
            e = 100 * (g.reported - g.optimum).abs() / g.optimum.abs()
            sub = g.true_value - g.optimum > timing.COST_TOL * g.optimum.abs()
            seen = sub & ((g.reported - g.true_value).abs() > timing.VALUE_TOL * g.true_value.abs())
            extra = 100 * ((g.true_value - g.optimum) / g.optimum.abs()).max()
            total, shown = total + sub.sum(), shown + seen.sum()
            row = (M, tol, M * tol, len(g), (e > 100 * timing.VALUE_TOL).sum(), "%.3f%% / %.2f%%" % (e.median(), e.max()), sub.sum(), "%.1f%%" % extra, "%d of %d" % (seen.sum(), sub.sum()))
            print("  %-7.0e %-9.0e  %-7.0e %5d %16d %22s %20d %19s %23s" % row)
    print("  All pairs together: a second evaluation of the returned decision exposes %d of %d suboptimal results." % (shown, total))


def check_new():
    return timing.check_new("TH", "TO")
