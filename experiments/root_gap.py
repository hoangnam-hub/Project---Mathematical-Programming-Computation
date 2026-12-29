"""Section 4.3, Figure 2: how strong is the linear relaxation of the standard formulation, as a function of the bound M?

For every instance, M_need is the smallest bound for which the standard formulation is correct (the smallest M for which an optimal
decision keeps its true cost). It is known only after the instance has been solved. The script solves the linear relaxation of
the standard formulation (y continuous, no cuts of a solver) for M = M_need times 1, 3, 10, ..., for the smallest bound that we
can prove in advance, and without a bound, and compares its gap (F* - LB) / |F*| with the gap of the root node of our methods, which contain no M.

The second part varies the strength S of hardening in Class C. The ambiguity sets of all decisions have a common member exactly if
the interval of a hardened line meets that of an unhardened one, (1 + eps)(1 - S) >= 1 - eps, that is, S <= 6/13 for eps = 0.3.
By Theorem 1 the relaxation of the standard formulation is bounded for all M below this value and loses without limit above it."""

import numpy as np

import class_a_model as am
import class_a_solver as method_a
import class_a_standard_formulation as usual_a
import class_b_model as bm
import class_b_solver as method_b
import class_b_standard_formulation as usual_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists
import valid_bound_shared as valid
from common import RECORDED, compare, parallel, read, write

TITLE = "Strength of the linear relaxation as a function of the bound"
RUNTIME = "1 hour"
FILE, FILE_SWITCH = "root_gap.csv", "root_gap_switch.csv"
SWITCH_M = [10.0, 100.0, 1e4]
FACTORS = [1, 3, 10, 30, 100, 1000, 10000]
LABEL = lambda k: "gap_x%d" % k


def relax(c, A, lo, up, lb, ub, bounded=True):
    """value of the linear relaxation; with a bound M it always has an optimal solution, without one it may be unbounded"""
    v, _ = bm.lp(c, A, lo, up, lb, ub, ipm=bounded)
    assert v is not None or not bounded
    return -np.inf if v is None else v


def need_shared(pr, y, V):
    """smallest M such that the dual at y has an optimal solution with all multipliers at most M (units of 1000)"""
    m, hv, V = len(pr.u0), pr.h(y)[0] / 1000.0, V / 1000.0
    A = np.vstack([np.c_[np.ones(pr.N), pr.R.T, np.zeros(pr.N)], np.r_[1.0, pr.u0 + pr.U @ y, 0.0][None], np.c_[np.zeros(m), np.eye(m), -np.ones(m)]])
    lo, up = np.r_[hv, -bm.INF, np.full(m, -bm.INF)], np.r_[np.full(pr.N, bm.INF), V + 1e-9 * max(1.0, abs(V)), np.zeros(m)]
    return bm.lp(np.r_[np.zeros(m + 1), 1.0], A, lo, up, np.r_[-bm.INF, np.zeros(m + 1)], np.full(m + 2, bm.INF))[0]


def one(job):
    kind, args = job[0], job[1:]
    if kind == "A":
        I, seed, S = args
        inst = ins.class_a(I, seed, S)
        info = am.analyse(inst, "in", [])[0]
        need, r = info["M_crit"], method_a.solve(method_a.Prob(inst), time_limit=600)
        best, ours = r["obj"], r["root_bound"]
        assert abs(best - info["F_star"]) <= 1e-6 * abs(best)
        J, N = 2 * I, 100
        proved = max(np.max(b) for b in usual_a.certified_caps(inst, "in")[:2])

        def lb(M):
            cap = np.full(J, M if M else 0.0)
            model, const, _, _ = usual_a.build_model(inst, "in", cap, cap, "mccormick" if M else "indicator")
            c, A, lo, up, l, u, _ = model.arrays()
            return relax(c, A, lo, up, l, u, bool(M)) + const

    else:
        pr = ins.class_b(*args) if kind == "B" else ins.class_c(*args)
        if kind == "B":
            r = method_b.solve(pr, "highs", 900.0)
            assert r["status"] == "optimal"
            best, y = r["obj"], r["y"]
        else:  # the standard formulation with a proved bound finds the optimum of every instance quickly
            q = usual_c.solve(pr, valid.by_cost(pr), "highs", 3000.0)
            assert q["status"] == "optimal"
            best, y = pr.F(q["y"]), q["y"]
            r = method_b.solve(pr, "highs", 60.0)
            assert r["bound"] <= best + 1e-6 * abs(best)
        ours = r["root"]
        need = need_shared(pr, y, best - pr.f @ y)
        I, J, N, S, seed = pr.I, args[1], pr.N, args[4], args[3]
        build = usual_b.build if kind == "B" else usual_c.build
        pr.cache = {}
        proved = valid.by_rule(pr, valid.known_decision(pr)[0])[0] if kind == "B" else valid.by_cost(pr)

        def lb(M):
            c, A, lo, up, l, u = build(pr, M, bool(M))[:6]
            return 1000.0 * relax(c, A, lo, up, l, u, bool(M))

    gap = lambda v: (best - v) / abs(best)
    row = dict(kind=kind, I=I, J=J, N=N, S=S, seed=seed, optimal_cost=best, needed_bound=need, proved_bound=proved, ours=gap(ours))
    for k in FACTORS:
        row[LABEL(k)] = gap(lb(k * need * (1 + 1e-6)))
    row["gap_proved"] = gap(lb(proved))
    row["no_bound"] = gap(lb(None))
    return row


def switch(job):
    """root gaps and search effort on one instance with 32 candidate lines, for one strength S of hardening"""
    Ih, Ig, K, seed, S = job
    pr = ins.class_c(Ih, Ig, K, seed, S)
    r = method_b.solve(pr, "highs", 3000.0)
    assert r["status"] == "optimal"
    best = r["obj"]
    row = dict(seed=seed, S=S, optimal_cost=best, ours=(best - r["root"]) / abs(best), nodes_ours=r["nodes"])
    for M in SWITCH_M + [None]:
        c, A, lo, up, l, u = usual_c.build(pr, M, bool(M))[:6]
        row["M%g" % M if M else "no_bound"] = (best - 1000.0 * relax(c, A, lo, up, l, u, bool(M))) / abs(best)
    row["proved_bound"] = valid.by_cost(pr)
    for name, M in (("proved", row["proved_bound"]), ("M10000", 1e4)):  # the search of a solver: HiGHS, one thread
        q = usual_c.solve(pr, M, "highs", 1800.0, 1)
        row.update({"status_" + name: q["status"], "nodes_" + name: q["nodes"], "reported_" + name: q["val"], "true_" + name: pr.F(q["y"])})
    return row


def jobs():
    a = [("A",) + j for j in lists.MEASURED_A]
    b = [("B",) + j for j in lists.MEASURED_B if j not in lists.FORBIDDEN]
    return a + b + [("C",) + j for j in lists.TIMING_C if j[2] == 2]


def run(folder, workers):
    rows, todo = [], jobs()
    for k in range(0, len(todo), 6):  # written after every six instances
        rows += parallel(one, todo[k : k + 6], workers, "group %d of %d, instances" % (k // 6 + 1, (len(todo) + 5) // 6))
        write(folder, FILE, rows, ["kind", "I", "J", "N", "S", "seed"])
    run_switch(folder, workers)


def run_switch(folder, workers):
    write(folder, FILE_SWITCH, parallel(switch, lists.THRESHOLD, workers, "threshold, runs"), ["S", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    cols = ["ours"] + [LABEL(k) for k in FACTORS] + ["gap_proved", "no_bound"]
    print("Median gap of the linear relaxation at the root, in percent of |F*|; x = multiple of the smallest correct bound")
    t = d.groupby("kind")[cols].median() * 100
    print(t.round(1).to_string())
    for kind, g in d.groupby("kind"):
        better = (g["ours"] < g[LABEL(1)]).sum()
        print(
            "Class %s, %d instances: smallest correct bound %.3g to %.3g; our gap is smaller than that of the standard formulation with this bound on %d;"
            % (kind, len(g), g.needed_bound.min(), g.needed_bound.max(), better)
        )
        print("   without a bound the relaxation is unbounded on %d" % np.isinf(g.no_bound).sum())
        r = g.proved_bound / g.needed_bound
        print("   proved bound / smallest correct bound: %.0f to %.0f, median %.0f" % (r.min(), r.max(), r.median()))
        slope = (g[LABEL(10000)] - g[LABEL(1000)]) / (g[LABEL(1000)] - g[LABEL(100)])
        print("   linear growth in M: ratio of the increments (10000-1000)/(1000-100), exact value 10: %.3f to %.3f" % (slope.min(), slope.max()))
    w = read(folder, FILE_SWITCH)
    cols = ["ours"] + ["M%g" % M for M in SWITCH_M] + ["no_bound"]
    print("\nClass C, 5 instances with 32 candidate lines. A distribution that is consistent with all decisions exists for S <= %.4f." % (6 / 13))
    print("Median root gap in percent:")
    print((100 * w.groupby("S")[cols].median()).round(2).to_string())
    print("Median number of nodes: BFBC; HiGHS on the standard formulation with the bound proved in advance, and with M = 10^4:")
    print(w.groupby("S")[["nodes_ours", "nodes_proved", "nodes_M10000"]].median().astype(int).to_string())
    for name in ("proved", "M10000"):
        t = 1e-5 * w.optimal_cost.abs()
        bad, low = (w["reported_" + name] - w.optimal_cost).abs() > t, w["reported_" + name] < w.optimal_cost - t
        text = "M = 10^4" if name != "proved" else "the proved bound"
        n = (len(w), text, (w["status_" + name] == "optimal").sum(), bad.sum(), low.sum(), ((w["true_" + name] - w.optimal_cost) > t).sum())
        print("%d runs of HiGHS with %s: %d reported optimal, %d with an incorrect value (%d below the optimum), %d with a suboptimal decision" % n)
        if bad.any():
            e, x = 100 * (1 - w["reported_" + name] / w.optimal_cost)[bad], 100 * (w["true_" + name] / w.optimal_cost - 1)
            print("   error of the incorrect values: median %.2f%%, largest %.2f%%; excess cost of the suboptimal decisions: up to %.2f%%" % (e.median(), e.max(), x.max()))


def check_new():
    compare(FILE_SWITCH, ["S", "seed"], ["optimal_cost", "ours", "M10", "M10000", "no_bound", "proved_bound"], 1e-4)
    return compare(FILE, ["kind", "I", "J", "N", "S", "seed"], ["needed_bound", "proved_bound", "ours", LABEL(1), LABEL(100), "gap_proved"], 1e-4)
