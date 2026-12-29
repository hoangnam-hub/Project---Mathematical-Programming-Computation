"""Sections 4.2 and 4.5, the second application (Class C, network hardening): agreement with complete enumeration, and the effect of
a bound on the multipliers.

For every small instance all decisions are enumerated. F(y) is the true cost. F_M(y) is the cost that the standard formulation
with the bound M assigns to y; it is computed from the inner problem itself (the probabilities may violate a condition at the
price M per unit), without a mixed-integer solver, and then compared with what a mixed-integer solver (HiGHS) reports for
the standard formulation with the same bound. M bounds the multipliers in the units of class_c_standard_formulation.py: costs in
thousands, every condition divided by the failure probability of its line. The smallest sufficient bound is also given in
natural units (cost per unit of failure probability), as a fraction of the largest scenario cost (all loads shed)."""

import itertools

import highspy
import numpy as np

import class_b_solver as method_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists
from common import RECORDED, compare, parallel, read, write, ystr

TITLE = "Section 4.2: network hardening, small instances"
RUNTIME = "8 minutes"
FILE = "hardening.csv"
INF = highspy.kHighsInf
H = usual_c.H  # costs of the standard formulation are in units of H = 1000
LABEL = lambda b: "b%03d" % round(100 * b)


class Inner:
    """max sum_n p_n h_n - sum_k c_k s_k  s.t.  sum p = 1,  R p - s <= u(y),  p, s >= 0;  with s = 0 this is the worst case"""

    def __init__(s, pr):
        s.pr, s.m, s.N = pr, len(pr.u0), pr.N
        s.i = lambda x: np.asarray(x, np.int32)
        h = s.h = highspy.Highs()
        for k, v in dict(output_flag=False, threads=1, solver="simplex").items():
            h.setOptionValue(k, v)
        import scipy.sparse as sp

        A = sp.csr_matrix(np.vstack([np.r_[np.ones(s.N), np.zeros(s.m)], np.c_[pr.R, -np.eye(s.m)]]))
        h.addVars(s.N + s.m, np.zeros(s.N + s.m), np.full(s.N + s.m, INF))
        h.addRows(s.m + 1, np.r_[1.0, np.full(s.m, -INF)], np.r_[1.0, pr.u0], A.nnz, s.i(A.indptr[:-1]), s.i(A.indices), A.data)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    def value(s, y, hv, price=None):
        h, N, m = s.h, s.N, s.m
        h.changeColsCost(N, s.i(np.arange(N)), hv)
        h.changeRowsBounds(m, s.i(1 + np.arange(m)), np.full(m, -INF), s.pr.u0 + s.pr.U @ y)
        if price is None:
            h.changeColsBounds(m, s.i(N + np.arange(m)), np.zeros(m), np.zeros(m))
        else:
            h.changeColsBounds(m, s.i(N + np.arange(m)), np.zeros(m), np.full(m, INF))
            h.changeColsCost(m, s.i(N + np.arange(m)), -price)
        h.run()
        assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        return h.getInfo().objective_function_value


def smallest_bound(pr, y, value, q2):
    """smallest t such that the dual of the worst case at y has an optimal solution with L_k <= t q2_k for all k"""
    import class_b_model as bm

    hv, m = pr.h(y)[0], len(pr.u0)
    # columns th, L (m), t;  rows: th + R_n'L >= h_n;  th + u(y)'L <= value;  L_k - q_k t <= 0
    A = np.vstack(
        [
            np.c_[np.ones(pr.N), pr.R.T, np.zeros(pr.N)],
            np.r_[1.0, pr.u0 + pr.U @ y, 0.0][None],
            np.c_[np.zeros(m), np.eye(m), -q2],
        ]
    )
    lo = np.r_[hv, -bm.INF, np.full(m, -bm.INF)]
    up = np.r_[np.full(pr.N, bm.INF), value + 1e-7 * max(1.0, abs(value)), np.zeros(m)]
    v, _ = bm.lp(np.r_[np.zeros(m + 1), 1.0], A, lo, up, np.r_[-bm.INF, np.zeros(m + 1)], np.full(m + 2, bm.INF))
    return v


def one(job):
    Ih, Ig, K, seed, S = job
    pr = ins.class_c(Ih, Ig, K, seed, S)
    data = ins.read(ins.path_c(Ih, Ig, seed))
    q2 = np.tile(data["failure_probability"], 2)  # a condition was divided by the failure probability of its line
    W = float((data["weight"] * data["load"]).sum())  # the largest scenario cost: all loads are shed
    inner = Inner(pr)
    Y = np.array(list(itertools.product([0.0, 1.0], repeat=pr.I)))
    Hs = [pr.h(y)[0] for y in Y]
    F = np.array([inner.value(y, hv) + pr.f @ y for y, hv in zip(Y, Hs)])
    o = int(np.argmin(F))
    row = dict(
        Ih=Ih,
        Ig=Ig,
        K=K,
        seed=seed,
        S=S,
        scenarios=pr.N,
        decisions=len(Y),
        optimal_cost=F[o],
        optimal_y=ystr(Y[o]),
        hardened=int(Y[o][:Ih].sum()),
        generators=int(Y[o][Ih:].sum()),
        second_best_cost=np.partition(F, 1)[1],
        largest_scenario_cost=W,
        smallest_bound=smallest_bound(pr, Y[o], F[o] - pr.f @ Y[o], np.full(len(q2), H)),
        smallest_bound_natural=smallest_bound(pr, Y[o], F[o] - pr.f @ Y[o], q2),
    )
    order = np.argsort(F)
    for b in lists.HARDENING_BOUNDS:
        best, arg = np.inf, None
        for k in order:  # F_M >= F, so the search can stop when F(y) reaches the best value found
            if F[k] >= best:
                break
            v = inner.value(Y[k], Hs[k], np.full(len(q2), b * H)) + pr.f @ Y[k]
            if v < best - 1e-9:
                best, arg = v, int(k)
        u = usual_c.solve(pr, b, "highs", 600.0)
        row.update({"reported_" + LABEL(b): best, "true_" + LABEL(b): F[arg], "y_" + LABEL(b): ystr(Y[arg])})
        row.update({"mip_status_" + LABEL(b): u["status"], "mip_" + LABEL(b): u["val"], "mip_true_" + LABEL(b): np.nan if u["y"] is None else pr.F(u["y"])})
    pr.cache = {}
    r = method_b.solve(pr, "highs", 600.0)
    row.update(status=r["status"], cost=r["obj"], y=ystr(r["y"]), nodes=r["nodes"])
    u = usual_c.solve(pr, 10.0, "highs", 600.0)
    row.update(usual_status=u["status"], usual_cost=u["val"])
    return row


def run(folder, workers):
    write(folder, FILE, parallel(one, lists.HARDENING_SMALL, workers, "instances"), ["Ih", "S", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    tol = 1e-6 * d.optimal_cost.abs()
    ok = (d.status == "optimal") & ((d.cost - d.optimal_cost).abs() <= tol)
    print("%d instances with %d to %d decisions and %d scenarios." % (len(d), d.decisions.min(), d.decisions.max(), d.scenarios.max()))
    print("BFBC returns the enumerated optimum on %d of %d; nodes: median %d, largest %d." % (ok.sum(), len(d), d.nodes.median(), d.nodes.max()))
    u = (d.usual_status == "optimal") & ((d.usual_cost - d.optimal_cost).abs() <= 1e-5 * d.optimal_cost.abs())
    print("The standard formulation with a bound of 10 in scaled units (HiGHS) returns it on %d of %d." % (u.sum(), len(d)))
    print("Optimal decisions harden %d to %d lines and place %d to %d generators." % (d.hardened.min(), d.hardened.max(), d.generators.min(), d.generators.max()))
    r = d.smallest_bound
    print("Smallest sufficient bound M: %.3f to %.3f, median %.3f." % (r.min(), r.max(), r.median()))
    r = d.smallest_bound_natural / d.largest_scenario_cost
    print("In natural units, as a fraction of the largest scenario cost: %.2f to %.2f, median %.2f." % (r.min(), r.max(), r.median()))
    r = (d.second_best_cost - d.optimal_cost) / d.optimal_cost.abs()
    print("The second-best decision costs %.2f%% to %.1f%% more than the best (median %.2f%%)." % (100 * r.min(), 100 * r.max(), 100 * r.median()))
    print("\n  bound M  incorrect value  median error  suboptimal decision  of these: reported = true cost  median excess cost  HiGHS agrees")
    rows = []
    for b in lists.HARDENING_BOUNDS:
        rep, tru = d["reported_" + LABEL(b)], d["true_" + LABEL(b)]
        vw = (rep - d.optimal_cost).abs() > tol
        sw = (tru - d.optimal_cost) > tol
        silent = sw & ((rep - tru).abs() <= 1e-6 * tru.abs())
        ex = ((tru - d.optimal_cost) / d.optimal_cost.abs())[sw]
        er = ((rep - d.optimal_cost) / d.optimal_cost.abs())[vw]
        mip = (d["mip_status_" + LABEL(b)] == "optimal") & ((d["mip_" + LABEL(b)] - rep).abs() <= 1e-5 * rep.abs())
        pc = lambda x: "%.1f%%" % (100 * x.median()) if len(x) else "-"
        print("  %7.2f  %15d  %12s  %19d  %30d  %18s  %9d of %d" % (b, vw.sum(), pc(er), sw.sum(), silent.sum(), pc(ex), mip.sum(), len(d)))
        rows.append("%.2f & %d & %s & %d & %d & %s\\\\" % (b, vw.sum(), pc(er).replace("%", "\\%"), sw.sum(), silent.sum(), pc(ex).replace("%", "\\%")))
    return rows


def check_new():
    cols = ["optimal_cost", "smallest_bound", "cost", "status"]
    cols += [p + LABEL(b) for b in lists.HARDENING_BOUNDS for p in ("reported_", "true_")]
    return compare(FILE, ["Ih", "Ig", "K", "seed", "S"], cols, 1e-5)
