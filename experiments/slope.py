"""Theorem 1 (ii): the slope with which the standard relaxation falls, computed in advance and measured.

By the proof of Theorem 1, the value LB_M of the standard relaxation at a node lies within a constant of -delta * M, where
-delta is the optimal value of a linear program WITHOUT M (the normalized program of Step 2 of the proof):

    minimize    theta + beta0'L + sum_i beta_i'w_i
    subject to  theta + psi_n'L >= 0 for all scenarios n,   0 <= L <= 1,   0 <= y <= 1,
                0 <= w_i <= L,   w_i <= y_i,   w_i >= L - (1 - y_i)                      (the products with M = 1).

delta = 0 exactly if the ambiguity sets of all decisions have a common member. This script computes delta at the root node
and compares it with the measured fall of the raw linear relaxation per unit of M between the bounds M = 1e5 and M = 1e6.
"Raw" means: the linear program itself, without the presolve and the cuts of a solver. The number of nodes of a solver is a
different matter and is not predicted by the theorem.
Costs are in units of 1000, as in the linear programs of the standard formulation."""

import numpy as np
import scipy.sparse as sp

import class_b_model as bm
import class_b_standard_formulation as usual_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists
from common import RECORDED, compare, parallel, read, write

TITLE = "Theorem 1: predicted and measured slope of the standard relaxation"
RUNTIME = "1 minute"
FILE = "slope.csv"
BOUNDS = (1e5, 1e6)


def delta(pr):
    """slope of Theorem 1 (ii) at the root node: minus the value of the normalized linear program"""
    I, N, m = pr.I, pr.N, len(pr.u0)
    oT, oL, oW = I, I + 1, I + 1 + m
    nv = oW + I * m
    q = np.arange(I * m)
    i, k = q // m, q % m
    one = lambda col, v=1.0: sp.csr_matrix((np.full(I * m, float(v)), (q, col)), (I * m, nv))
    rows = [sp.hstack([sp.csr_matrix((N, I)), sp.csr_matrix(np.ones((N, 1))), sp.csr_matrix(pr.R.T), sp.csr_matrix((N, I * m))])]
    lo, up = [np.zeros(N)], [np.full(N, np.inf)]
    for A, l, u in ((one(oW + q) - one(oL + k), -np.inf, 0.0), (one(oW + q) - one(i), -np.inf, 0.0), (one(oW + q) - one(oL + k) - one(i), -1.0, np.inf)):
        rows.append(A), lo.append(np.full(I * m, l)), up.append(np.full(I * m, u))
    c = np.zeros(nv)
    c[oT] = 1
    c[oL:oW] = pr.u0
    c[oW:] = pr.U.T.ravel()
    lb, ub = np.zeros(nv), np.ones(nv)
    lb[oT], ub[oT] = -np.inf, np.inf
    v = bm.lp(c, sp.vstack(rows).tocsr(), np.concatenate(lo), np.concatenate(up), lb, ub)[0]
    return max(0.0, -v)


def one(job):
    kind, args = job[0], job[1:]
    pr = ins.class_b(*args) if kind == "B" else ins.class_c(*args)
    build = usual_b.build if kind == "B" else usual_c.build
    value = [bm.lp(*build(pr, M, True)[:6])[0] for M in BOUNDS]  # the standard relaxation at the root, in units of 1000
    return dict(kind=kind, I=pr.I, N=pr.N, S=args[4], seed=args[3], delta=delta(pr), measured=(value[0] - value[1]) / (BOUNDS[1] - BOUNDS[0]))


def jobs():
    b = [("B",) + j for j in lists.MEASURED_B if j not in lists.FORBIDDEN]
    c = [("C",) + j for j in lists.TIMING_C if j[2] == 2]
    return b + c + [("C",) + j for j in lists.THRESHOLD if ("C",) + j not in c]


def run(folder, workers):
    write(folder, FILE, parallel(one, jobs(), workers, "instances"), ["kind", "I", "N", "S", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    g = d[(d.kind == "B") | (d.S.isin([0.5, 0.9]) & (d.seed <= 3))]  # Figure 2(a): Class B, and Class C for S = 0.5 and 0.9
    w = d[(d.kind == "C") & d.S.isin(lists.THRESHOLD_S)]
    print("delta: minus the value of the normalized linear program of Theorem 1, which contains no M (computed in advance).")
    print("measured: fall of the raw linear relaxation per unit of M between M = %.0e and M = %.0e. Costs in units of 1000.\n" % BOUNDS)
    print("The instances of Figure 2(a), Classes B and C (%d instances):" % len(g))
    print("  class   I    S  seed       delta    measured")
    for r in g.sort_values(["kind", "I", "S", "seed"]).itertuples():
        print("  %-5s %3d %4.1f %5d %11.6f %11.6f" % (r.kind, r.I, r.S, r.seed, r.delta, r.measured))
    rel = lambda t: ((t.measured - t.delta).abs() / t.delta.where(t.delta > 1e-9)).max()
    pos = g[g.delta > 1e-9]
    print("  %d of %d instances have no common distribution (delta > 0); largest relative difference of the two slopes: %.1e" % (len(pos), len(g), rel(pos)))
    print("\nThe %d instances of Figure 2(b), (c), Class C; the predicted threshold is S = 6/13 = 0.46154:" % len(w))
    print("       S   delta: smallest  largest   measured: smallest  largest")
    for S, t in w.groupby("S"):
        print("  %6.4f %16.6f %8.6f %19.6f %8.6f" % (S, t.delta.min(), t.delta.max(), t.measured.min(), t.measured.max()))
    below, above = w[w.S <= 0.4615], w[w.S >= 0.4616]
    print("  delta = 0 on %d of the %d instances with S <= 0.4615 and delta > 0 on %d of the %d with S >= 0.4616;" % ((below.delta <= 1e-9).sum(), len(below), (above.delta > 1e-9).sum(), len(above)))
    print("  largest relative difference of the two slopes above the threshold: %.1e; largest measured slope below it: %.1e" % (rel(above), below.measured.abs().max()))


def check_new():
    return compare(FILE, ["kind", "I", "N", "S", "seed"], ["delta", "measured"], 1e-5)
