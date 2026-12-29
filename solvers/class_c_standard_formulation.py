"""Class C (network hardening): the standard formulation with a bound M or with indicator constraints, for comparison.

  min f'y + th + u0'L + sum over the pairs (i,k) with U_ki != 0 of U_ki w_ik
  s.t. th + R_n'L >= sum of eta_e over the islands e of scenario n             for every scenario n
       eta_e >= pieces[e,j] - wgt[e,j] (capacity of the generators placed in island e)      for every piece j of island e
       w_ik = y_i L_k, linearized with a bound M (McCormick) or, with M = "ind", by Gurobi indicator constraints
       y binary, L >= 0.
Only the products that the objective needs are created: two for every candidate line. Costs and multipliers are in units of
1000, and every condition is divided by its base value, as for Class B."""

import numpy as np
import scipy.sparse as sp

import class_b_standard_formulation as ub_

H = ub_.H


def build(pr, M, mccormick=True):
    """columns: y (I), th, L (m), w (one per product), eta (one per island). returns c,A,lo,up,lb,ub,(oL,oW,m,products)"""
    I, N, m, E = pr.I, pr.N, len(pr.u0), len(pr.islands)
    k_, i_ = np.nonzero(pr.U)
    P = len(k_)
    oT, oL = I, I + 1
    oW = oL + m
    oE = oW + P
    nv = oE + E
    INF = np.inf
    rows, lo, up = [], [], []
    # scenarios
    rows.append(sp.hstack([sp.csr_matrix((N, I)), sp.csr_matrix(np.ones((N, 1))), sp.csr_matrix(pr.R.T), sp.csr_matrix((N, P)), -pr.member]))
    lo.append(np.zeros(N))
    up.append(np.full(N, INF))
    # pieces of the islands that contain a candidate generator
    r, cy, vy, ce, rhs = [], [], [], [], []
    lb = np.zeros(nv)
    for e in range(E):
        g = np.nonzero(pr.inc[e])[0]
        if len(g) == 0:
            lb[oE + e] = pr.pieces[e, 0] / H
            continue
        for j in range(len(pr.islands[e])):
            n = len(rhs)
            rhs.append(pr.pieces[e, j] / H)
            ce.append(oE + e)
            r += [n] * len(g)
            cy += (pr.Ih + g).tolist()
            vy += (pr.wgt[e, j] * pr.inc[e, g] / H).tolist()
    n = len(rhs)
    rows.append(sp.csr_matrix((np.r_[vy, np.ones(n)], (np.r_[r, np.arange(n)].astype(int), np.r_[cy, ce].astype(int))), (n, nv)))
    lo.append(np.array(rhs))
    up.append(np.full(n, INF))
    # products w = y_i L_k
    q = np.arange(P)
    S = lambda col, v=1.0: sp.csr_matrix((np.full(P, float(v)), (q, col)), (P, nv))
    rows.append(S(oW + q) - S(oL + k_))
    lo.append(np.full(P, -INF))
    up.append(np.zeros(P))
    if mccormick:
        rows += [S(oW + q) - S(i_, M), S(oW + q) - S(oL + k_) - S(i_, M)]
        lo += [np.full(P, -INF), np.full(P, -float(M))]
        up += [np.zeros(P), np.full(P, INF)]
    A = sp.vstack(rows).tocsr()
    c = np.zeros(nv)
    c[:I] = pr.f / H
    c[oT] = 1
    c[oL:oW] = pr.u0
    c[oW:oE] = pr.U[k_, i_]
    lb[oT] = -INF
    ub = np.full(nv, INF)
    ub[:I] = 1
    if mccormick:
        ub[oL:oE] = M
    products = [(int(i), int(oL + k), int(oW + p)) for p, (i, k) in enumerate(zip(i_, k_))]
    return c, A, np.concatenate(lo), np.concatenate(up), lb, ub, (oL, oW, m, products)


def solve(pr, M, solver="highs", tl=600.0, threads=4, params=None):
    """solves the formulation with Gurobi or HiGHS; M is a number, 'ind', or 'direct'"""
    return ub_.solve(pr, M, solver, tl, threads, builder=build, params=params)
