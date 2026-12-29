"""Bounds on the multipliers that can be proved in advance, for the standard formulations of Classes B and C.

Let p(y) be a distribution that satisfies every condition at y with a slack of at least t > 0:  R p(y) <= u0 + U y - t.
Weight the constraints L0 + L'R_n >= h_n(y) of the dual at y with p_n(y) and add them up. For every optimal (L0, L) at y
  t sum(L) <= V(y) - sum_n p_n(y) h_n(y).
If a decision of cost Ub is known, only decisions with F(y) <= Ub matter, and for these V(y) <= Ub - f'y. The scenario costs
do not increase in y, so h_n(y) >= h_n(1,...,1). Hence every number M with
  t M >= Ub - f'y - sum_n p_n(y) h_n(1,...,1)      for all y in the unit box
is a valid bound: the standard formulation with this M has the correct optimal value and only optimal decisions as solutions.

by_rule(pr, Ub)  Class B: the smallest such M over all distributions p(y) that are affine in y. With s = p/t and g = 1/t this
                 is one linear program: min z  s.t. (s(y) >= 0, sum s(y) = g, R s(y) <= g (u0 + U y) - 1,
                 z >= g (Ub - f'y) - sum_n s_n(y) h_n(1))  for all y in the box.
by_cost(pr)      Class C: M = max_l q_l * max_n h_n(0), the largest failure probability times the largest cost of a scenario.
                 Every allowed decision has an optimal dual solution within this bound (Lemma S1 of Online Resource 1): a
                 distribution that violates a condition of line l can be repaired by moving mass to scenarios without (or with)
                 this line, and this changes the cost per unit by at most the largest cost of a scenario. The proof needs
                 (1 + eps) sum(q) / K + (1 - eps) max(q) <= 1, which is checked.
Costs and multipliers are in units of 1000, as in the standard formulations. Without a slack there is no bound (nan)."""

import highspy
import numpy as np
import scipy.sparse as sp

H = 1000.0
INF = highspy.kHighsInf


def known_decision(pr):
    """cost and decision found by opening or closing one facility at a time, from "all" and from "none" """
    best, yb = np.inf, None
    for z in (np.ones(pr.I), np.zeros(pr.I)):
        v = pr.F(z)
        if v is not None and v < best:
            best, yb = v, z
    more = yb is not None
    while more:
        more = False
        for i in range(pr.I):
            z = yb.copy()
            z[i] = 1 - z[i]
            v = pr.F(z)
            if v is not None and v < best:
                best, yb, more = v, z, True
    return best, yb


def by_rule(pr, Ub, time_limit=600.0):
    """(M, t); an affine function that is nonnegative on the box is a sum of a_i y_i + b_i (1 - y_i) with a, b >= 0"""
    I, N, m = pr.I, pr.N, len(pr.u0)
    hv, f, Ub = pr.h(np.ones(I))[0] / H, pr.f / H, Ub / H
    # rows of one block: total mass, conditions, cost; columns of one block: scenarios, slacks of the conditions, slack of the cost
    G = sp.vstack(
        [
            sp.hstack([np.ones((1, N)), sp.csr_matrix((1, m + 1))]),
            sp.hstack([sp.csr_matrix(pr.R), sp.eye(m), sp.csr_matrix((m, 1))]),
            sp.hstack([hv[None], sp.csr_matrix((1, m)), -np.ones((1, 1))]),
        ]
    ).tocsr()
    B, D = m + 2, sp.block_diag([G] * I)
    # block 0: constant terms (the features 1 - y_i); block i: slopes in y_i
    A = sp.vstack([sp.hstack([sp.csr_matrix((B, D.shape[1])), sp.hstack([G] * I)]), sp.hstack([D, -D])])
    g = np.r_[-1.0, -pr.u0, -Ub, np.vstack([np.zeros(I), -pr.U, f[None]]).T.ravel()]
    z = np.zeros(A.shape[0])
    z[B - 1] = 1.0
    A = sp.hstack([A, sp.csc_matrix(g[:, None]), sp.csc_matrix(z[:, None])]).tocsc()
    rhs = np.zeros(A.shape[0])
    rhs[1 : 1 + m] = -1.0
    n = A.shape[1]
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, time_limit=float(time_limit)).items():
        h.setOptionValue(k, v)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, A.shape[0]
    lp.col_cost_ = np.r_[np.zeros(n - 1), 1.0]
    lp.col_lower_ = np.r_[np.zeros(n - 1), -INF]
    lp.col_upper_ = np.full(n, INF)
    lp.row_lower_ = lp.row_upper_ = rhs
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    h.passModel(lp)
    h.run()
    s = h.getModelStatus()
    if s == highspy.HighsModelStatus.kInfeasible:
        return np.nan, 0.0
    assert s == highspy.HighsModelStatus.kOptimal, h.modelStatusToString(s)
    # rounded up, to stay on the safe side of the tolerances of the linear program
    return 1.001 * h.getInfo().objective_function_value, 1.0 / h.getSolution().col_value[n - 2]


def by_cost(pr):
    """smallest bound for Class C that is proved in the paper (Lemma S1 of Online Resource 1)"""
    assert (1 + pr.eps) * pr.q.sum() / pr.K + (1 - pr.eps) * pr.q.max() <= 1 and pr.pieces.min() >= 0
    return pr.q.max() * pr.h(np.zeros(pr.I))[0].max() / H
