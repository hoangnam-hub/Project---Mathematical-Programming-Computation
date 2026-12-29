"""Class B (one scenario distribution shared by all sites): instances and the evaluation of a decision.

  min_y  f'y + max { sum_n p_n h_n(y) : p in P(y) },   h_n(y) = sum_j [ service cost of demand xi[j,n] at site j - r xi[j,n] ]
  P(y):  p >= 0, sum p = 1; for every site j the mean demand lies within a factor 1 -+ em of mu_j(y), and the second
         moment between sl and su times S_j(y), with mu_j(y) = mubar_j t_j(y), S_j(y) = 2 mubar_j^2 t_j(y),
         t_j(y) = 1 + sum_i lam[j,i] y_i.
The conditions are stored as  R p <= u0 + U y, each divided by its base value.

Shared(data, S, ...)  .F(y) cost of a decision, or None if its ambiguity set is empty ("forbidden");  .h(y) scenario costs
enum(problem)         complete enumeration: smallest cost and number of forbidden decisions"""

import itertools

import highspy
import numpy as np
import scipy.sparse as sp

INF = highspy.kHighsInf


def lp(c, A, rl, ru, lb, ub, maximize=False, ipm=False):
    """solves one linear program with HiGHS; returns (value, solution), or (None, None) if it has no optimal solution"""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    if ipm:
        h.setOptionValue("solver", "ipm")
    A = sp.csc_matrix(A)
    m = highspy.HighsLp()
    m.num_col_ = A.shape[1]
    m.num_row_ = A.shape[0]
    m.col_cost_ = np.asarray(c, float)
    m.col_lower_ = lb
    m.col_upper_ = ub
    m.row_lower_ = rl
    m.row_upper_ = ru
    m.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    m.a_matrix_.start_ = A.indptr
    m.a_matrix_.index_ = A.indices
    m.a_matrix_.value_ = A.data
    if maximize:
        m.sense_ = highspy.ObjSense.kMaximize
    h.passModel(m)
    h.run()
    ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return (h.getInfo().objective_function_value, np.array(h.getSolution().col_value)) if ok else (None, None)


class Shared:
    def __init__(s, data, S, em=0.1, sl=0.8, su=1.2, p=225.0, r=150.0):
        fac, cus = data.get("facilities"), data.get("sites")
        s.p, s.r = p, r
        s.I, s.J = len(data["fixed_cost"]), len(data["base_demand"])
        s.N = data["scenarios"].shape[1]
        s.c = data["unit_cost"] if "unit_cost" in data else np.sqrt(((cus[:, None] - fac[None]) ** 2).sum(2))
        s.f = data["fixed_cost"]
        s.C = data["capacity"]
        mb = s.mb = data["base_demand"]
        w = np.exp(-s.c / 25)
        s.lam = S * w / w.sum(1, keepdims=True)
        s.xi = data["scenarios"]
        s.ord = np.argsort(s.c, 1)
        sec = 2 * mb**2
        # rows R p <= u0 + U y
        s.R = np.vstack([s.xi, -s.xi, s.xi**2, -s.xi**2])
        b = np.concatenate([(1 + em) * mb, -(1 - em) * mb, su * sec, -sl * sec])
        sc = np.concatenate([mb, mb, sec, sec])
        s.R = s.R / sc[:, None]
        b = b / sc
        s.u0 = b
        s.U = b[:, None] * np.tile(s.lam, (4, 1))
        s.cache = {}

    def h(s, y):
        """h_w(y) and subgradient, shape (N),(N,I)"""
        a = np.zeros(s.N)
        g = np.zeros((s.N, s.I))
        for j in range(s.J):
            o = s.ord[j]
            cap = s.C[o] * y[o]
            cum = np.concatenate([[0], np.cumsum(cap)])
            d = s.xi[j]
            cs = np.append(s.c[j, o], s.p)
            k = np.minimum(np.searchsorted(cum[1:], d - 1e-12), s.I)
            mc = cs[k]
            G = s.C * np.minimum(0, s.c[j][None] - mc[:, None])
            a += mc * d - s.r * d
            g += G
        return a + g @ y, g

    def V(s, y):
        """worst-case second-stage cost at y (None if the ambiguity set is empty)"""
        k = tuple(np.round(y))
        if k not in s.cache:
            hv, _ = s.h(np.array(k))
            A = np.vstack([np.ones(s.N), s.R])
            up = np.concatenate([[1], s.u0 + s.U @ np.array(k)])
            v, p = lp(
                hv, A, np.concatenate([[1], np.full(len(s.u0), -INF)]), up, np.zeros(s.N), np.full(s.N, INF), True
            )
            s.cache[k] = v
        return s.cache[k]

    def F(s, y):
        """total cost of the decision y (None if it is forbidden)"""
        v = s.V(y)
        return None if v is None else v + s.f @ np.round(y)


def enum(pr):
    """smallest cost over all allowed decisions (inf if there is none) and the number of forbidden decisions"""
    out = [pr.F(np.array(z, float)) for z in itertools.product([0, 1], repeat=pr.I)]
    e = [v for v in out if v is not None]
    return min(e, default=np.inf), len(out) - len(e)
