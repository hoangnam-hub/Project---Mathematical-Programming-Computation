"""BFBC (bound-free branch-and-cut) for Classes B and C (one shared distribution): Sections 2.4 and 3.1 to 3.3.

The dual of the worst case at y is  min L0 + L'u(y)  s.t.  L0 + L'R_n >= h_n(y) for all scenarios n,  L >= 0.
Each constraint is multiplied by y_i and by 1 - y_i. W_i stands for y_i (L0,L) and Z_i for (1-y_i) (L0,L):
  W_i + Z_i = (L0,L)
  1     : (L0,L).r_n >= a + g'y            (h_n(y) >= a + g'y is a tangent of h_n)
  y_i   : W_i.r_n    >= a y_i + g'Y_i      (Y_ik stands for y_i y_k)
  1-y_i : Z_i.r_n    >= a (1-y_i) + g'(y-Y_i)
  W_i, Z_i >= 0 in the inequality components; W_i = 0 where y_i = 0 is fixed, Z_i = 0 where y_i = 1 is fixed.
No bound on L, W or Z and no penalty is used. The constraints hold in the whole tree. They are generated when violated,
removed from the linear program when inactive for a while, and kept in a pool from which they can return.

FORBIDDEN DECISIONS (empty ambiguity set; Section 3.2). The linear program is bounded on a box exactly when some affine rule
p(y) lies in the ambiguity set on the whole box. If the full box has no rule, there are two ways to go on:
 1. If "open nothing" is forbidden, every allowed decision satisfies s(y) = sum_i y_i - 1 >= 0. The dual constraints are
    then multiplied by s(y) as well (Proposition 4 of the paper):
      X = sum_i W_i - (L0,L),  sigma = s(y),  T = sum_i Y_i - y,   X.r_n >= a sigma + g'T,  0 <= T <= sigma.
    This is used if a rule exists on the decisions that open at least one facility (use_cut=False switches it off).
 2. Otherwise the box is split until each part has a rule, or contains no allowed decision, or cannot be better than the
    best decision found, by the bound  min f'y + sum_n p_n h_n(hi)  over y in the box and p in the ambiguity set of y.

NAMES IN solve(): feature f = 0 (the constant 1), 1..I (y_i), I+1..2I (1-y_i), 2I+1 (s(y)); a pool entry is a feature pf, a
scenario pw and a tangent (pa, pg); inlp marks the entries in the linear program, order their rows; H = 1000 scales costs.

WEAKER VARIANTS FOR COMPARISON (solve(..., relaxation=...); command controls). The heuristics, the tree and the branching rule
stay the same; only the lower bound of a node changes:
  "full"    the method of the paper: the multiplied constraints are separated at every node (default);
  "start"   the multiplied relaxation with its starting constraints only (those that keep it bounded): no separation;
  "simple"  the bound (c) of the list above alone, which is problem (24) of the paper: no multiplied constraints at all.
The paper uses "full" only. The other two show what the separation and the multiplied constraints contribute.

solve(problem, "highs", time_limit)  returns status, obj, y, bound, nodes, lps, times and counters.
The linear programs are solved by HiGHS with one thread. solver="gurobi" is an untuned alternative that the paper does not use.
"""

import heapq
import itertools
import time

import numpy as np
import scipy.sparse as sp

from class_b_rules import RuleCG

INF = np.inf
BAND = {"tight": dict(em=0.1, sl=0.8, su=1.2), "loose": dict(em=0.8, sl=0.1, su=1.9)}


class RuleCut:
    """Is there a rule p_w(y) = c_w + sum_i u_iw y_i + sum_i v_iw (1-y_i) + z_w s(y), all weights >= 0, s(y) = c'y - c0,
    that lies in the ambiguity set for every y of the box with s(y) >= 0?  (Column generation, as RuleCG.feasible.)"""

    def __init__(s, pr, lo, hi, c, c0):
        """rows: (1 + I) blocks of 1 + m equations; columns: slack, artificial, and generated (scenario, feature) columns"""
        import highspy

        s.hp = highspy
        s.pr = pr
        s.R = np.where(hi > lo)[0]
        s.n = n = len(s.R)
        m = len(pr.u0)
        s.N = pr.N
        s.B = B = 1 + m
        s.nf = nf = 2 * n + 2
        s.r = np.vstack([np.ones(s.N), pr.R])
        s.cR = np.asarray(c, float)[s.R]
        s.k0 = float(np.asarray(c, float) @ lo - c0)  # s(y) = k0 + cR'y_R on the box
        rhs = np.zeros((1 + n, B))
        rhs[0] = np.concatenate([[1], pr.u0 + pr.U @ lo])
        rhs[1:, 1:] = pr.U[:, s.R].T
        h = s.h = highspy.Highs()
        KI = highspy.kHighsInf
        for k, v in dict(output_flag=False, threads=1, solver="simplex", simplex_strategy=4, presolve="off").items():
            h.setOptionValue(k, v)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        nr = (1 + n) * B
        s.nr = nr
        h.addRows(nr, rhs.ravel(), rhs.ravel(), 0, np.zeros(nr, np.int32), np.zeros(0, np.int32), np.zeros(0))
        st, ix, vl = [], [], []
        for k in range(1, B):  # slack of moment row k, with the same features: nonnegative wherever s(y) >= 0
            for f in range(nf):
                st.append(len(ix))
                for blk, sg in s._rows(f):
                    ix.append(blk * B + k)
                    vl.append(sg)
        s.ns = len(st)
        h.addCols(
            s.ns,
            np.zeros(s.ns),
            np.zeros(s.ns),
            np.full(s.ns, KI),
            len(ix),
            np.array(st, np.int32),
            np.array(ix, np.int32),
            np.array(vl, float),
        )
        sg = np.where(rhs.ravel() >= 0, 1.0, -1.0)
        h.addCols(
            nr,
            np.full(nr, -1.0),
            np.zeros(nr),
            np.full(nr, KI),
            nr,
            np.arange(nr, dtype=np.int32),
            np.arange(nr, dtype=np.int32),
            sg,
        )  # artificials
        s.cw = np.zeros(0, int)
        s.cf = np.zeros(0, int)
        s.have = np.zeros((s.N, nf), bool)
        s.ok = None

    def _rows(s, f):
        """feature f as a combination of blocks (block 0: constant, block i: coefficient of the i-th free y)"""
        n = s.n
        if f == 0:
            return [(0, 1.0)]
        if f <= n:
            return [(f, 1.0)]
        if f <= 2 * n:
            return [(0, 1.0), (f - n, -1.0)]
        return ([(0, s.k0)] if s.k0 != 0 else []) + [(i + 1, s.cR[i]) for i in range(n) if s.cR[i] != 0]

    def add(s, w, f):
        """adds the columns (scenario w, feature f)"""
        k = ~s.have[w, f]
        w, f = w[k], f[k]
        if not len(w):
            return 0
        st, ix, vl = [], [], []
        p = 0
        base = np.arange(s.B)
        for a, b in zip(w, f):
            st.append(p)
            for blk, sg in s._rows(b):
                ix.append(blk * s.B + base)
                vl.append(sg * s.r[:, a])
                p += s.B
        s.h.addCols(
            len(w),
            np.zeros(len(w)),
            np.zeros(len(w)),
            np.full(len(w), s.hp.kHighsInf),
            p,
            np.array(st, np.int32),
            np.concatenate(ix).astype(np.int32),
            np.concatenate(vl),
        )
        s.have[w, f] = True
        s.cw = np.append(s.cw, w)
        s.cf = np.append(s.cf, f)
        return len(w)

    def feasible(s, maxadd=200):
        """phase 1 with column generation: True if a rule exists"""
        if s.ok is not None:
            return s.ok
        while True:
            s.h.run()
            assert s.h.getModelStatus() == s.hp.HighsModelStatus.kOptimal, s.h.getModelStatus()
            v = s.h.getInfo().objective_function_value
            if v > -1e-8:
                break
            L = np.array(s.h.getSolution().row_dual).reshape(1 + s.n, s.B)
            V = (L @ s.r).T  # N x (1+n)
            d = -np.hstack([V[:, :1], V[:, 1:], V[:, :1] - V[:, 1:], s.k0 * V[:, :1] + (V[:, 1:] @ s.cR)[:, None]])
            d[s.have] = -np.inf
            q = np.argsort(-d, axis=None)[:maxadd]
            w, f = np.unravel_index(q, d.shape)
            k = d[w, f] > 1e-9
            if not s.add(w[k], f[k]):
                break
        s.ok = v > -1e-7
        return s.ok


class HighsLP:
    """linear program with fixed rows first and removable cut rows (>= rhs) after them"""

    def __init__(s, c, lb, ub, threads):
        import highspy

        s.hp = highspy
        h = s.h = highspy.Highs()
        s.I = lambda x: np.asarray(x, np.int32)
        # cost perturbation makes the simplex method stall on these degenerate problems, so it is off
        for k, v in dict(
            output_flag=False,
            threads=1,
            solver="simplex",
            presolve="off",
            dual_simplex_cost_perturbation_multiplier=0.0,
            simplex_iteration_limit=50000,
        ).items():
            h.setOptionValue(k, v)
        n = len(c)
        s.n = n
        h.addVars(n, np.asarray(lb, float), np.asarray(ub, float))
        h.changeColsCost(n, s.I(np.arange(n)), np.asarray(c, float))
        s.nfix = 0

    def _add(s, A, l, u):
        A = sp.csr_matrix(A)
        s.h.addRows(A.shape[0], l, u, A.nnz, s.I(A.indptr[:-1]), s.I(A.indices), A.data)

    def fixed(s, A, l, u):
        """constraints that stay in the program"""
        s._add(A, l, u)
        s.nfix += A.shape[0]

    def cuts(s, A, rhs):
        """generated constraints A x >= rhs"""
        s._add(A, rhs, np.full(len(rhs), INF))

    def bounds(s, idx, l, u):
        s.h.changeColsBounds(len(idx), s.I(idx), l, u)

    def drop(s, k):
        """removes the generated constraints with positions k"""
        b = s.h.getBasis()
        keep = np.ones(s.h.getNumRow(), bool)
        keep[s.nfix + k] = False
        rs = list(b.row_status)
        ok = b.valid
        s.h.deleteRows(len(k), s.I(s.nfix + k))
        if ok:
            nb = s.hp.HighsBasis()
            nb.col_status = list(b.col_status)
            nb.row_status = [r for r, q in zip(rs, keep) if q]
            nb.valid = True
            s.h.setBasis(nb)

    def solve(s, tl):
        """status, optimal value; the solution is kept in x, row and dual"""
        h = s.h
        M = s.hp.HighsModelStatus
        h.setOptionValue("time_limit", h.getRunTime() + max(tl, 0.1))
        h.run()  # HiGHS counts time over all calls
        ms = h.getModelStatus()
        if ms == M.kIterationLimit:
            h.clearSolver()
            h.setOptionValue("solver", "ipm")
            h.run()
            ms = h.getModelStatus()
            h.setOptionValue("solver", "simplex")
        if ms == M.kOptimal:
            so = h.getSolution()
            s.x = np.array(so.col_value)
            s.row = np.array(so.row_value)[s.nfix :]
            s.dual = np.array(so.row_dual)
            return "optimal", h.getInfo().objective_function_value
        return (
            "unbounded"
            if ms in (M.kUnbounded, M.kUnboundedOrInfeasible)
            else "limit" if ms == M.kTimeLimit else "failed:" + str(ms)
        ), None


class GurobiLP:
    def __init__(s, c, lb, ub, threads):
        import gurobipy as gp

        s.gp = gp
        e = s.env = gp.Env(empty=True)
        e.setParam("OutputFlag", 0)
        e.start()
        m = s.m = gp.Model(env=e)
        m.Params.Threads = threads
        m.Params.DualReductions = 0
        m.Params.Method = 1
        s.x_ = m.addMVar(
            len(c),
            lb=np.where(np.isinf(lb), -gp.GRB.INFINITY, lb),
            ub=np.where(np.isinf(ub), gp.GRB.INFINITY, ub),
            obj=c,
        )
        s.con = []
        m.update()

    def fixed(s, A, l, u):
        A = sp.csr_matrix(A)
        eq = l == u
        lo = (~eq) & np.isfinite(l)
        up = (~eq) & np.isfinite(u)
        if eq.any():
            s.m.addMConstr(A[eq], s.x_, "=", l[eq])
        if lo.any():
            s.m.addMConstr(A[lo], s.x_, ">", l[lo])
        if up.any():
            s.m.addMConstr(A[up], s.x_, "<", u[up])

    def cuts(s, A, rhs):
        s.con += s.m.addMConstr(sp.csr_matrix(A), s.x_, ">", rhs).tolist()

    def bounds(s, idx, l, u):
        G = s.gp.GRB.INFINITY
        s.x_[idx].LB = np.where(np.isinf(l), -G, l)
        s.x_[idx].UB = np.where(np.isinf(u), G, u)

    def drop(s, k):
        k = set(k.tolist())
        s.m.remove([q for i, q in enumerate(s.con) if i in k])
        s.con = [q for i, q in enumerate(s.con) if i not in k]

    def solve(s, tl):
        m = s.m
        G = s.gp.GRB
        m.Params.TimeLimit = max(tl, 0.1)
        m.optimize()
        if m.Status == G.OPTIMAL:
            s.x = s.x_.X
            s.row = np.array(m.getAttr("RHS", s.con)) - np.array(m.getAttr("Slack", s.con))
            return "optimal", m.ObjVal
        return (
            "unbounded"
            if m.Status in (G.UNBOUNDED, G.INF_OR_UNBD)
            else "limit" if m.Status == G.TIME_LIMIT else "failed:%d" % m.Status
        ), None


class Allowed:
    """linear programs that say which decisions have a nonempty ambiguity set"""

    def __init__(s, pr):
        import highspy

        s.pr = pr
        m, N = pr.R.shape
        I = pr.I
        s.m, s.N = m, N
        s.M = highspy.HighsModelStatus
        s.i = lambda x: np.asarray(x, np.int32)
        s.hc = {}

        def lp(A, nv, lo, up):
            h = highspy.Highs()
            A = sp.csr_matrix(A)
            for k, v in dict(output_flag=False, threads=1, solver="simplex", presolve="off").items():
                h.setOptionValue(k, v)
            h.addVars(nv, np.zeros(nv), np.full(nv, INF))
            h.addRows(A.shape[0], lo, up, A.nnz, s.i(A.indptr[:-1]), s.i(A.indices), A.data)
            return h

        lo, up = np.r_[1.0, np.full(m, -INF)], np.r_[1.0, pr.u0]
        s.a = lp(np.vstack([np.r_[np.ones(N), 0.0], np.c_[pr.R, -np.ones(m)]]), N + 1, lo, up)
        s.a.changeColsCost(1, s.i([N]), np.ones(1))  # min t: sum p=1, R p - t <= u(y)
        up = up.copy()
        up[1:] += 1e-7
        s.b = lp(np.vstack([np.r_[np.ones(N), np.zeros(I)], np.c_[pr.R, -pr.U]]), N + I, lo, up)
        s.b.changeColsCost(I, s.i(N + np.arange(I)), pr.f)

    def _run(s, h):
        h.run()
        ms = h.getModelStatus()
        if ms not in (s.M.kOptimal, s.M.kInfeasible):
            h.clearSolver()
            h.run()
            ms = h.getModelStatus()
        return ms

    def why_not(s, y):
        """None if y is allowed; otherwise a vector d: y became impossible through the facilities with large |d_i|"""
        s.a.changeRowsBounds(s.m, s.i(1 + np.arange(s.m)), np.full(s.m, -INF), s.pr.u0 + s.pr.U @ y)
        if s._run(s.a) != s.M.kOptimal:
            raise RuntimeError("test of the ambiguity set failed")
        return (
            None
            if s.a.getInfo().objective_function_value <= 1e-7
            else s.pr.U.T @ np.maximum(-np.array(s.a.getSolution().row_dual)[1:], 0)
        )

    def bound(s, lo, hi, with_y=False):
        """INF if no y in the box is allowed (fractional y included); otherwise the bound (c) of the header.
        with_y: also returns the y of the solution"""
        if with_y:
            v = s.bound(lo, hi)
            y = np.clip(np.array(s.b.getSolution().col_value)[s.N :], lo, hi) if -INF < v < INF else (lo + hi) / 2
            return v, y
        h = s.b
        N = s.N
        k = tuple(hi)
        if k not in s.hc:
            s.hc[k] = s.pr.h(hi)[0]
        h.changeColsCost(N, s.i(np.arange(N)), s.hc[k])
        h.changeColsBounds(s.pr.I, s.i(N + np.arange(s.pr.I)), lo, hi)
        ms = s._run(h)
        if ms == s.M.kInfeasible:
            return INF
        if ms != s.M.kOptimal:
            return -INF
        v = h.getInfo().objective_function_value
        return v - 1e-6 * (1 + abs(v))


def solve(
    pr,
    solver="highs",
    tl=600,
    eps=1e-6,
    threads=4,
    maxadd=400,
    rounds=60,
    max_age=8,
    log=False,
    cert=None,
    use_cut=True,
    relaxation="full",
    trace=None,
):
    # cert: pass an empty dict to record, for every discarded node, the multipliers that prove its bound (HiGHS only)
    # trace: pass an empty list to record (seconds, lower bound) whenever a node is taken from the list
    """branch and cut; see the header for the formulation and the names"""
    assert relaxation in ("full", "start", "simple")
    T = time.time()
    left = lambda: tl - (time.time() - T)
    I, N = pr.I, pr.N
    m = len(pr.u0)
    B = 1 + m
    r = np.vstack([np.ones(N), pr.R])
    H = 1000.0
    ub, yb = INF, None
    st = dict(
        lps=0,
        t_lp=0.0,
        t_sep=0.0,
        generated=0,
        dropped=0,
        returned=0,
        peak=0,
        repairs=0,
        splits=0,
        boxes=0,
        empty_boxes=0,
        weak_boxes=0,
    )

    def tryy(z):
        """evaluates the decision nearest to z and keeps it if it is the best so far"""
        nonlocal ub, yb
        z = np.round(z)
        v = pr.F(z)
        if v is not None and v < ub:
            ub, yb = v, z.copy()
            return True

    def ls():
        """local search from the best decision: open or close one facility at a time"""
        imp = yb is not None
        while imp:
            imp = False
            for i in range(I):
                z = yb.copy()
                z[i] = 1 - z[i]
                imp |= bool(tryy(z))

    for z in (np.ones(I), np.zeros(I)):
        tryy(z)
    ls()
    theur = time.time() - T
    z0, z1 = np.zeros(I), np.ones(I)
    R = RuleCG(pr, z0, z1)
    full = R.feasible()
    AL = Allowed(pr) if (not full or relaxation == "simple") else None
    cutc = None
    if not full and use_cut and cert is None and AL.why_not(z0) is not None:  # "open nothing" is forbidden
        R2 = RuleCut(pr, z0, z1, np.ones(I), 1.0)
        if R2.feasible():
            cutc = (np.ones(I), 1.0)
            R = R2
    st["cut"] = int(cutc is not None)
    st["rule_s"] = time.time() - T - theur
    prs = list(itertools.combinations(range(I), 2))
    P = len(prs)
    A1 = np.array([k[0] for k in prs], int)
    A2 = np.array([k[1] for k in prs], int)
    YI = np.zeros((I, I), int)
    YI[A1, A2] = YI[A2, A1] = I + np.arange(P)
    YI[np.arange(I), np.arange(I)] = np.arange(I)
    oL = I + P
    Wc = oL + B + np.arange(I * B).reshape(I, B)
    Zc = Wc + I * B
    nv = oL + B + 2 * I * B
    oX = nv
    oS = oX + B
    oT = oS + 1  # X (B columns), sigma, T (I columns): only with the cut
    if cutc is not None:
        nv = oT + I
    lb = np.zeros(nv)
    ubv = np.full(nv, INF)
    ubv[: I + P] = 1
    lb[oL] = -INF
    lb[Wc[:, 0]] = -INF
    lb[Zc[:, 0]] = -INF
    if cutc is not None:
        lb[oX] = -INF
    c = np.zeros(nv)
    c[:I] = pr.f / H
    c[oL] = 1
    c[oL + 1 : oL + B] = pr.u0
    c[Wc[:, 1:]] = pr.U.T  # multipliers in units of H
    LP = (GurobiLP if solver == "gurobi" else HighsLP)(c, lb, ubv, threads)
    e = np.arange(P)
    o = np.ones(P)
    mk = lambda cols, sg: sp.csr_matrix(
        (np.concatenate(sg), (np.tile(np.arange(len(cols[0])), len(cols)), np.concatenate(cols))), (len(cols[0]), nv)
    )
    if P:
        LP.fixed(mk((I + e, A1), (o, -o)), np.full(P, -INF), np.zeros(P))
        LP.fixed(mk((I + e, A2), (o, -o)), np.full(P, -INF), np.zeros(P))
        LP.fixed(mk((I + e, A1, A2), (o, -o, -o)), np.full(P, -1.0), np.full(P, INF))
    q = np.arange(I * B)
    o = np.ones(I * B)
    LP.fixed(mk((Wc.ravel(), Zc.ravel(), oL + q % B), (o, o, -o)), np.zeros(I * B), np.zeros(I * B))
    if cutc is not None:
        cc, c0 = cutc
        nr = 1 + I + B + I
        A = sp.lil_matrix((nr, nv))
        rl = np.zeros(nr)
        ru = np.zeros(nr)
        A[0, oS] = 1.0
        A[0, :I] = -cc
        rl[0] = ru[0] = -c0  # sigma = c'y - c0  (and sigma >= 0 is the cut)
        for k in range(I):  # T_k = sum_i c_i Y_ik - c0 y_k
            A[1 + k, oT + k] = 1.0
            for i in range(I):
                A[1 + k, YI[i, k]] = A[1 + k, YI[i, k]] - cc[i]
            A[1 + k, k] = A[1 + k, k] + c0
        for b in range(B):  # X_b = sum_i c_i W_ib - c0 Theta_b
            A[1 + I + b, oX + b] = 1.0
            A[1 + I + b, oL + b] = c0
            for i in range(I):
                A[1 + I + b, Wc[i, b]] = -cc[i]
        for k in range(I):
            A[1 + I + B + k, oT + k] = 1.0
            A[1 + I + B + k, oS] = -1.0
            rl[1 + I + B + k] = -INF  # T_k <= sigma
        LP.fixed(sp.csr_matrix(A), rl, ru)
    # pool of generated constraints: feature f (0: 1, i+1: y_i, I+i+1: 1-y_i), scenario w, tangent cut (a,g) of h_w (in units of H)
    pf = np.zeros(0, int)
    pw = np.zeros(0, int)
    pa = np.zeros(0)
    pg = np.zeros((0, I))
    inlp = np.zeros(0, bool)
    age = np.zeros(0, int)
    order = np.zeros(0, int)
    pz = []
    proofs = []
    leaves = []
    blk = np.vstack([oL + np.arange(B), Wc, Zc] + ([oX + np.arange(B)[None]] if cutc is not None else []))
    alli = np.arange(I)
    nf = len(blk)

    def matrix(k):
        """the pool entries k as rows of the linear program"""
        n = len(k)
        f = pf[k]
        rw = r[:, pw[k]].T
        R = [np.repeat(np.arange(n), B)]
        Cc = [blk[f].ravel()]
        Vv = [rw.ravel()]
        rhs = np.zeros(n)
        G = pg[k]
        a = pa[k]
        z = f == 0
        rhs[z] = a[z]
        j = np.where(z)[0]
        R.append(np.repeat(j, I))
        Cc.append(np.tile(alli, len(j)))
        Vv.append(-G[j].ravel())
        j = np.where((f > 0) & (f <= I))[0]
        i = f[j] - 1
        V = -G[j].copy()
        V[np.arange(len(j)), i] -= a[j]
        R.append(np.repeat(j, I))
        Cc.append(YI[i].ravel())
        Vv.append(V.ravel())
        j = np.where((f > I) & (f <= 2 * I))[0]
        i = f[j] - I - 1
        rhs[j] = a[j]
        V = -G[j].copy()
        V[np.arange(len(j)), i] = a[j]
        R.append(np.repeat(j, I))
        Cc.append(np.tile(alli, len(j)))
        Vv.append(V.ravel())
        V = G[j].copy()
        V[np.arange(len(j)), i] = 0
        R.append(np.repeat(j, I))
        Cc.append(YI[i].ravel())
        Vv.append(V.ravel())
        j = np.where(f == 2 * I + 1)[0]  # X.r_w - a*sigma - g'T >= 0
        if len(j):
            R.append(np.repeat(j, I))
            Cc.append(np.tile(oT + alli, len(j)))
            Vv.append(-G[j].ravel())
            R.append(j)
            Cc.append(np.full(len(j), oS))
            Vv.append(-a[j])
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(Cc))), (n, nv)), rhs

    def enter(k):
        """puts the pool entries k into the linear program"""
        nonlocal order
        A, rhs = matrix(k)
        A.eliminate_zeros()
        LP.cuts(A, rhs)
        inlp[k] = True
        age[k] = 0
        order = np.r_[order, k]
        st["peak"] = max(st["peak"], len(order))

    def newrows(f, w, a, g, z=None):
        """adds new constraints to the pool and to the linear program"""
        nonlocal pf, pw, pa, pg, inlp, age
        if cert is not None:
            pz.extend(z)
        n0 = len(pf)
        n = len(f)
        pf = np.r_[pf, f]
        pw = np.r_[pw, w]
        pa = np.r_[pa, a / H]
        pg = np.vstack([pg, g / H])
        inlp = np.r_[inlp, np.zeros(n, bool)]
        age = np.r_[age, np.zeros(n, int)]
        st["generated"] += n
        enter(np.arange(n0, n0 + n))

    # start: the support of one feasible affine rule on the full box makes the linear program bounded
    bases = []

    def start(R, lo, hi):
        """constraints on the support of a rule of the box [lo,hi]. They keep the linear program bounded on that box"""
        fm = np.r_[0, 1 + R.R, I + 1 + R.R, 2 * I + 1]
        fs = fm[R.cf.astype(int)]
        n0 = len(pf)
        st["boxes"] += 1
        for y in (lo if yb is None else np.clip(yb, lo, hi), (lo + hi) / 2):
            a, g = pr.h(y)
            a = a - g @ y
            newrows(fs, R.cw, a[R.cw], g[R.cw], [y] * len(fs))
        bases.append(np.arange(n0, n0 + len(fs)))
        return len(bases) - 1

    root_id = start(R, z0, z1) if (full or cutc is not None) else None
    del R
    if not full:  # a stronger search: also exchange an open for a closed facility
        if yb is None and any(tryy(np.round(v)) for v in np.eye(I)):
            ls()
        imp = yb is not None
        while imp and left() > 0.8 * tl:
            imp = False
            for i, j in itertools.permutations(range(I), 2):
                if yb[i] > 0.5 > yb[j]:
                    z = yb.copy()
                    z[i] = 0
                    z[j] = 1
                    if tryy(z):
                        ls()
                        imp = True
    tstart = time.time() - T
    if not full and cert is not None:
        raise RuntimeError("certificates do not cover instances in which some decisions have an empty ambiguity set")

    def setbox(lo, hi):
        """fixes the bounds of a node: y in [lo,hi], W_i = 0 where y_i = 0, Z_i = 0 where y_i = 1"""
        off = hi < 0.5
        on = lo > 0.5
        LP.bounds(np.arange(I), lo, hi)
        for C, z in ((Wc, off), (Zc, on)):
            l = np.zeros((I, B))
            l[:, 0] = -INF
            u = np.full((I, B), INF)
            l[z] = 0
            u[z] = 0
            LP.bounds(C.ravel(), l.ravel(), u.ravel())

    def purge():
        """removes constraints that have been inactive for max_age linear programs; they stay in the pool"""
        nonlocal order
        k = np.where(age[order] >= max_age)[0]
        if len(k) > max(100, 0.1 * len(order)):
            inlp[order[k]] = False
            LP.drop(k)
            order = np.delete(order, k)
            st["dropped"] += len(k)

    def bound(lo, hi, best, base):
        """lower bound of a node by constraint generation (Lemma 2); returns the bound and the last y"""
        purge()
        setbox(lo, hi)
        val = -INF
        hist = []
        y = lo.copy()
        pid = None
        for it in range(rounds):
            t = time.time()
            ms, v = LP.solve(left())
            st["lps"] += 1
            st["t_lp"] += time.time() - t
            if ms == "unbounded":  # too much was dropped: bring the starting constraints back
                k = base[~inlp[base]]
                st["repairs"] += 1
                if not len(k):
                    if full:
                        raise RuntimeError("linear program unbounded")
                    break  # the box is split further
                enter(k)
                continue
            if ms != "optimal":
                if ms != "limit":
                    st["failed"] = ms
                break  # the last valid bound is kept
            if cert is not None and v * H >= val:
                d = LP.dual[LP.nfix :]
                k = np.where(d > 1e-15)[0]
                proof = (order[k].copy(), d[k].copy(), LP.dual[: 3 * P] * H)
                if pid is None:
                    pid = len(proofs)
                    proofs.append(proof)
                else:
                    proofs[pid] = proof
            val = max(val, v * H)
            x = LP.x
            y = np.clip(x[:I], lo, hi)
            hist.append(val)
            sl = LP.row - lpr_rhs(order)
            tight = sl <= 1e-7
            age[order] = np.where(tight, 0, age[order] + 1)
            if val >= best or left() <= 0 or (len(hist) > 5 and hist[-1] - hist[-5] < 3e-5 * abs(val)):
                break
            if relaxation == "start":  # comparison only: no separation
                break
            t = time.time()
            Y = x[YI]
            lhs = x[blk] @ r
            mass = np.r_[1.0, y, 1 - y]
            pt = np.vstack([y, Y, y - Y])
            tol = 1e-6 * max(1, abs(val) / H)
            if cutc is not None:
                mass = np.r_[mass, x[oS]]
                pt = np.vstack([pt, x[oT : oT + I]])
            out = np.where(~inlp)[0]
            got = np.zeros((nf, N), bool)
            nadd = 0
            if len(out):
                vio = mass[pf[out]] * pa[out] + (pg[out] * pt[pf[out]]).sum(1) - lhs[pf[out], pw[out]]
                k = np.where(vio > tol)[0]
                if len(k):
                    k = out[k[np.argsort(-vio[k])[:maxadd]]]
                    enter(k)
                    st["returned"] += len(k)
                    got[pf[k], pw[k]] = True
                    nadd = len(k)
            F, W, A, G, V, Zs = [], [], [], [], [], []
            for f in range(nf):
                zero = mass[f] < 1e-6
                if nadd >= maxadd or (zero and not 0 < f <= 2 * I):
                    continue
                if zero:  # y_i = 0 or 1-y_i = 0: the right-hand side vanishes, W_i.r_n >= 0 or Z_i.r_n >= 0 can still be violated
                    z = y.copy()
                    z[(f - 1) % I] = float(f <= I)
                else:
                    z = np.clip(pt[f] / mass[f], 0, 1)
                a, g = pr.h(z)
                vio = ((a - g @ z) * mass[f] + g @ pt[f]) / H - lhs[f]
                vio[got[f]] = 0
                k = np.where(vio > tol)[0]
                if len(k) > 60:
                    k = k[np.argsort(-vio[k])[:60]]
                if len(k):
                    F.append(np.full(len(k), f))
                    W.append(k)
                    A.append((a - g @ z)[k])
                    G.append(g[k])
                    V.append(vio[k])
                    Zs += [z] * len(k)
            st["t_sep"] += time.time() - t
            if F:
                F, W, A, V = map(np.concatenate, (F, W, A, V))
                G = np.vstack(G)
                k = np.argsort(-V)[:maxadd]
                newrows(F[k], W[k], A[k], G[k], [Zs[q] for q in k] if cert is not None else None)
            elif not nadd:
                break
        return val, y, pid

    def lpr_rhs(k):
        f = pf[k]
        return np.where((f == 0) | ((f > I) & (f <= 2 * I)), pa[k], 0.0)

    cut = lambda: ub - eps * abs(ub) if ub < INF else INF

    def split(lo, hi, w, v, pid, bid):
        """adds the two children of the box [lo,hi]; branches on the free facility with the largest weight w"""
        nonlocal ct
        i = int(np.argmax(np.where(hi > lo, w, -1)))
        for z in (0.0, 1.0):
            l, u = lo.copy(), hi.copy()
            l[i] = u[i] = z
            ct += 1
            heapq.heappush(heap, (v, ct, l, u, pid, bid))

    heap = [(-INF, 0, np.zeros(I), np.ones(I), None, root_id)]
    ct = nodes = 0
    root = troot = None
    dropped = INF  # smallest bound of a node that was discarded with the relative tolerance eps
    status = "optimal"
    while heap:
        if left() <= 0:
            status = "time_limit"
            break
        b, _, lo, hi, pb, bid = heapq.heappop(heap)
        if trace is not None:
            trace.append((time.time() - T, min(b, dropped, ub)))
        if b >= cut():
            dropped = min(dropped, b)
            leaves.append((lo, hi, pb))
            continue
        nodes += 1
        if (lo == hi).all():
            tryy(lo)
            leaves.append((lo, hi, None))
            continue
        if relaxation == "simple":  # comparison only: the bound of problem (24) alone
            v, y = AL.bound(lo, hi, True)
            st["lps"] += 1
            v = max(v, b)
            if v < INF and tryy(y):
                ls()
            if root is None:
                root, troot = v, time.time() - T
            if v >= cut():
                dropped = min(dropped, v)
                continue
            split(lo, hi, np.minimum(y, 1 - y) + 1e-3 * pr.lam.sum(0), v, None, None)
            continue
        if bid is None:  # not known yet whether this box has a rule
            q = AL.bound(lo, hi)
            b = max(b, q)
            if b >= cut():
                dropped = min(dropped, b)
                st["empty_boxes" if q == INF else "weak_boxes"] += 1
                continue
            w = AL.why_not(hi)
            if w is None:
                w = AL.why_not(lo)
            if w is None:
                R = RuleCG(pr, lo, hi)
                if R.feasible():
                    bid = start(R, lo, hi)
                else:
                    w = pr.lam.sum(0)
                del R
            if bid is None:
                st["splits"] += 1
                split(lo, hi, np.abs(w) + 1e-9, b, pb, None)
                continue
        v, y, pid = bound(lo, hi, cut(), bases[bid])
        pid = pb if (pid is None or b > v) else pid
        v = max(v, b)
        if tryy(y):
            ls()
        if root is None:
            root = v if (full or cutc is not None) else np.nan
            troot = time.time() - T
        if log:
            print(
                f"   node {nodes} open {len(heap)} bound {v:.2f} best {ub:.2f} rows in LP {len(order)} pool {len(pf)} lps {st['lps']} t {time.time()-T:.1f}",
                flush=True,
            )
        if v >= cut():
            dropped = min(dropped, v)
            leaves.append((lo, hi, pid))
            continue
        split(lo, hi, np.minimum(y, 1 - y) + 1e-3 * pr.lam.sum(0), v, pid, bid)
    if heap and left() <= 0 and min(t[0] for t in heap) < cut():
        status = "time_limit"
    if ub == INF and status == "optimal":
        status = "no_allowed_decision"
    if root is None:
        root = troot = np.nan
    lbd = min([ub, dropped] + [t[0] for t in heap])
    if relaxation == "simple":
        st["peak"] = 1 + m  # rows of the linear program of problem (24); the multiplied constraints are not used
    if cert is not None:
        cert.update(leaves=leaves + [(t[2], t[3], t[4]) for t in heap], proofs=proofs, f=pf, w=pw, z=pz, pairs=prs)
    return dict(
        status=status,
        obj=ub,
        y=yb,
        bound=lbd,
        nodes=nodes,
        seconds=time.time() - T,
        root=root,
        root_s=troot,
        heur_s=theur,
        start_s=tstart,
        **st,
    )
