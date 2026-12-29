"""Class B: does a box of decisions have an affine distribution rule? (Section 2.5; column generation)

On the box, a distribution that is affine in y and nonnegative has the form
  p_n(y) = c_n + sum_i u_in y_i + sum_i v_in (1 - y_i),  with c, u, v >= 0,
so the search for a rule is a linear program with columns (scenario, feature), where a feature is 1, y_i or 1-y_i, and
with (1 + free facilities)(1 + conditions) equality rows. Columns are priced in. The columns of the rule that is found
give the solver a first set of constraints for which its linear program is bounded."""

import highspy
import numpy as np

INF = highspy.kHighsInf


class RuleCG:
    def __init__(s, pr, lo, hi, pool=(), simplex=True):
        s.pr, s.lo, s.hi = pr, lo, hi
        s.R = np.where(hi > lo)[0]
        s.n = n = len(s.R)
        s.m = m = len(pr.u0)
        s.N = pr.N
        s.r = np.vstack([np.ones(s.N), pr.R])  # (1+m) x N : what one unit of mass on w does to the rows
        s.B = 1 + m
        rhs = np.zeros((1 + n, s.B))
        rhs[0] = np.concatenate([[1], pr.u0 + pr.U @ lo])
        rhs[1:, 1:] = pr.U[:, s.R].T
        h = s.h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        s.simplex = simplex
        if simplex:
            h.setOptionValue("solver", "simplex")
            h.setOptionValue("simplex_strategy", 4)
            h.setOptionValue("presolve", "off")
        else:
            h.setOptionValue("solver", "ipm")
            h.setOptionValue("run_crossover", "off")
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        nr = (1 + n) * s.B
        s.nr = nr
        z = np.zeros(0)
        h.addRows(nr, rhs.ravel(), rhs.ravel(), 0, np.zeros(nr, np.int32), np.zeros(0, np.int32), z)
        # slack columns (moment row k, feature f): same features, so the slack is nonnegative on the whole box
        st, ix, vl = [], [], []
        for k in range(1, s.B):
            for f in range(2 * n + 1):
                st.append(len(ix))
                a, b = s._rows(f)
                for blk, sg in a:
                    ix.append(blk * s.B + k)
                    vl.append(sg)
        s.ns = len(st)
        h.addCols(
            s.ns,
            np.zeros(s.ns),
            np.zeros(s.ns),
            np.full(s.ns, INF),
            len(ix),
            np.array(st, np.int32),
            np.array(ix, np.int32),
            np.array(vl, float),
        )
        # artificials, used in phase 1 only
        sg = np.where(rhs.ravel() >= 0, 1.0, -1.0)
        h.addCols(
            nr,
            np.full(nr, -1.0),
            np.zeros(nr),
            np.full(nr, INF),
            nr,
            np.arange(nr, dtype=np.int32),
            np.arange(nr, dtype=np.int32),
            sg,
        )
        s.a0 = s.ns
        s.c0 = s.ns + nr
        s.cw = np.zeros(0, int)
        s.cf = np.zeros(0, int)
        s.have = np.zeros((s.N, 2 * n + 1), bool)
        s.ok = None
        s.nlp = 0
        if len(pool):
            w = np.asarray(pool, int)
            s.add(np.repeat(w, 2 * n + 1), np.tile(np.arange(2 * n + 1), len(w)), np.zeros(len(w) * (2 * n + 1)))

    def _rows(s, f):
        """feature f as a combination of blocks: 0 -> 1 ; 1..n -> y_i ; n+1..2n -> 1-y_i"""
        if f == 0:
            return [(0, 1.0)], 0
        if f <= s.n:
            return [(f, 1.0)], 0
        return [(0, 1.0), (f - s.n, -1.0)], 0

    def add(s, w, f, cost):
        """adds the columns (scenario w, feature f)"""
        k = ~s.have[w, f]
        w, f, cost = w[k], f[k], np.asarray(cost)[k]
        if not len(w):
            return 0
        st, ix, vl = [], [], []
        p = 0
        base = np.arange(s.B)
        for a, b in zip(w, f):
            st.append(p)
            for blk, sg in s._rows(b)[0]:
                ix.append(blk * s.B + base)
                vl.append(sg * s.r[:, a])
                p += s.B
        s.h.addCols(
            len(w),
            cost.astype(float),
            np.zeros(len(w)),
            np.full(len(w), INF),
            p,
            np.array(st, np.int32),
            np.concatenate(ix).astype(np.int32),
            np.concatenate(vl),
        )
        s.have[w, f] = True
        s.cw = np.append(s.cw, w)
        s.cf = np.append(s.cf, f)
        return len(w)

    def _run(s):
        s.h.run()
        s.nlp += 1
        assert s.h.getModelStatus() == highspy.HighsModelStatus.kOptimal, s.h.getModelStatus()
        so = s.h.getSolution()
        return s.h.getInfo().objective_function_value, np.array(so.col_value), np.array(so.row_dual)

    def _price(s, c, dual, maxadd, tol):
        """the columns with the largest reduced cost"""
        L = dual.reshape(1 + s.n, s.B)
        V = (L @ s.r).T  # N x (1+n)
        d = c - np.hstack([V[:, :1], V[:, 1:], V[:, :1] - V[:, 1:]])
        d[s.have] = -INF
        q = np.argsort(-d, axis=None)[:maxadd]
        w, f = np.unravel_index(q, d.shape)
        k = d[w, f] > tol
        return w[k], f[k], max(d.max(), 0)

    def _setcost(s, c):
        i = np.arange(s.c0, s.c0 + len(s.cw), dtype=np.int32)
        if len(i):
            s.h.changeColsCost(len(i), i, c[s.cw, s.cf].astype(float))

    def feasible(s, maxadd=200):
        """phase 1 with column generation: True if a rule exists"""
        if s.ok is not None:
            return s.ok
        z = np.zeros((s.N, 2 * s.n + 1))
        s._setcost(z)
        while True:
            v, x, d = s._run()
            if v > -1e-8:
                break
            w, f, _ = s._price(z, d, maxadd, 1e-9)
            if not s.add(w, f, np.zeros(len(w))):
                break
        s.ok = v > -1e-7
        i = np.arange(s.a0, s.c0, dtype=np.int32)
        s.h.changeColsCost(len(i), i, np.zeros(len(i)))
        s.h.changeColsBounds(len(i), i, np.zeros(len(i)), np.zeros(len(i)))
        return s.ok
