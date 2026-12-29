"""BFBC-S for Class A (separate distributions): the exact method of Section 3.4. No dual multiplier, bound or penalty occurs.

Site cost with the revenue outside: v_j(mu_j(y), S_j(y); y), the worst-case service cost at given moments.
 (a) v is convex in y for fixed moments: a worst-case distribution gives a cut v(m, y) >= a + g'y.
 (b) v is concave in the moments m for fixed y.
 (c) v does not decrease when the second moment grows, so the second moment may be underestimated.
At a node, tau = weights'y lies in [t0, t1]. The second moment is a convex quadratic in tau; a tangent makes both targets
affine in tau. By (b), the site cost is at least (1-w) v(m0, y) + w v(m1, y) with w = (tau-t0)/(t1-t0). By (a) both values
are replaced by cuts, and the products w*y_i by a linear relaxation that is exact at a single decision.
The worst-case problems, their cuts and the evaluation of a decision are coded in class_a_oracle.c.

Prob(instance)  prepares an instance;  .F(y) cost of a decision;  .enum() complete enumeration
solve(prob)     branch and bound; returns status, obj, bound, y, nodes, seconds, root_bound"""

import ctypes
import heapq
import time

import highspy
import numpy as np

from compile_c import shared_library

L = shared_library("class_a_oracle")
D = ctypes.c_double
P = lambda x: x.ctypes.data_as(ctypes.c_void_p)
L.evalF.restype = D
L.enumerate.restype = D
INF = highspy.kHighsInf


class Prob:
    def __init__(s, inst):
        s.I, s.J, s.K = inst["nI"], inst["nJ"], inst["K"]
        assert np.array_equal(inst["d"], np.arange(1, s.K + 1))
        s.c = np.ascontiguousarray(inst["c"].T)
        s.ord = np.ascontiguousarray(np.argsort(s.c, axis=1, kind="stable").astype(np.int32))
        s.C, s.f, s.mb, s.sb = [np.ascontiguousarray(inst[k]) for k in ("C", "f", "mubar", "sigbar")]
        s.lm = np.ascontiguousarray(inst["lam_mu"])
        s.ls = np.ascontiguousarray(inst["lam_sig"])
        s.p, s.r = inst["p"], inst["r"]
        s.Sm, s.Ss = inst["S_mu"], inst["S_sig"]
        s.wt = s.lm / s.Sm
        assert np.allclose(s.ls, s.Ss * s.wt)
        s.bad = ctypes.c_int(0)
        s.obj = s.f - s.r * (s.mb[:, None] * s.lm).sum(0)
        s.const = -s.r * s.mb.sum()
        s.cache = {}

    def head(s):
        return (s.I, s.J, s.K, P(s.c), P(s.ord), P(s.C), D(s.p), D(s.r), P(s.f), P(s.mb), P(s.sb), P(s.lm), P(s.ls))

    def F(s, y):
        """cost of a decision"""
        y = np.ascontiguousarray(np.round(y).astype(float))
        k = y.tobytes()
        if k not in s.cache:
            s.cache[k] = L.evalF(*s.head(), P(y), ctypes.byref(s.bad))
            assert s.bad.value == 0
        return s.cache[k]

    def enum(s, a=0, b=None):
        """complete enumeration (of the decisions a, ..., b-1); returns the smallest cost and its decision"""
        arg = ctypes.c_longlong(0)
        v = L.enumerate(
            *s.head(), ctypes.c_longlong(a), ctypes.c_longlong(b or 2**s.I), ctypes.byref(arg), ctypes.byref(s.bad)
        )
        assert s.bad.value == 0
        return v, np.array([(arg.value >> i) & 1 for i in range(s.I)], float)

    def cuts(s, js, ys, mu, S):
        """for sites js: cuts a + g'y of the worst-case service cost at the points ys and the moments (mu, S)"""
        n = len(js)
        a = np.zeros(n)
        g = np.zeros((n, s.I))
        js = np.ascontiguousarray(js, dtype=np.int32)
        ys = np.ascontiguousarray(ys, dtype=float)
        mu = np.ascontiguousarray(mu)
        S = np.ascontiguousarray(S)
        L.cuts(
            n, s.I, s.K, P(s.c), P(s.ord), P(s.C), D(s.p), P(js), P(ys), P(mu), P(S), P(a), P(g), ctypes.byref(s.bad)
        )
        assert s.bad.value == 0
        return a, g


def local_search(pr, y):
    """opens or closes one facility, or exchanges two, as long as the cost falls"""
    y = np.round(y).astype(float)
    best = pr.F(y)
    while True:
        cand = []
        for i in range(pr.I):
            z = y.copy()
            z[i] = 1 - z[i]
            cand.append((pr.F(z), i, -1))
        on, off = np.where(y > 0.5)[0], np.where(y < 0.5)[0]
        for i in on:
            for k in off:
                z = y.copy()
                z[i] = 0
                z[k] = 1
                cand.append((pr.F(z), i, k))
        v, i, k = min(cand)
        if v >= best - 1e-9 * abs(best):
            return best, y
        y[i] = 1 - y[i]
        if k >= 0:
            y[k] = 1 - y[k]
        best = v


def node_bound(pr, lo, hi, pts, ub, rounds=40, tol=1e-6):
    """returns bound, y, cut points to inherit"""
    I, J = pr.I, pr.J
    t0 = pr.wt @ lo
    t1 = pr.wt @ hi
    dt = np.maximum(t1 - t0, 1e-12)
    # tangent point: middle, moved right if the right end would leave the moment set
    mu2 = pr.mb**2
    tc = (t0 + t1) / 2
    sig = lambda t: pr.sb**2 * (1 - pr.Ss * t)
    tc = np.maximum(tc, t1 - np.sqrt(np.maximum(0.98 * (sig(t1) - 0.26), 0) / mu2) / pr.Sm)
    assert (sig(t0) - mu2 * (pr.Sm * (tc - t0)) ** 2 > 0.25).all()
    tm = np.array([t0, t1])
    MU = pr.mb * (1 + pr.Sm * tm)
    SS = sig(tm) + MU**2 - mu2 * (pr.Sm * (tm - tc)) ** 2
    free = np.where(hi > lo)[0]
    nf = len(free)
    one = (lo > 0.5).astype(float)
    # columns: y(I) | per site: w, e0, e1, Y(free)
    st = 3 + nf
    n = I + J * st
    W = I + st * np.arange(J)
    cost = np.zeros(n)
    cost[:I] = pr.obj
    cost[W + 1] = 1
    cost[W + 2] = 1
    lb = np.zeros(n)
    ubv = np.full(n, 1.0)
    lb[:I] = lo
    ubv[:I] = hi
    ubv[W + 1] = INF
    ubv[W + 2] = INF
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.addVars(n, lb, ubv)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)
    rl, ru, idx, val, start = [], [], [], [], []

    def row(i, v, l, u):
        start.append(len(idx))
        idx.extend(i)
        val.extend(v)
        rl.append(l)
        ru.append(u)

    for j in range(J):
        rho = pr.wt[j, free] / dt[j]
        row([W[j], *free], [1, *(-rho)], 0, 0)
        for q, i in enumerate(free):
            Y = W[j] + 3 + q
            r = min(rho[q], 1.0)
            row([Y, W[j]], [1, -1], -INF, 0)
            row([Y, i], [1, -1], -INF, 0)
            row([Y, i], [1, -r], 0, INF)
            row([Y, W[j], i], [1, -1, -(1 - r)], -(1 - r), INF)

    def flush():
        if rl:
            h.addRows(
                len(rl),
                np.array(rl, float),
                np.array(ru, float),
                len(idx),
                np.array(start, np.int32),
                np.array(idx, np.int32),
                np.array(val, float),
            )
        for x in (rl, ru, idx, val, start):
            x.clear()

    def add(js, side, ys, cur=None):
        a, g = pr.cuts(js, ys, MU[side, js], SS[side, js])
        g1 = g @ one
        gf = g[:, free]
        m = 0
        keep = np.zeros(len(js), bool)
        for q in range(len(js)):
            j = js[q]
            Yc = W[j] + 3 + np.arange(nf)
            b = a[q] + g1[q]
            if cur is not None:
                w = cur[W[j]]
                Yv = cur[Yc]
                rhs = b * w + gf[q] @ Yv if side[q] else b * (1 - w) + gf[q] @ (cur[free] - Yv)
                if cur[W[j] + 1 + side[q]] >= rhs - tol * max(1, abs(rhs)):
                    continue
            if side[q]:
                row([W[j] + 2, W[j], *Yc], [1, -b, *(-gf[q])], 0, INF)
            else:
                row([W[j] + 1, W[j], *free, *Yc], [1, b, *(-gf[q]), *gf[q]], b, INF)
            m += 1
            keep[q] = True
        return m, keep

    js2 = np.repeat(np.arange(J), 2)
    sd = np.tile([0, 1], J)
    allp = []
    for js, side, ys in pts:
        ys = np.clip(ys, lo, hi)
        add(js, side, ys)
        allp.append((js, side, ys))
    flush()
    bound = -np.inf
    for it in range(rounds):
        h.run()
        assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
        x = np.array(h.getSolution().col_value)
        val0 = h.getInfo().objective_function_value + pr.const
        old = bound
        bound = val0
        if bound >= ub:
            break
        w = x[W]
        Yv = x[(W[:, None] + 3 + np.arange(nf))]
        y = x[:I]
        ys = np.tile(np.clip(y, lo, hi), (2 * J, 1))
        for j in range(J):
            if w[j] < 1 - 1e-7:
                ys[2 * j, free] = np.clip((y[free] - Yv[j]) / (1 - w[j]), 0, 1)
            if w[j] > 1e-7:
                ys[2 * j + 1, free] = np.clip(Yv[j] / w[j], 0, 1)
        m, keep = add(js2, sd, ys, x)
        flush()
        if m == 0:
            break
        allp.append((js2[keep], sd[keep], ys[keep]))
        if it > 3 and bound - old < 1e-5 * abs(bound):
            break
    # inherit points of cuts tight at the end: keep the last three rounds
    return bound, x[:I], allp[-3:]


def solve(pr, time_limit=600, gap=1e-6, log=False):
    """branch and bound with the node bound of Section 3.4"""
    T = time.time()
    ub, yb = min((local_search(pr, s) for s in (np.zeros(pr.I), np.ones(pr.I))), key=lambda t: t[0])
    heur = ub
    seed = [
        (np.tile(np.arange(pr.J), 2), np.repeat([0, 1], pr.J), np.tile(s, (2 * pr.J, 1)))
        for s in (np.zeros(pr.I), np.ones(pr.I), yb, np.full(pr.I, 0.5))
    ]
    ctr = 0
    root = None
    heap = [(-np.inf, 0, np.zeros(pr.I), np.ones(pr.I), seed)]
    nodes = 0
    status = "optimal"
    dropped = np.inf
    infl = pr.mb @ pr.wt
    while heap:
        if time.time() - T > time_limit:
            status = "time_limit"
            break
        b, _, lo, hi, pts = heapq.heappop(heap)
        cut = ub - gap * abs(ub)
        if b >= cut:
            dropped = min(dropped, b)
            continue
        nodes += 1
        if (lo == hi).all():
            v = pr.F(lo)
            if v < ub:
                ub, yb = v, lo.copy()
            continue
        nb, y, np_ = node_bound(pr, lo, hi, pts, cut)
        nb = max(nb, b)
        if root is None:
            root = nb
        z = np.round(y)
        v = pr.F(z)
        if v < ub - 1e-9 * abs(ub):
            ub, yb = local_search(pr, z)
        if log and nodes % 50 == 1:
            print(f"  node {nodes} open {len(heap)} bound {nb:.1f} ub {ub:.1f} t {time.time()-T:.0f}", flush=True)
        if nb >= ub - gap * abs(ub):
            dropped = min(dropped, nb)
            continue
        fr = hi > lo
        sc = np.where(fr, np.minimum(y, 1 - y) + 0.1 * infl / infl.max(), -1)
        i = int(np.argmax(sc))
        for s in (0.0, 1.0):
            l, u = lo.copy(), hi.copy()
            l[i] = u[i] = s
            ctr += 1
            heapq.heappush(heap, (nb, ctr, l, u, np_))
    lbd = min([ub, dropped] + [t[0] for t in heap])
    return dict(
        status=status, obj=ub, bound=lbd, y=yb, nodes=nodes, seconds=time.time() - T, root_bound=root, heuristic=heur
    )
