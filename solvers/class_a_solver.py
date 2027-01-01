"""BFBC-S for Class A (separate distributions): the exact method of Section 3.4. No dual multiplier, bound or penalty occurs.

Site cost with the revenue outside: v_j(mu_j(y), S_j(y); y), the worst-case service cost at given moments.
 (a) v is convex in y for fixed moments: a worst-case distribution gives a cut v(m, y) >= a + g'y.
 (b) v is concave in the moments m for fixed y.
 (c) v does not decrease when the second moment grows, so the second moment may be underestimated.
At a node, tau = weights'y lies in [t0, t1]. The second moment is a convex quadratic in tau; a tangent makes both targets
affine in tau. By (b), the site cost is at least (1-w) v(m0, y) + w v(m1, y) with w = (tau-t0)/(t1-t0). By (a) both values
are replaced by cuts, and the products w*y_i by a linear relaxation that is exact at a single decision.
The worst-case problems, their cuts and the evaluation of a decision are coded in class_a_oracle.c.

A NODE WITHOUT A TANGENT POINT. The interpolation needs a tangent point t_c in [t0, t1] for which both lowered targets stay
attainable (Lemma 4 of Online Resource 1). tangent_point() looks for one in three steps. The first two use the sufficient
condition of Lemma 4 (lowered variance >= 1/4). The third is exact: a mean m can be attained on the integers with every
variance from (m - floor(m)) (ceil(m) - m) on, so the lowered variance is compared with this number at both ends (with a
safety margin of 1e-6). If the third step finds no point either, no tangent point exists (up to this margin): node_bound
raises NoTangent, and solve() gives the node the larger of the bound of its parent and the bound with zero service costs,
and splits it. The method stays exact: a node with one decision is evaluated directly.

INPUT REQUIREMENTS. BFBC-S needs (1) the demand values 1, ..., K, (2) proportional effects, and (3) that every decision is
allowed (non-empty ambiguity set at every site). (1), (2) and (3) together are Assumption 2 of the paper in the form that the
program supports. What the program detects:
  (1) and (2)  always, in Prob(): ValueError that names the reason.
  (3)          in Prob(): the mean range and the upper side of the moment polygon, exactly, for all decisions (both tests are
               linear or convex in tau, so the two extreme decisions decide them); ValueError.
               In Prob(): the lower side for all decisions at once if  variance(tau) >= (m - floor(m)) (ceil(m) - m) with
               m = mean(tau) holds on the whole range of tau (a sufficient test, exact per piece). Then .certified is True:
               every decision is allowed, and solve() returns assumption2 = "certified".
               Otherwise .certified is False. The lower side is then tested only at the decisions that are evaluated
               (ValueError there). A decision that the search discards without evaluating it is not tested, and solve()
               returns assumption2 = "not certified": the result is then valid only if the input satisfies (3).

A SIMPLER BOUND FOR COMPARISON (solve(..., bound="simple"); command controls). The same tree, local search and branching rule,
but the node bound uses no interpolation: the service costs are taken at the upper decision of the node, where they are
smallest, and the distribution of every site may be any one whose mean and second moment lie in the ranges that the node
allows. It differs from the bound of BFBC-S in three respects at once (no interpolation of the two extreme decisions, a
relaxed moment region, service costs frozen at the upper decision). The paper does not use it; it shows what the complete
bound of BFBC-S contributes, not the effect of the interpolation alone.

Prob(instance)  prepares an instance;  .F(y) cost of a decision;  .enum() complete enumeration
solve(prob)     branch and bound; returns status, obj, bound, y, nodes, seconds, root_bound, inherited, lps, assumption2"""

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


EMPTY = "a decision has an empty ambiguity set; BFBC-S needs that every decision is allowed (Assumption 2)"
MARGIN = 1e-6  # safety margin of the exact tangent test, in units of the variance


def smallest_variance(m):
    """smallest variance of a distribution on the integers with the mean m: (m - floor(m)) (ceil(m) - m); 0 at an integer"""
    frac = m - np.floor(m)
    return frac * (1 - frac)


class NoTangent(Exception):
    """no tangent point keeps both lowered targets attainable; .sites marks the sites without one"""

    def __init__(s, sites):
        super().__init__("no tangent point at %d site(s) of this node" % int(sites.sum()))
        s.sites = sites


class Prob:
    def __init__(s, inst):
        s.I, s.J, s.K = inst["nI"], inst["nJ"], inst["K"]
        if not np.array_equal(inst["d"], np.arange(1, s.K + 1)):
            raise ValueError("BFBC-S is coded for the demand values 1, 2, ..., K")
        s.c = np.ascontiguousarray(inst["c"].T)
        s.ord = np.ascontiguousarray(np.argsort(s.c, axis=1, kind="stable").astype(np.int32))
        s.C, s.f, s.mb, s.sb = [np.ascontiguousarray(inst[k]) for k in ("C", "f", "mubar", "sigbar")]
        s.lm = np.ascontiguousarray(inst["lam_mu"])
        s.ls = np.ascontiguousarray(inst["lam_sig"])
        s.p, s.r = inst["p"], inst["r"]
        s.Sm, s.Ss = inst["S_mu"], inst["S_sig"]
        # common weights of Assumption 2: lam_mu = S_mu * weights and lam_sig = S_sig * weights
        if s.Sm > 0:
            s.wt = s.lm / s.Sm
        elif s.Ss > 0:
            s.wt = s.ls / s.Ss
        else:
            s.wt = np.zeros_like(s.lm)
        if s.Sm < 0 or s.Ss < 0 or (s.wt < 0).any() or not (np.allclose(s.lm, s.Sm * s.wt) and np.allclose(s.ls, s.Ss * s.wt)):
            raise ValueError(
                "BFBC-S needs proportional effects (Assumption 2): lam_mu = S_mu * weights and lam_sig = S_sig * weights "
                "with S_mu, S_sig >= 0 and the same weights >= 0"
            )
        s.bad = ctypes.c_int(0)
        s.lps = 0  # number of linear programs solved for node bounds
        s.obj = s.f - s.r * (s.mb[:, None] * s.lm).sum(0)
        s.const = -s.r * s.mb.sum()
        s.cache = {}
        # The targets of every decision must lie in the moment polygon. The mean is affine in tau and the upper side of the
        # polygon is a line, so its two tests at tau = 0 and at the largest tau are exact. The lower side is tested when a
        # decision is evaluated.
        for t in (np.zeros(s.J), s.wt.sum(1)):
            mu = s.mb * (1 + s.Sm * t)
            S2 = s.sb**2 * (1 - s.Ss * t) + mu**2
            if (mu < 1).any() or (mu > s.K).any() or (S2 > (1 + s.K) * mu - s.K + 1e-9 * (1 + S2)).any() or (S2 < mu**2).any():
                raise ValueError(EMPTY)
        s.certified = bool(s.lower_side() >= 0)

    def lower_side(s):
        """smallest value of  variance(tau) - smallest_variance(mean(tau))  over the whole range of tau of every site.
        If it is not negative, every decision is allowed at the lower side of the moment polygon. On each piece between two
        integer means the function is a convex quadratic in the mean, so its minimum is computed exactly."""
        worst = np.inf
        for j in range(s.J):
            T = s.wt[j].sum()
            var = lambda t: s.sb[j] ** 2 * (1 - s.Ss * t)  # noqa: E731
            m0, m1 = s.mb[j], s.mb[j] * (1 + s.Sm * T)
            if m1 - m0 <= 1e-12 * max(1.0, abs(m0)):  # the mean does not move; the variance is affine in tau
                worst = min(worst, min(var(0.0), var(T)) - smallest_variance(m0))
                continue
            slope = (var(T) - var(0.0)) / (m1 - m0)  # change of the variance per unit of the mean
            cuts = np.r_[m0, np.arange(np.floor(m0) + 1, np.ceil(m1)), m1]
            for a, b in zip(cuts[:-1], cuts[1:]):
                k = np.floor((a + b) / 2)
                g = lambda m: var(0.0) + slope * (m - m0) - (m - k) * (k + 1 - m)  # noqa: E731
                worst = min(worst, g(a), g(b), g(min(max(k + (1 - slope) / 2, a), b)))
        return worst

    def ok(s):
        """raises a ValueError if the compiled code met targets outside the moment polygon"""
        if s.bad.value:
            s.bad.value = 0
            raise ValueError(EMPTY)

    def head(s):
        return (s.I, s.J, s.K, P(s.c), P(s.ord), P(s.C), D(s.p), D(s.r), P(s.f), P(s.mb), P(s.sb), P(s.lm), P(s.ls))

    def F(s, y):
        """cost of a decision"""
        y = np.ascontiguousarray(np.round(y).astype(float))
        k = y.tobytes()
        if k not in s.cache:
            s.cache[k] = L.evalF(*s.head(), P(y), ctypes.byref(s.bad))
            s.ok()
        return s.cache[k]

    def enum(s, a=0, b=None):
        """complete enumeration (of the decisions a, ..., b-1); returns the smallest cost and its decision"""
        arg = ctypes.c_longlong(0)
        v = L.enumerate(
            *s.head(), ctypes.c_longlong(a), ctypes.c_longlong(b or 2**s.I), ctypes.byref(arg), ctypes.byref(s.bad)
        )
        s.ok()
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
        s.ok()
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


class SimpleBound:
    """lower bound of a node without interpolation (see the header); one linear program for all sites"""

    def __init__(s, pr):
        s.pr = pr
        J, K = pr.J, pr.K
        d = np.arange(1, K + 1, dtype=float)
        s.h = h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.addVars(J * K, np.zeros(J * K), np.full(J * K, INF))
        for j in range(J):  # rows 3j, 3j+1, 3j+2: total mass, mean and second moment of site j
            cols = np.arange(j * K, (j + 1) * K, dtype=np.int32)
            h.addRows(3, np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 3 * K, np.arange(0, 3 * K, K, dtype=np.int32), np.tile(cols, 3), np.r_[np.ones(K), d, d**2])
        s.d, s.idx = d, np.arange(J * K, dtype=np.int32)
        # service cost of site j at demand d_k if the facilities with y_i = 1 are open: cheapest first, up to the capacities
        s.cost = np.sort(np.where(pr.c < pr.p, pr.c, pr.p), axis=1)
        s.order = np.argsort(np.where(pr.c < pr.p, pr.c, pr.p), axis=1, kind="stable")

    def service(s, y):
        pr = s.pr
        cap = np.cumsum((pr.C * y)[s.order], axis=1)  # J x I: capacity of the cheapest facilities
        lo = np.c_[np.zeros(pr.J), cap[:, :-1]]
        used = np.clip(s.d[None, None, :] - lo[:, :, None], 0, (cap - lo)[:, :, None])  # J x I x K
        return (used * s.cost[:, :, None]).sum(1) + pr.p * np.maximum(s.d[None, :] - cap[:, -1:], 0)

    def __call__(s, lo, hi):
        """returns the bound and the minimizer y of the linear part"""
        pr, h = s.pr, s.h
        t0, t1 = pr.wt @ lo, pr.wt @ hi
        mu = lambda t: pr.mb * (1 + pr.Sm * t)
        S2 = lambda t: pr.sb**2 * (1 - pr.Ss * t) + mu(t) ** 2
        # range of the second moment, a convex quadratic in tau, on [t0, t1]: the ends and the vertex if it lies between them
        with np.errstate(divide="ignore", invalid="ignore"):
            tv = np.where(pr.mb * pr.Sm > 0, (pr.sb**2 * pr.Ss / (2 * pr.mb * pr.Sm) - pr.mb) / (pr.mb * pr.Sm), t0)
        low = np.minimum(np.minimum(S2(t0), S2(t1)), S2(np.clip(tv, t0, t1)))
        high = np.maximum(S2(t0), S2(t1))
        rows = np.arange(3 * pr.J, dtype=np.int32)
        rl, ru = np.ones(3 * pr.J), np.ones(3 * pr.J)
        rl[1::3], ru[1::3] = mu(t0), mu(t1)
        rl[2::3], ru[2::3] = low * (1 - 1e-12), high * (1 + 1e-12)
        h.changeRowsBounds(3 * pr.J, rows, rl, ru)
        h.changeColsCost(pr.J * pr.K, s.idx, s.service(hi).ravel())
        h.run()
        pr.lps += 1
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise ValueError(EMPTY)
        y = np.where(pr.obj < 0, hi, lo)
        return pr.const + pr.obj @ y + h.getInfo().objective_function_value, y


def tangent_point(pr, t0, t1):
    """tangent point t_c in [t0, t1] of every site on the node with tau in [t0, t1]; raises NoTangent if a site has none.

    With the tangent at t_c, the lowered second moment at the end t_b exceeds the squared mean by
    sig2(t_b) - (mu(t_b) - mu(t_c))^2, the lowered variance. The lowered target is attainable if and only if this is at
    least smallest_variance(mu(t_b)), which is at most 1/4 (the support is 1, ..., K). Lemma 4 asks for at least 1/4, a
    sufficient condition; the first two choices below use it, and the third uses the exact number. Where t_c = t_b, or
    where the mean does not move, the target at t_b is the true target of an allowed decision, and nothing has to be tested."""
    mu2 = pr.mb**2
    slope = pr.mb * pr.Sm * np.ones(pr.J)  # change of the mean per unit of tau
    sig = lambda t: pr.sb**2 * (1 - pr.Ss * t)
    # first choice (used by all recorded results): the middle, moved right if the right end would leave the moment set
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.where(slope > 0, np.sqrt(np.maximum(0.98 * (sig(t1) - 0.26), 0) / mu2) / pr.Sm, INF)
    tc = np.maximum((t0 + t1) / 2, t1 - reach)
    fixed = (t1 - t0 <= 1e-12) | (slope == 0)  # the mean is constant on the node: no tangent is needed
    good = fixed | (sig(t0) - mu2 * (pr.Sm * (tc - t0)) ** 2 > 0.25)
    if not good.all():
        # second choice: the condition of Lemma 4 holds at both ends for every point of [t1 - a1, t0 + a0]
        with np.errstate(divide="ignore", invalid="ignore"):
            a0 = np.where(slope > 0, np.sqrt(np.maximum(sig(t0) - 0.2501, 0)) / slope, INF)
            a1 = np.where(slope > 0, np.sqrt(np.maximum(sig(t1) - 0.2501, 0)) / slope, INF)
        second = np.clip((t0 + t1) / 2, t1 - a1, np.maximum(t0 + a0, t1 - a1))
        tc = np.where(good, tc, second)
        good = good | (t1 - a1 <= t0 + a0)
    if not good.all():
        # third choice, exact: both lowered targets are attainable for every point of [t1 - a1, t0 + a0], where the radii
        # now use the smallest attainable variance at the mean of each end instead of 1/4 (safety margin MARGIN)
        with np.errstate(divide="ignore", invalid="ignore"):
            a0 = np.where(slope > 0, np.sqrt(np.maximum(sig(t0) - smallest_variance(pr.mb * (1 + pr.Sm * t0)) - MARGIN, 0)) / slope, INF)
            a1 = np.where(slope > 0, np.sqrt(np.maximum(sig(t1) - smallest_variance(pr.mb * (1 + pr.Sm * t1)) - MARGIN, 0)) / slope, INF)
        third = np.clip((t0 + t1) / 2, t1 - a1, np.maximum(t0 + a0, t1 - a1))
        tc = np.where(good, tc, third)
        good = good | (t1 - a1 <= t0 + a0)
        if not good.all():
            raise NoTangent(~good)
    return np.where(fixed, t0, tc)


def node_bound(pr, lo, hi, pts, ub, rounds=40, tol=1e-6):
    """returns bound, y, cut points to inherit; raises NoTangent if a site has no tangent point on this node"""
    I, J = pr.I, pr.J
    t0 = pr.wt @ lo
    t1 = pr.wt @ hi
    dt = np.maximum(t1 - t0, 1e-12)
    mu2 = pr.mb**2
    sig = lambda t: pr.sb**2 * (1 - pr.Ss * t)
    tc = tangent_point(pr, t0, t1)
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
        pr.lps += 1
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


def solve(pr, time_limit=600, gap=1e-6, log=False, bound="interpolation", trace=None):
    """branch and bound with the node bound of Section 3.4; bound="simple" replaces it by the simpler bound of the header.
    trace: pass an empty list to record (seconds, lower bound) whenever a node is taken from the list"""
    T = time.time()
    simple = SimpleBound(pr) if bound == "simple" else None
    lps0 = pr.lps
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
    inherited = 0  # nodes without a tangent point
    infl = pr.mb @ pr.wt
    top = infl.max() if infl.max() > 0 else 1.0
    while heap:
        if time.time() - T > time_limit:
            status = "time_limit"
            break
        b, _, lo, hi, pts = heapq.heappop(heap)
        cut = ub - gap * abs(ub)
        if trace is not None:
            trace.append((time.time() - T, min(b, dropped, ub)))
        if b >= cut:
            dropped = min(dropped, b)
            continue
        nodes += 1
        if (lo == hi).all():
            v = pr.F(lo)
            if v < ub:
                ub, yb = v, lo.copy()
            continue
        pick = None
        try:
            if simple is not None:
                nb, y = simple(lo, hi)
                np_ = pts
            else:
                nb, y, np_ = node_bound(pr, lo, hi, pts, cut)
            nb = max(nb, b)
        except NoTangent as e:
            # The node keeps the bound of its parent, or the bound with zero service costs if that one is larger, and is
            # split on the free facility with the largest weight at the sites without a tangent point.
            inherited += 1
            nb = max(b, pr.const + pr.obj @ lo + np.minimum(pr.obj * (hi - lo), 0).sum())
            y, np_ = (lo + hi) / 2, pts
            pick = int(np.argmax(np.where(hi > lo, pr.wt[e.sites].sum(0), -1)))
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
        sc = np.where(fr, np.minimum(y, 1 - y) + 0.1 * infl / top, -1)
        i = int(np.argmax(sc)) if pick is None else pick
        for s in (0.0, 1.0):
            l, u = lo.copy(), hi.copy()
            l[i] = u[i] = s
            ctr += 1
            heapq.heappush(heap, (nb, ctr, l, u, np_))
    lbd = min([ub, dropped] + [t[0] for t in heap])
    return dict(
        status=status,
        obj=ub,
        bound=lbd,
        y=yb,
        nodes=nodes,
        seconds=time.time() - T,
        root_bound=root,
        heuristic=heur,
        inherited=inherited,
        lps=pr.lps - lps0,
        assumption2="certified" if pr.certified else "not certified",
    )
