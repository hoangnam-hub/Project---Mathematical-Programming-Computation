"""Random test 1: Theorems 2 to 4 and the remark on constant rules on 150 small random problems in which every decision is allowed.

inner      the full product formulation at a node (with y and Y fixed if they are given), solved as one linear program
ruleval    the best affine rule in the form of the theorem;   direct_rule  the same with the conditions imposed at every decision
constval   the best constant rule"""

import itertools

import numpy as np
from scipy.optimize import linprog


def lpmin(c, A, b, Aeq, beq, bnd):
    r = linprog(
        c,
        A_ub=A if len(A) else None,
        b_ub=b if len(b) else None,
        A_eq=Aeq if len(Aeq) else None,
        b_eq=beq if len(beq) else None,
        bounds=bnd,
        method="highs",
    )
    if r.status == 0:
        return r.fun, r.x
    if r.status in (2, 3, 4):  # tell infeasible from unbounded
        z = linprog(
            np.zeros(len(c)),
            A_ub=A if len(A) else None,
            b_ub=b if len(b) else None,
            A_eq=Aeq if len(Aeq) else None,
            b_eq=beq if len(beq) else None,
            bounds=bnd,
            method="highs",
        )
        return (-np.inf if z.status == 0 else np.inf), None
    raise RuntimeError(r.message)


class M:
    def h(s, y):
        return (s.a + s.g @ y).max(1)

    def V(s, y):
        v, x = lpmin(-s.h(y), s.R, s.u0 + s.U @ y, np.ones((1, s.N)), [1], [(0, None)] * s.N)
        assert x is not None
        return -v


def rand(rg, I, N, m, Q, slack):
    s = M()
    s.I, s.N, s.m, s.Q = I, N, m, Q
    s.a = rg.normal(0, 2, (N, Q))
    s.g = rg.normal(0, 2, (N, Q, I))
    s.R = rg.normal(0, 1, (m, N))
    s.U = rg.normal(0, 1.0, (m, I))
    base = rg.normal(0, 0.5, m)
    # smallest t such that P(y) with u0=base+t is nonempty at every corner
    t = -np.inf
    for y in itertools.product((0, 1), repeat=I):
        v, x = lpmin(
            np.r_[np.zeros(N), 1.0],
            np.hstack([s.R, -np.ones((m, 1))]),
            base + s.U @ np.array(y),
            np.r_[np.ones(N), 0.0][None],
            [1],
            [(0, None)] * N + [(None, None)],
        )
        t = max(t, v)
    s.u0 = base + t + slack
    return s


def inner(s, lo, hi, y=None, Y=None, f=None, fix=True, mc=False):
    I, N, m, B = s.I, s.N, s.m, 1 + s.m
    rho = np.vstack([np.ones(N), s.R])
    nv = I + I * I + B + 2 * I * B
    iy = np.arange(I)
    iY = I + np.arange(I * I).reshape(I, I)
    it = I + I * I + np.arange(B)
    iW = it[-1] + 1 + np.arange(I * B).reshape(I, B)
    iZ = iW + I * B
    c = np.zeros(nv)
    c[iy] = 0 if f is None else f
    c[it[0]] = 1
    c[it[1:]] = s.u0
    for i in range(I):
        c[iW[i, 1:]] = s.U[:, i]
    A, b, E, e = [], [], [], []

    def row(L, co, ix, rhs):
        r = np.zeros(nv)
        np.add.at(r, np.concatenate(ix).astype(int), np.concatenate(co))
        L[0].append(r)
        L[1].append(rhs)

    for i in range(I):
        row((E, e), [[1.0, -1.0]], [[iY[i, i], iy[i]]], 0)
        for k in range(I):
            if i < k:
                row((E, e), [[1.0, -1.0]], [[iY[i, k], iY[k, i]]], 0)
            row((A, b), [[1.0, -1.0]], [[iY[i, k], iy[i]]], 0)
            row((A, b), [[-1.0, 1.0, 1.0]], [[iY[i, k], iy[i], iy[k]]], 1)
        for q in range(B):
            row((E, e), [[1.0, 1.0, -1.0]], [[iW[i, q], iZ[i, q], it[q]]], 0)
    for w in range(N):
        for q in range(s.Q):
            a, g = s.a[w, q], s.g[w, q]
            row((A, b), [-rho[:, w], g], [it, iy], -a)
            if mc:
                continue
            for i in range(I):
                row((A, b), [-rho[:, w], g, [a]], [iW[i], iY[i], [iy[i]]], 0)
                row((A, b), [-rho[:, w], g, -g, [-a]], [iZ[i], iy, iY[i], [iy[i]]], -a)
    bd = [(None, None)] * nv
    for i in range(I):
        bd[iy[i]] = (lo[i], hi[i]) if y is None else (y[i], y[i])
        for k in range(I):
            bd[iY[i, k]] = (0, 1) if Y is None else (Y[i, k], Y[i, k])
        for q in range(B):
            bd[iW[i, q]] = bd[iZ[i, q]] = (None if q == 0 else 0, None)
        for q in range(B):
            if fix and hi[i] == 0:
                bd[iW[i, q]] = (0, 0)
            if fix and lo[i] == 1:
                bd[iZ[i, q]] = (0, 0)
    for q in range(1, B):
        bd[it[q]] = (0, None)
    return lpmin(c, np.array(A), np.array(b), np.array(E), np.array(e), bd)


def ruleval(s, lo, hi, y, Y):
    R = [i for i in range(s.I) if hi[i] > lo[i]]
    n, N, m = len(R), s.N, s.m
    H = lambda sc, x: (s.a * sc + s.g @ x).max(1)
    F = 2 * n + 1
    c = np.concatenate([H(1, y)] + [H(y[i], Y[i]) for i in R] + [H(1 - y[i], y - Y[i]) for i in R])
    E, e = [], []
    nv = F * N + F * m
    u = s.u0 + s.U @ lo

    def add(fs, k, rhs):
        r = np.zeros(nv)
        rk = np.ones(N) if k == 0 else s.R[k - 1]
        for fe, sg in fs:
            r[fe * N : (fe + 1) * N] += sg * rk
            if k > 0:
                r[F * N + fe * m + k - 1] += sg
        E.append(r)
        e.append(rhs)

    for k in range(m + 1):
        add([(0, 1)] + [(1 + n + j, 1) for j in range(n)], k, 1 if k == 0 else u[k - 1])
        for j, i in enumerate(R):
            add([(1 + j, 1), (1 + n + j, -1)], k, 0 if k == 0 else s.U[k - 1, i])
    v, x = lpmin(-np.concatenate([c, np.zeros(F * m)]), [], [], np.array(E), np.array(e), [(0, None)] * nv)
    return -v if x is not None else -np.inf


def direct_rule(s, lo, hi, y):
    """largest sum_w p_w(y)h_w(y) over affine p with p(y') in P(y') imposed at EVERY corner of the node (independent of the c,u,v form)"""
    R = [i for i in range(s.I) if hi[i] > lo[i]]
    n, N = len(R), s.N
    A, b, E, e = [], [], [], []
    for q in itertools.product((0.0, 1.0), repeat=n):
        yy = lo.copy()
        yy[R] = q
        T = np.hstack([np.eye(N)] + [z * np.eye(N) for z in q])
        A += [-T, s.R @ T]
        b += [np.zeros(N), s.u0 + s.U @ yy]
        E.append(T.sum(0))
        e.append(1.0)
    T = np.hstack([np.eye(N)] + [y[i] * np.eye(N) for i in R])
    v, x = lpmin(-(s.h(y) @ T), np.vstack(A), np.concatenate(b), np.array(E), np.array(e), [(None, None)] * (N * (n + 1)))
    return -v if x is not None else -np.inf


def constval(s, lo, hi, y):
    v, x = lpmin(-s.h(y), s.R, s.u0 + s.U @ lo + np.minimum(s.U * (hi - lo), 0).sum(1), np.ones((1, s.N)), [1], [(0, None)] * s.N)
    return -v if x is not None else -np.inf


def run_checks():
    rg = np.random.default_rng(7)
    K = ("relax", "leaf", "dual", "direct", "const", "order", "mono", "bb")
    st = {k: 0.0 for k in K}
    ct = dict(
        models=0,
        nodes=0,
        unb_nodes=0,
        points=0,
        inf_points=0,
        corners=0,
        strict=0,
        const_inf=0,
        strict_const=0,
        nofix_wrong=0,
        tree=0,
    )
    worst = 0
    fin = lambda x: x > -np.inf
    for t in range(150):
        I = int(rg.integers(2, 4))
        s = rand(rg, I, int(rg.integers(3, 7)), int(rg.integers(2, 7)), int(rg.integers(1, 4)), float(rg.choice([1e-3, 0.02, 0.1])))
        f = rg.uniform(0, 1.5, I)
        ct["models"] += 1
        C = [np.array(q, float) for q in itertools.product((0, 1), repeat=I)]
        Fv = {tuple(y): f @ y + s.V(y) for y in C}
        LB = {}
        for nd in itertools.product(((0, 1), (0, 0), (1, 1)), repeat=I):
            lo = np.array([q[0] for q in nd], float)
            hi = np.array([q[1] for q in nd], float)
            v, _ = inner(s, lo, hi, f=f)
            LB[nd] = v
            ct["nodes"] += 1
            ct["unb_nodes"] += not fin(v)
            for y in C:
                if (y >= lo).all() and (y <= hi).all() and fin(v):
                    st["relax"] = max(st["relax"], v - Fv[tuple(y)])
            if (lo == hi).all():
                st["leaf"] = max(st["leaf"], abs(v - Fv[tuple(lo)]))
        for nd, v in LB.items():
            for i in range(I):
                if nd[i] == (0, 1) and fin(v):
                    for z in ((0, 0), (1, 1)):
                        st["mono"] = max(st["mono"], v - LB[nd[:i] + (z,) + nd[i + 1 :]])
        U = np.inf
        L = [(tuple([(0, 1)] * I), -np.inf)]
        while L:
            nd, pb = L.pop()
            ct["tree"] += 1
            if all(a == b for a, b in nd):
                U = min(U, Fv[tuple(float(a) for a, b in nd)])
                continue
            b = max(pb, LB[nd])
            if b >= U:
                continue
            i = [k for k in range(I) if nd[k] == (0, 1)][0]
            L += [(nd[:i] + (z,) + nd[i + 1 :], b) for z in ((0, 0), (1, 1))]
        st["bb"] = max(st["bb"], abs(U - min(Fv.values())))
        lo, hi = np.zeros(I), np.ones(I)
        nf = {tuple(y): f @ y + inner(s, lo, hi, y, np.outer(y, y), fix=False)[0] for y in C}
        pick = min(nf, key=nf.get)
        ct["nofix_wrong"] += Fv[pick] > min(Fv.values()) + 1e-6
        for r in range(10):
            nd = [((0, 1), (0, 1), (0, 0), (1, 1))[rg.integers(4)] for _ in range(I)] if r % 5 else [(0, 1)] * I
            lo = np.array([q[0] for q in nd], float)
            hi = np.array([q[1] for q in nd], float)
            cs = [y for y in C if (y >= lo).all() and (y <= hi).all()]
            w = rg.dirichlet(np.ones(len(cs)) * 0.5) if r % 2 else np.eye(len(cs))[rg.integers(len(cs))]
            y = sum(a * b for a, b in zip(w, cs))
            Y = sum(a * np.outer(b, b) for a, b in zip(w, cs))
            v, _ = inner(s, lo, hi, y, Y)
            g = ruleval(s, lo, hi, y, Y)
            k = constval(s, lo, hi, y)
            mcv, _ = inner(s, lo, hi, y, Y, mc=True)
            ct["points"] += 1
            assert fin(v) == fin(g) and fin(k) == fin(mcv), (v, g, k, mcv)
            if fin(v):
                st["dual"] = max(st["dual"], abs(v - g) / (1 + abs(v)))
            else:
                ct["inf_points"] += 1
            if fin(k):
                st["const"] = max(st["const"], abs(k - mcv) / (1 + abs(k)))
                assert fin(v)
                st["order"] = max(st["order"], k - v)
                ct["strict_const"] += v > k + 1e-6
            else:
                ct["const_inf"] += 1
            if r % 2 == 0:
                d = direct_rule(s, lo, hi, y)
                ct["corners"] += 1
                assert fin(d) == fin(v)
                if fin(v):
                    st["direct"] = max(st["direct"], abs(d - v) / (1 + abs(v)))
                    ct["strict"] += v < s.V(y) - 1e-6
    return dict(
        problems=ct["models"],
        nodes=ct["nodes"],
        points=ct["points"],
        largest_violation_of_the_bound=st["relax"],
        largest_error_at_single_decisions=st["leaf"],
        largest_difference_of_the_two_sides=st["dual"],
        largest_difference_to_direct_rule=st["direct"],
        largest_difference_constant_rules=st["const"],
        largest_error_of_the_method=st["bb"],
        wrong_if_constraints_on_Y_are_left_out=int(ct["nofix_wrong"]),
    )
