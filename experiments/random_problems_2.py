"""Random test 2: 200 random problems with two facilities, for many of which the root node has no affine rule although every
decision is allowed. The linear program must be unbounded exactly when no rule exists, and branching must still give the
enumerated optimum. A second, separate implementation of the product formulation."""

import itertools

import numpy as np
from scipy.optimize import linprog


def V(a, g, Psi, b, B, y):
    r = linprog(-(a + g @ y).max(1), A_ub=Psi, b_ub=b + B @ y, A_eq=np.ones((1, len(a))), b_eq=[1], method="highs")
    assert r.status == 0, "empty"
    return -r.fun


def LB(a, g, Psi, b, B, f, lo, hi):
    N, Q, I = g.shape
    m = len(b)
    D = 1 + m
    rho = np.vstack([np.ones(N), Psi]).T
    nv = I + I * I + D * (1 + 2 * I)
    y = lambda i: i
    Y = lambda i, k: I + I * i + k
    T = I + I * I
    W = lambda i: T + D * (1 + i)
    Z = lambda i: T + D * (1 + I + i)
    c = np.zeros(nv)
    c[:I] = f
    c[T] = 1
    c[T + 1 : T + D] = b
    for i in range(I):
        c[W(i) + 1 : W(i) + D] = B[:, i]
    A, bb, E, e = [], [], [], []
    z = lambda: np.zeros(nv)
    for i in range(I):
        r = z()
        r[Y(i, i)] = 1
        r[y(i)] -= 1
        E.append(r)
        e.append(0)
        for k in range(I):
            r = z()
            r[Y(i, k)] = 1
            r[y(i)] -= 1
            A.append(r)
            bb.append(0)
            r = z()
            r[Y(i, k)] -= 1
            r[y(i)] += 1
            r[y(k)] += 1
            A.append(r)
            bb.append(1)
            if i < k:
                r = z()
                r[Y(i, k)] = 1
                r[Y(k, i)] = -1
                E.append(r)
                e.append(0)
        for d in range(D):
            r = z()
            r[W(i) + d] = r[Z(i) + d] = 1
            r[T + d] = -1
            E.append(r)
            e.append(0)
    for n in range(N):
        for q in range(Q):
            aa, gg = a[n, q], g[n, q]
            r = z()
            r[T : T + D] = -rho[n]
            r[:I] = gg
            A.append(r)
            bb.append(-aa)
            for i in range(I):
                r = z()
                r[W(i) : W(i) + D] = -rho[n]
                r[[Y(i, k) for k in range(I)]] = gg
                r[y(i)] += aa
                A.append(r)
                bb.append(0)
                r = z()
                r[Z(i) : Z(i) + D] = -rho[n]
                r[[Y(i, k) for k in range(I)]] = -gg
                r[:I] += gg
                r[y(i)] -= aa
                A.append(r)
                bb.append(-aa)
    bd = [(lo[i], hi[i]) for i in range(I)] + [(0, 1)] * (I * I) + [(None, None) if d == 0 else (0, None) for _ in range(1 + 2 * I) for d in range(D)]
    for i in range(I):
        for d in range(D):
            if hi[i] == 0:
                bd[W(i) + d] = (0, 0)
            if lo[i] == 1:
                bd[Z(i) + d] = (0, 0)
    kw = dict(A_ub=np.array(A), b_ub=bb, A_eq=np.array(E), b_eq=e, bounds=bd, method="highs")
    r = linprog(c, **kw)
    if r.status == 0:
        return r.fun
    assert linprog(0 * c, **kw).status == 0, "formulation infeasible"
    return -np.inf


def rule_exists(Psi, b, B, I):
    N = Psi.shape[1]
    A, bb, E, e = [], [], [], []
    for q in itertools.product((0.0, 1.0), repeat=I):
        S = np.hstack([np.eye(N)] + [t * np.eye(N) for t in q])
        A += [-S, Psi @ S]
        bb += [np.zeros(N), b + B @ np.array(q)]
        E.append(S.sum(0))
        e.append(1)
    return (
        linprog(
            np.zeros(N * (I + 1)),
            A_ub=np.vstack(A),
            b_ub=np.concatenate(bb),
            A_eq=np.array(E),
            b_eq=e,
            bounds=[(None, None)] * (N * (I + 1)),
            method="highs",
        ).status
        == 0
    )


def bb(a, g, Psi, b, B, f):
    I = len(f)
    U = np.inf
    L = [(np.zeros(I), np.ones(I), -np.inf)]
    n = 0
    while L:
        lo, hi, p = L.pop()
        n += 1
        if (lo == hi).all():
            U = min(U, f @ lo + V(a, g, Psi, b, B, lo))
            continue
        v = max(p, LB(a, g, Psi, b, B, f, lo, hi))
        if v >= U:
            continue
        i = np.where(hi > lo)[0][0]
        for z in (0.0, 1.0):
            l, h = lo.copy(), hi.copy()
            l[i] = h[i] = z
            L.append((l, h, v))
    return U, n


def case(c1, c2, c3, a, g, f):
    Psi = np.array([[0, 1.0], [0, 1.0], [0, -1.0]])
    b = np.array([1, 1, -1.0])
    B = np.array([[-c1, 0], [0, -c2], [c3, c3]])
    Fs = [f @ np.array(y) + V(a, g, Psi, b, B, np.array(y, float)) for y in itertools.product((0, 1), repeat=2)]
    return LB(a, g, Psi, b, B, f, np.zeros(2), np.ones(2)), rule_exists(Psi, b, B, 2), bb(a, g, Psi, b, B, f), min(Fs), Fs


def run_checks():
    rg = np.random.default_rng(3)
    k = u = 0
    bad = 0.0
    for t in range(200):
        c1, c2 = rg.uniform(0.3, 0.95, 2)
        q = case(c1, c2, max(c1, c2) * rg.uniform(1, 1.3), rg.normal(0, 1, (2, 2)), rg.normal(0, 1, (2, 2, 2)), rg.uniform(0, 0.6, 2))
        k += 1
        u += q[0] == -np.inf
        assert (q[0] > -np.inf) == q[1]
        bad = max(bad, abs(q[2][0] - q[3]))
    return dict(problems=k, root_without_rule=int(u), largest_error_of_the_method=bad)
