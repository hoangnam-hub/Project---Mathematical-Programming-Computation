"""Random test of Theorem 1 (loss of the standard relaxation), on 300 small nodes with fixed and free decisions.

Checked: (a) the scaled problem without M has the value 0 exactly if one distribution lies in the ambiguity sets of all decisions
of the node; (b) the relaxation without a bound is finite in exactly these cases; (c) for M = 10^2, 10^4, 10^6 the value of the
relaxation lies between -delta M + c2 and -delta M + c1, with the constants of the proof."""

import numpy as np

import class_b_model as bm

INF = bm.INF


def relaxation(P, M, scaled=False):
    """linear relaxation of the standard formulation at the node; M = None: no bound; scaled: costs and h set to zero"""
    I, N, m, Psi, b0, B, f, pieces, lo, hi = P
    nv, L = I + 1 + m + I * m, I + 1 + np.arange(m)
    W = lambda i: I + 1 + m + i * m + np.arange(m)
    c, lb, ub = np.zeros(nv), np.zeros(nv), np.full(nv, INF)
    c[:I], c[I], c[L] = 0.0 if scaled else f, 1.0, b0
    lb[I], lb[:I], ub[:I] = -INF, lo, hi
    if M is not None:
        ub[L] = M
    rows, rhs = [], []

    def add(entries, value):
        r = np.zeros(nv)
        for k, v in entries:
            r[k] += v
        rows.append(r)
        rhs.append(value)

    for n in range(N):
        for a, g in [(0.0, np.zeros(I))] if scaled else pieces[n]:
            add([(I, 1.0)] + list(zip(L, Psi[n])) + [(i, -g[i]) for i in range(I)], a)
    for i in range(I):
        c[W(i)] = B[i]
        if hi[i] == 0:
            ub[W(i)] = 0.0
        for k in range(m):
            w = W(i)[k]
            add([(L[k], 1.0), (w, -1.0)], 0.0)  # w <= L
            if lo[i] == 1:
                add([(w, 1.0), (L[k], -1.0)], 0.0)  # w = L
            if M is not None:
                add([(i, M), (w, -1.0)], 0.0)
                add([(w, 1.0), (L[k], -1.0), (i, -M)], -M)
    v, _ = bm.lp(c, np.array(rows), np.array(rhs), np.full(len(rhs), INF), lb, ub)
    return -np.inf if v is None else v


def draw(g):
    I, N, m = g.integers(1, 4), g.integers(2, 6), g.integers(1, 4)
    Psi, pi = g.integers(-3, 4, (N, m)).astype(float), g.dirichlet(np.ones(N))
    B, b0 = g.integers(-2, 3, (I, m)).astype(float), pi @ Psi + g.uniform(0, 2.5, m)
    f = g.uniform(0, 2, I)
    pieces = [[(g.uniform(-2, 4), -g.uniform(0, 2, I)) for _ in range(2)] for _ in range(N)]
    lo, hi = np.zeros(I), np.ones(I)
    for i in range(I):
        u = g.random()
        if I > 1 and u < 0.2:
            lo[i] = 1
        elif I > 1 and u < 0.4:
            hi[i] = 0
    if (lo == hi).all():
        lo[0], hi[0] = 0, 1
    return I, N, m, Psi, b0, B, f, pieces, lo, hi


def run_checks():
    g, common, wrong, nodes = np.random.default_rng(7), 0, 0, 300
    for _ in range(nodes):
        P = I, N, m, Psi, b0, B, f, pieces, lo, hi = draw(g)
        b = b0 + sum(lo[i] * B[i] + (hi[i] - lo[i]) * np.minimum(B[i], 0) for i in range(I))
        A = np.vstack([np.ones(N), Psi.T])
        exists = bm.lp(np.zeros(N), A, np.r_[1.0, np.full(m, -INF)], np.r_[1.0, b], np.zeros(N), np.full(N, INF))[0] is not None
        delta = -relaxation(P, 1.0, True)
        c1 = max(a + np.maximum(q, 0).sum() for p in pieces for a, q in p) + f.sum()
        c2 = min(a + np.minimum(q, 0).sum() for p in pieces for a, q in p)
        ok = exists == (delta < 1e-9) and exists == bool(np.isfinite(relaxation(P, None)))
        for M in (1e2, 1e4, 1e6):
            t = 1e-6 * max(1.0, delta * M)
            ok = ok and -delta * M + c2 - t <= relaxation(P, M) <= -delta * M + c1 + t
        common, wrong = common + exists, wrong + (not ok)
    return dict(nodes=nodes, with_a_common_distribution=common, without=nodes - common, violations_of_theorem_1=wrong)
