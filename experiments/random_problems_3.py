"""Random test 3: 400 random problems in which some or all decisions may be forbidden (Section 3.2).

beta      the simple bound of the lemma;   has_rule  is there an affine rule on the box?
product   the full product formulation;    bnb       the extended method (splitting until each part has a rule)"""

import heapq
import itertools

import numpy as np
from scipy.optimize import linprog

INF = np.inf


def rand(seed):
    g = np.random.default_rng(seed)
    I = int(g.integers(2, 5))
    N = int(g.integers(3, 7))
    m = int(g.integers(2, 6))
    pieces = [[(g.uniform(0, 10), -g.uniform(0, 3, I)) for q in range(int(g.integers(1, 4)))] for n in range(N)]  # g<=0: monotone
    psi = g.uniform(-1, 1, (N, m))
    B = g.uniform(-0.5, 0.5, (m, I))
    p0 = g.dirichlet(np.ones(N))
    b = p0 @ psi + g.uniform(-0.15, 0.3, m)
    return dict(I=I, N=N, m=m, pieces=pieces, psi=psi, B=B, b=b, f=g.uniform(0, 1.5, I))


h = lambda P, y: np.array([max(a + gg @ y for a, gg in pc) for pc in P["pieces"]])


def F(P, y):
    r = linprog(-h(P, y), A_ub=P["psi"].T, b_ub=P["b"] + P["B"] @ y, A_eq=np.ones((1, P["N"])), b_eq=[1], bounds=(0, None))
    return P["f"] @ y - r.fun if r.status == 0 else INF


def box(l, u):
    return [np.array(z, float) for z in itertools.product(*[sorted({l[i], u[i]}) for i in range(len(l))])]


def beta(P, l, u):  # simple bound
    N, I, m = P["N"], P["I"], P["m"]
    r = linprog(
        np.r_[h(P, u), P["f"]],
        A_ub=np.c_[P["psi"].T, -P["B"]],
        b_ub=P["b"],
        A_eq=np.r_[np.ones(N), np.zeros(I)][None],
        b_eq=[1],
        bounds=[(0, None)] * N + list(zip(l, u)),
    )
    return r.fun if r.status == 0 else INF


def has_rule(P, l, u):  # coefficients of an affine rule, conditions imposed at every vertex of the box
    N, I = P["N"], P["I"]
    V = box(l, u)
    free = [i for i in range(I) if l[i] < u[i]]
    nf = len(free)
    nv = N * (2 * nf)
    Au = []
    bu = []
    Ae = []
    be = []
    for y in V:
        fe = np.r_[[y[i] for i in free], [1 - y[i] for i in free]]
        M = np.kron(np.eye(N), fe[None])  # pi = M x
        Au.append(P["psi"].T @ M)
        bu.append(P["b"] + P["B"] @ y)
        Ae.append(np.ones(N) @ M)
        be.append(1)
    r = linprog(np.zeros(nv), A_ub=np.vstack(Au), b_ub=np.concatenate(bu), A_eq=np.vstack(Ae), b_eq=be, bounds=(0, None))
    return r.status == 0


def product(P, l, u):  # full product formulation; returns (value, y) or (-inf, None)
    I, N, m = P["I"], P["N"], P["m"]
    K = 1 + m
    prs = list(itertools.combinations(range(I), 2))
    nv = I + len(prs) + K + 2 * I * K
    Y = lambda i, k: i if i == k else I + prs.index((min(i, k), max(i, k)))
    T0 = I + len(prs)
    W = lambda i: np.arange(T0 + K + i * K, T0 + K + (i + 1) * K)
    Z = lambda i: np.arange(T0 + K + I * K + i * K, T0 + K + I * K + (i + 1) * K)
    Th = np.arange(T0, T0 + K)
    lb = np.full(nv, 0.0)
    ub = np.full(nv, INF)
    ub[:T0] = 1
    lb[:I] = l
    ub[:I] = u
    lb[Th[0]] = -INF
    for i in range(I):
        lb[W(i)[0]] = lb[Z(i)[0]] = -INF
        if u[i] < 0.5:
            lb[W(i)] = ub[W(i)] = 0
        if l[i] > 0.5:
            lb[Z(i)] = ub[Z(i)] = 0
    Au = []
    bu = []
    Ae = []
    be = []

    def row():
        return np.zeros(nv)

    for i, k in prs:
        q = Y(i, k)
        for a in (i, k):
            r = row()
            r[q] = 1
            r[a] = -1
            Au.append(r)
            bu.append(0)
        r = row()
        r[q] = -1
        r[i] = 1
        r[k] = 1
        Au.append(r)
        bu.append(1)
    for i in range(I):
        for c in range(K):
            r = row()
            r[W(i)[c]] = 1
            r[Z(i)[c]] = 1
            r[Th[c]] = -1
            Ae.append(r)
            be.append(0)
    for n in range(N):
        rho = np.r_[1, P["psi"][n]]
        for a, g in P["pieces"][n]:
            r = row()
            r[Th] = -rho
            r[:I] += g
            Au.append(r)
            bu.append(-a)
            for i in range(I):
                r = row()
                r[W(i)] = -rho
                r[i] += a
                for k in range(I):
                    r[Y(i, k)] += g[k]
                Au.append(r)
                bu.append(0)
                r = row()
                r[Z(i)] = -rho
                r[i] += -a
                for k in range(I):
                    r[k] += g[k]
                    r[Y(i, k)] -= g[k]
                Au.append(r)
                bu.append(-a)
    c = np.zeros(nv)
    c[:I] = P["f"]
    c[Th] = np.r_[1, P["b"]]
    for i in range(I):
        c[W(i)[1:]] = P["B"][:, i]
    r = linprog(c, A_ub=np.array(Au), b_ub=bu, A_eq=np.array(Ae), b_eq=be, bounds=np.c_[lb, ub], method="highs")
    if r.status == 0:
        return r.fun, r.x[:I]
    assert r.status in (2, 3, 4), r.status
    return -INF, None


def bnb(P):
    I = P["I"]
    U = INF
    heap = [(-INF, 0, np.zeros(I), np.ones(I), False)]
    ct = 0
    nodes = 0
    while heap:
        v, _, l, u, rule = heapq.heappop(heap)
        if v >= U - 1e-9 or v == INF:
            continue
        nodes += 1
        if (l == u).all():
            U = min(U, F(P, l))
            continue
        y = None
        if not rule:
            v = max(v, beta(P, l, u))
            if v >= U - 1e-9 or v == INF:
                continue
            rule = has_rule(P, l, u)
        if rule:
            q, y = product(P, l, u)
            assert q > -INF
            v = max(v, q)
            U = min(U, F(P, np.round(y)))
            if v >= U - 1e-9:
                continue
        sc = np.where(u > l, np.minimum(y, 1 - y) + 1e-3 if y is not None else 1, -1)
        i = int(np.argmax(sc))
        for z in (0.0, 1.0):
            a, b = l.copy(), u.copy()
            a[i] = b[i] = z
            ct += 1
            heapq.heappush(heap, (v, ct, a, b, rule))
    return U, nodes


def run_checks():
    S = dict(
        problems=0,
        with_empty=0,
        all_empty=0,
        nodes=0,
        beta_viol=0,
        beta_inf_wrong=0,
        rule_mismatch=0,
        forbidden_nodes=0,
        forbidden_but_finite=0,
        norule_all_allowed=0,
        valid_viol=0,
        bnb_wrong=0,
    )
    g = np.random.default_rng(7)
    for seed in range(400):
        P = rand(seed)
        I = P["I"]
        vals = {tuple(y): F(P, y) for y in box(np.zeros(I), np.ones(I))}
        S["problems"] += 1
        nempty = sum(v == INF for v in vals.values())
        S["with_empty"] += 0 < nempty < len(vals)
        S["all_empty"] += nempty == len(vals)
        nodes = [(np.zeros(I), np.ones(I))]
        for t in range(6):
            fx = g.integers(0, 3, I)
            l = np.where(fx == 1, 1.0, 0.0)
            u = np.where(fx == 0, 0.0, 1.0)
            if (l < u).any():
                nodes.append((l, u))
        for l, u in nodes:
            S["nodes"] += 1
            mv = min(vals[tuple(y)] for y in box(l, u))
            bt = beta(P, l, u)
            S["beta_viol"] += bt > mv + 1e-8
            S["beta_inf_wrong"] += bt == INF and mv < INF
            hr = has_rule(P, l, u)
            q, _ = product(P, l, u)
            S["rule_mismatch"] += hr != (q > -INF)
            S["valid_viol"] += q > mv + 1e-7
            anyf = any(vals[tuple(y)] == INF for y in box(l, u))
            S["forbidden_nodes"] += anyf
            S["forbidden_but_finite"] += anyf and q > -INF
            S["norule_all_allowed"] += (not anyf) and (not hr)
        U, _ = bnb(P)
        m = min(vals.values())
        S["bnb_wrong"] += not ((U == INF and m == INF) or abs(U - m) < 1e-7)
    return dict(
        problems=S["problems"],
        some_decisions_forbidden=S["with_empty"],
        all_decisions_forbidden=S["all_empty"],
        nodes=S["nodes"],
        simple_bound_violated=S["beta_viol"],
        simple_bound_wrongly_infinite=S["beta_inf_wrong"],
        rule_test_and_program_disagree=S["rule_mismatch"],
        bound_violated=S["valid_viol"],
        finite_bound_with_forbidden_decision=S["forbidden_but_finite"],
        method_wrong=S["bnb_wrong"],
    )
