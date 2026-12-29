"""Two-stage robust problems with binary uncertainty (command "limits"; not in the paper).

   max over x in X = {x in {0,1}^p : A x <= beta}  of  Q(x) = min { (d0+D x)'v : W v >= h0+H x, v >= 0 }

The dual of Q has multipliers mu >= 0, and the objective contains the products x_i*mu. Two ways to treat them:
  product_bnb  U_i stands for x_i*mu; every dual constraint is multiplied by x_i, 1-x_i and beta-Ax. No bound.
  capped       McCormick inequalities with a bound M on mu, solved as a mixed-integer program.
enumerate_all checks both."""

import heapq
import itertools
import time

import highspy
import numpy as np
import scipy.sparse as sp

INF = highspy.kHighsInf
MS = highspy.HighsModelStatus
i32 = lambda a: np.asarray(a, np.int32)


class Prob:
    def __init__(s, W, h0, H, d0, D, A, beta, name=""):
        s.W, s.h0, s.H, s.d0, s.D, s.A, s.beta, s.name = (
            sp.csr_matrix(W),
            *map(lambda a: np.asarray(a, float), (h0, H, d0, D, A, beta)),
            name,
        )
        s.m, s.n = s.W.shape
        s.p = s.H.shape[1]
        s.h = None
        s.lps = 0

    def Q(s, x):
        """value of the recourse problem at a binary x"""
        if s.h is None:
            h = s.h = highspy.Highs()
            h.setOptionValue("output_flag", False)
            h.setOptionValue("threads", 1)
            h.addVars(s.n, np.zeros(s.n), np.full(s.n, INF))
            h.addRows(
                s.m, np.full(s.m, -INF), np.full(s.m, INF), s.W.nnz, i32(s.W.indptr[:-1]), i32(s.W.indices), s.W.data
            )
        s.h.changeColsCost(s.n, i32(np.arange(s.n)), s.d0 + s.D @ x)
        s.h.changeRowsBounds(s.m, i32(np.arange(s.m)), s.h0 + s.H @ x, np.full(s.m, INF))
        s.h.run()
        s.lps += 1
        st = s.h.getModelStatus()
        if st == MS.kInfeasible:
            return np.inf
        if st == MS.kUnboundedOrInfeasible:
            s.h.clearSolver()
            s.h.setOptionValue("presolve", "off")
            s.h.run()
            st = s.h.getModelStatus()
            s.h.setOptionValue("presolve", "choose")
            return np.inf if st == MS.kInfeasible else s._bad(st)
        return s.h.getInfo().objective_function_value if st == MS.kOptimal else s._bad(st)

    def _bad(s, st):
        raise RuntimeError("recourse problem: " + str(st))

    def points(s):
        for x in itertools.product((0.0, 1.0), repeat=s.p):
            if (s.A @ np.array(x) <= s.beta + 1e-9).all():
                yield np.array(x)


def enumerate_all(P):
    t = time.time()
    v = [(P.Q(x), tuple(x)) for x in P.points()]
    b = max(v)
    return dict(val=b[0], x=np.array(b[1]), low=min(v)[0], n=len(v), sec=time.time() - t)


def lp_product(P):
    m, n, p, q = P.m, P.n, P.p, len(P.beta)
    prs = list(itertools.combinations(range(p), 2))
    np_ = len(prs)
    Yc = np.zeros((p, p), int)
    for k, (a, b) in enumerate(prs):
        Yc[a, b] = Yc[b, a] = p + k
    Yc[np.arange(p), np.arange(p)] = np.arange(p)
    om = p + np_
    oU = om + m
    nv = oU + p * m
    I_ = lambda k: sp.identity(k, format="csr")
    WT = P.W.T.tocsr()
    D = P.D
    d0 = P.d0[:, None]
    X = sp.csr_matrix((np.ones(p), (np.arange(p), np.arange(p))), (p, nv))
    Mu = sp.csr_matrix((np.ones(m), (np.arange(m), om + np.arange(m))), (m, nv))
    U = [sp.csr_matrix((np.ones(m), (np.arange(m), oU + i * m + np.arange(m))), (m, nv)) for i in range(p)]
    Y = [sp.csr_matrix((np.ones(p), (np.arange(p), Yc[i])), (p, nv)) for i in range(p)]
    Ds = sp.csr_matrix(D)
    R, lo, up = [], [], []

    def add(M, l, u):
        R.append(sp.csr_matrix(M))
        lo.append(np.broadcast_to(l, M.shape[0]).astype(float))
        up.append(np.broadcast_to(u, M.shape[0]).astype(float))

    for i in range(p):
        add(Mu - U[i], 0.0, INF)  # V_i = mu-U_i >= 0 (rows first: fixed to 0 when x_i=1)
    add(WT @ Mu - Ds @ X, -INF, P.d0)
    one = [sp.csr_matrix(d0) @ X[i] for i in range(p)]
    for i in range(p):
        add(WT @ U[i] - one[i] - Ds @ Y[i], -INF, 0.0)
        add(WT @ (Mu - U[i]) + one[i] - Ds @ (X - Y[i]), -INF, P.d0)
    if np_:
        a = np.array([k[0] for k in prs])
        b = np.array([k[1] for k in prs])
        e = np.arange(np_)
        S = lambda c: sp.csr_matrix((np.ones(np_), (e, c)), (np_, nv))
        add(S(p + e) - S(a), -INF, 0.0)
        add(S(p + e) - S(b), -INF, 0.0)
        add(S(p + e) - S(a) - S(b), -1.0, INF)
    for r in range(q):
        ar = sp.csr_matrix(P.A[r][None])
        be = P.beta[r]
        add(ar @ X, -INF, be)
        G = be * Mu - sum((P.A[r, i] * U[i] for i in range(p) if P.A[r, i]), 0 * Mu)
        add(G, 0.0, INF)
        for i in range(p):
            add(ar @ Y[i] - be * X[i], -INF, 0.0)
            add(ar @ (X - Y[i]) + be * X[i], -INF, be)
        add(
            WT @ G
            - be * (Ds @ X)
            + sum((P.A[r, i] * (one[i] + Ds @ Y[i]) for i in range(p) if P.A[r, i]), 0 * (Ds @ X)),
            -INF,
            be * P.d0,
        )
    A = sp.vstack(R).tocsr()
    A.eliminate_zeros()
    c = np.zeros(nv)
    c[om : om + m] = P.h0
    c[oU:] = P.H.T.ravel()
    h = highspy.Highs()
    [
        h.setOptionValue(k, v)
        for k, v in dict(
            output_flag=False,
            threads=1,
            solver="simplex",
            presolve="off",
            dual_simplex_cost_perturbation_multiplier=0.0,
        ).items()
    ]
    ub = np.full(nv, INF)
    ub[:om] = 1
    h.addVars(nv, np.zeros(nv), ub)
    h.changeColsCost(nv, i32(np.arange(nv)), c)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addRows(A.shape[0], np.concatenate(lo), np.concatenate(up), A.nnz, i32(A.indptr[:-1]), i32(A.indices), A.data)
    return h, oU, A.shape


def product_bnb(P, tl=300, eps=1e-6):
    t0 = time.time()
    h, oU, shape = lp_product(P)
    m, p = P.m, P.p
    build = time.time() - t0
    best, xb = -np.inf, None
    cache = {}

    def tryx(x):
        nonlocal best, xb
        x = np.round(x)
        k = tuple(x)
        if k in cache or (P.A @ x > P.beta + 1e-9).any():
            return
        cache[k] = v = P.Q(x)
        if v > best:
            best, xb = v, x.copy()

    def node(lo, hi):
        h.changeColsBounds(p, i32(np.arange(p)), lo, hi)
        u = np.full((p, m), INF)
        u[hi < 0.5] = 0
        h.changeColsBounds(p * m, i32(oU + np.arange(p * m)), np.zeros(p * m), u.ravel())
        r = np.full((p, m), INF)
        r[lo > 0.5] = 0
        h.changeRowsBounds(p * m, i32(np.arange(p * m)), np.zeros(p * m), r.ravel())
        h.setOptionValue("time_limit", h.getRunTime() + max(tl - (time.time() - t0), 0.1))
        h.run()
        s = h.getModelStatus()
        if s == MS.kOptimal:
            return h.getInfo().objective_function_value, np.array(h.getSolution().col_value)[:p]
        if s in (MS.kUnbounded, MS.kUnboundedOrInfeasible):
            return np.inf, None
        if s == MS.kInfeasible:
            return -np.inf, None
        return np.inf, None

    tryx(np.zeros(p))
    heap = [(-np.inf, 0, np.zeros(p), np.ones(p))]
    ct = nodes = 0
    root = None
    status = "optimal"
    while heap:
        if time.time() - t0 > tl:
            status = "time_limit"
            break
        b, _, lo, hi = heapq.heappop(heap)
        b = -b
        if b <= best + eps * max(1, abs(best)) and best > -np.inf:
            continue
        nodes += 1
        if (lo == hi).all():
            tryx(lo)
            continue
        v, x = node(lo, hi)
        v = min(v, b)
        if root is None:
            root = v
        if x is not None:
            y = np.zeros(p)
            for i in np.argsort(-x):
                y[i] = x[i] > 1e-6
                if (P.A @ y > P.beta + 1e-9).any():
                    y[i] = 0
            tryx(y)
        if v <= best + eps * max(1, abs(best)):
            continue
        fr = np.where(hi > lo)[0]
        i = fr[0] if x is None else fr[np.argmax(np.minimum(x[fr], 1 - x[fr]))]
        for z in (1.0, 0.0):
            l, u = lo.copy(), hi.copy()
            l[i] = u[i] = z
            if (np.minimum(P.A * l, P.A * u).sum(1) <= P.beta + 1e-9).all():
                ct += 1
                heapq.heappush(heap, (-v, ct, l, u))
    return dict(val=best, x=xb, root=root, nodes=nodes, sec=time.time() - t0, build=build, status=status, size=shape)


def _milp(c, A, lo, up, lb, ub, nint, tl, solver, ind=None):
    """maximise c'z, first nint variables binary"""
    A = sp.csr_matrix(A)
    t = time.time()
    if solver == "gurobi":
        import gurobipy as gp

        e = gp.Env(empty=True)
        e.setParam("OutputFlag", 0)
        e.start()
        g = gp.Model(env=e)
        g.Params.TimeLimit = tl
        g.Params.Threads = 2
        g.Params.MIPGap = 1e-6
        z = g.addMVar(
            len(c),
            lb=lb,
            ub=np.where(np.isinf(ub), gp.GRB.INFINITY, ub),
            vtype=["B"] * nint + ["C"] * (len(c) - nint),
        )
        g.setObjective(c @ z, gp.GRB.MAXIMIZE)
        f = np.isfinite(up)
        k = np.isfinite(lo)
        if f.any():
            g.addMConstr(A[f], z, "<", up[f])
        if k.any():
            g.addMConstr(A[k], z, ">", lo[k])
        if ind:
            ind(g, z)
        g.optimize()
        s = {2: "optimal", 9: "time_limit", 5: "unbounded", 4: "unbounded", 3: "infeasible"}.get(
            g.Status, str(g.Status)
        )
        return (
            s,
            (g.ObjVal if g.SolCount else None),
            (z.X[:nint] if g.SolCount else None),
            time.time() - t,
            int(g.NodeCount),
        )
    h = highspy.Highs()
    [
        h.setOptionValue(k, v)
        for k, v in dict(output_flag=False, threads=1, time_limit=float(tl), mip_rel_gap=1e-6).items()
    ]
    h.addVars(len(c), lb, ub)
    h.changeColsCost(len(c), i32(np.arange(len(c))), c)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addRows(A.shape[0], lo, up, A.nnz, i32(A.indptr[:-1]), i32(A.indices), A.data)
    h.changeColsIntegrality(nint, i32(np.arange(nint)), np.array([highspy.HighsVarType.kInteger] * nint))
    h.run()
    s = h.getModelStatus()
    inf = h.getInfo()
    x = np.array(h.getSolution().col_value)
    return (
        {MS.kOptimal: "optimal", MS.kTimeLimit: "time_limit"}.get(s, str(s)),
        (inf.objective_function_value if len(x) else None),
        (x[:nint] if len(x) else None),
        time.time() - t,
        int(inf.mip_node_count),
    )


def capped(P, M, tl=300, solver="highs"):
    """McCormick with cap M on every multiplier, one product per (i,row) with H nonzero"""
    r, i = np.nonzero(P.H)
    k = len(r)
    m, p = P.m, P.p
    nv = p + m + k
    e = np.arange(k)
    S = lambda c, v=1.0: sp.csr_matrix((np.full(k, v), (e, c)), (k, nv))
    X = sp.hstack([sp.identity(p), sp.csr_matrix((p, m + k))]).tocsr()
    Mu = sp.hstack([sp.csr_matrix((m, p)), sp.identity(m), sp.csr_matrix((m, k))]).tocsr()
    A = sp.vstack(
        [
            P.W.T @ Mu - sp.csr_matrix(P.D) @ X,
            sp.csr_matrix(P.A) @ X,
            S(p + m + e) - S(i, M),
            S(p + m + e) - S(p + r),
            S(p + r) - S(p + m + e) + S(i, M),
        ]
    )
    up = np.concatenate([P.d0, P.beta, np.zeros(k), np.zeros(k), np.full(k, M)])
    c = np.concatenate([np.zeros(p), P.h0, P.H[r, i]])
    ub = np.concatenate([np.ones(p), np.full(m, M), np.full(k, M)])
    s, v, x, t, n = _milp(c, A, np.full(len(up), -INF), up, np.zeros(nv), ub, p, tl, solver)
    return dict(status=s, val=v, x=x, sec=t, nodes=n)


def random_problem(rg, p, m, n, k, slack=True, obj=True):
    """random recourse problem; uncertainty in the right-hand side and, if obj, in the cost"""
    W = rg.normal(0, 1, (m, n)) * (rg.random((m, n)) < 0.7)
    D = rg.normal(0, 1, (n, p)) * (rg.random((n, p)) < 0.5) * obj
    d0 = rg.uniform(0.05, 2, n) - np.minimum(D, 0).sum(1)
    h0 = rg.normal(0, 1, m)
    H = rg.normal(0, 1.5, (m, p)) * (rg.random((m, p)) < 0.6)
    if slack:
        W = np.hstack([W, np.eye(m)])
        d0 = np.r_[d0, rg.uniform(5, 20, m)]
        D = np.vstack([D, np.zeros((m, p))])
    return Prob(W, h0, H, d0, D, np.ones((1, p)), [k], "random")


def facility(rg, I, J, k, pen=None):
    """J open facilities, up to k fail; I customers are reassigned; unserved demand costs pen per unit"""
    a = rg.uniform(0, 100, (I, 2))
    b = rg.uniform(0, 100, (J, 2))
    c = np.sqrt(((a[:, None] - b[None]) ** 2).sum(2))
    dem = rg.uniform(5, 35, I)
    C = np.full(J, 1.6 * dem.sum() / J)
    pen = pen or 300.0
    n = I * J + I
    col = lambda i, j: i * J + j
    R, h0, H = [], [], []
    for i in range(I):
        r = np.zeros(n)
        r[i * J : (i + 1) * J] = 1
        r[I * J + i] = 1
        R.append(r)
        h0.append(dem[i])
        H.append(np.zeros(J))
    for j in range(J):
        r = np.zeros(n)
        r[[col(i, j) for i in range(I)]] = -1
        R.append(r)
        h0.append(-C[j])
        e = np.zeros(J)
        e[j] = C[j]
        H.append(e)
    return Prob(
        np.array(R),
        h0,
        np.array(H),
        np.r_[c.ravel(), np.full(I, pen)],
        np.zeros((n, J)),
        np.ones((1, J)),
        [k],
        "facility",
    )


def network(rg, V, E, k, pen=200.0):
    """transport between supply and demand nodes; up to k edges fail; unmet demand costs pen per unit"""
    pos = rg.uniform(0, 100, (V, 2))
    perm = rg.permutation(V)
    ed = {(min(perm[t], perm[t + 1]), max(perm[t], perm[t + 1])) for t in range(V - 1)}
    E = min(E, V * (V - 1) // 2)
    while len(ed) < E:
        a, b = sorted(rg.choice(V, 2, False))
        ed.add((a, b))
    ed = sorted(ed)
    b = rg.uniform(-10, 10, V)
    b -= b.mean()
    cap = rg.uniform(8, 25, E)
    L = [np.linalg.norm(pos[u] - pos[v]) for u, v in ed]
    n = 2 * E + V
    R, h0, H = [], [], []  # b>0: demand
    for v in range(V):  # inflow - outflow + unmet >= demand (free disposal of supply)
        r = np.zeros(n)
        r[2 * E + v] = 1
        for e, (a, c) in enumerate(ed):
            if v == c:
                r[2 * e] += 1
                r[2 * e + 1] -= 1
            if v == a:
                r[2 * e] -= 1
                r[2 * e + 1] += 1
        R.append(r)
        h0.append(b[v])
        H.append(np.zeros(E))
    for e in range(E):
        r = np.zeros(n)
        r[2 * e] = r[2 * e + 1] = -1
        R.append(r)
        h0.append(-cap[e])
        q = np.zeros(E)
        q[e] = cap[e]
        H.append(q)
    return Prob(
        np.array(R),
        h0,
        np.array(H),
        np.r_[np.repeat(L, 2), np.full(V, pen)],
        np.zeros((n, E)),
        np.ones((1, E)),
        [k],
        "network",
    )
