"""Class B (one shared distribution): the standard formulation with a bound M or with indicator constraints, for comparison.

  min f'y + th + u0'L + sum_i U_i'W_i
  s.t. th + R_n'L >= sum_j eta_jn - r sum_j xi_jn                       for every scenario n
       eta_jn >= lam xi_jn - sum_i C_i (lam - c_ij)^+ y_i               for every lam in {c_1j, ..., c_Ij, p}
       W_i = y_i L, linearized with a bound M (McCormick) or, with M = "ind", by Gurobi indicator constraints;
                                              with M = "direct" the products are given to Gurobi as they are
       y binary, L >= 0.
Costs and multipliers are in units of 1000. With exclude_forbidden=True the constraints  p >= 0, sum p = 1, R p <= u0 + U y
are added, which exclude decisions with an empty ambiguity set (Section 4.1)."""

import time

import numpy as np
import scipy.sparse as sp

H = 1000.0


def build(pr, M, mccormick=True):
    """columns: y (I), th, L (m), W (I*m), eta (J*N). returns c,A,lo,up,lb,ub"""
    I, J, N, m = pr.I, pr.J, pr.N, len(pr.u0)
    oT = I
    oL = I + 1
    oW = oL + m
    oE = oW + I * m
    nv = oE + J * N
    R, lo, up = [], [], []
    INF = np.inf
    r = np.arange(N)
    a = sp.csr_matrix(pr.R.T)
    B = sp.csr_matrix((-np.ones(N * J), (np.tile(r, J), np.arange(J * N))), (N, J * N))
    R.append(sp.hstack([sp.csr_matrix((N, I)), sp.csr_matrix(np.ones((N, 1))), a, sp.csr_matrix((N, I * m)), B]))
    lo.append(-pr.r * pr.xi.sum(0) / H)
    up.append(np.full(N, INF))
    for j in range(J):  # xi is in the original units; many scenarios share a demand value, rows are kept per scenario
        lam = np.append(pr.c[j], pr.p)
        for l in lam:
            g = pr.C * np.maximum(l - pr.c[j], 0) / H
            k = np.where(g > 0)[0]
            n = len(k)
            Y = sp.csr_matrix((np.tile(g[k], N), (np.repeat(r, n), np.tile(k, N))), (N, I))
            E = sp.csr_matrix((np.ones(N), (r, j * N + r)), (N, J * N))
            R.append(sp.hstack([Y, sp.csr_matrix((N, 1 + m + I * m)), E]))
            lo.append(l * pr.xi[j] / H)
            up.append(np.full(N, INF))
    q = np.arange(I * m)
    i = q // m
    k = q % m
    S = lambda col, v=1.0: sp.csr_matrix((np.full(I * m, float(v)), (q, col)), (I * m, nv))
    R.append(S(oW + q) - S(oL + k))
    lo.append(np.full(I * m, -INF))
    up.append(np.zeros(I * m))
    if mccormick:
        R += [S(oW + q) - S(i, M), S(oW + q) - S(oL + k) - S(i, M)]
        lo += [np.full(I * m, -INF), np.full(I * m, -float(M))]
        up += [np.zeros(I * m), np.full(I * m, INF)]
    A = sp.vstack(R).tocsr()
    c = np.zeros(nv)
    c[:I] = pr.f / H
    c[oT] = 1
    c[oL:oW] = pr.u0
    c[oW:oE] = pr.U.T.ravel()
    lb = np.zeros(nv)
    lb[oT] = -INF
    lb[oE:] = 0
    ub = np.full(nv, INF)
    ub[:I] = 1
    if mccormick:
        ub[oL:oE] = M
    return c, A, np.concatenate(lo), np.concatenate(up), lb, ub, (oL, oW, m)


def build_with_distribution(pr, M, mccormick=True):
    """the standard formulation plus one distribution p that must satisfy the conditions at y:
    p >= 0, sum(p) = 1, R p <= u0 + U y. This excludes decisions with an empty ambiguity set."""
    c, A, lo, up, lb, ub, where = build(pr, M, mccormick)
    n0, N, m = len(c), pr.N, len(pr.u0)
    old = sp.hstack([A, sp.csr_matrix((A.shape[0], N))])
    total = sp.hstack([sp.csr_matrix((1, n0)), sp.csr_matrix(np.ones((1, N)))])
    Y = sp.hstack([sp.csr_matrix(-pr.U), sp.csr_matrix((m, n0 - pr.I))])
    moments = sp.hstack([Y, sp.csr_matrix(pr.R)])
    A2 = sp.vstack([old, total, moments]).tocsr()
    lo2 = np.concatenate([lo, [1.0], np.full(m, -np.inf)])
    up2 = np.concatenate([up, [1.0], pr.u0])
    return (
        np.concatenate([c, np.zeros(N)]),
        A2,
        lo2,
        up2,
        np.concatenate([lb, np.zeros(N)]),
        np.concatenate([ub, np.full(N, np.inf)]),
        where,
    )


def solve(pr, M, solver="highs", tl=600.0, threads=4, exclude_forbidden=False, builder=None, params=None):
    """solves the formulation with Gurobi or HiGHS; M is a number, 'ind' (indicator constraints), or 'direct' (the products
    y_i L_k stay in the objective, and Gurobi decides how to treat them). builder(pr, M, mccormick) builds another
    formulation with the same layout (class_c_standard_formulation); it may name the products as a fourth item of the last
    result: triples (decision i, column of the multiplier, column of the product). params: further Gurobi parameters."""
    ind, direct = M == "ind", M == "direct"
    c, A, lo, up, lb, ub, where = (builder or (build_with_distribution if exclude_forbidden else build))(
        pr, None if ind or direct else float(M), not (ind or direct)
    )
    oL, oW, m = where[:3]
    I = pr.I
    products = where[3] if len(where) > 3 else [(i, oL + k, oW + i * m + k) for i in range(I) for k in range(m)]
    t = time.time()
    nv = len(c)
    if solver == "gurobi":
        import gurobipy as gp

        e = gp.Env(empty=True)
        e.setParam("OutputFlag", 0)
        e.start()
        g = gp.Model(env=e)
        g.Params.TimeLimit = tl
        g.Params.Threads = threads
        g.Params.MIPGap = 1e-6
        for k, v in (params or {}).items():
            g.setParam(k, v)
        G = gp.GRB.INFINITY
        z = g.addMVar(
            nv,
            lb=np.where(np.isinf(lb), -G, lb),
            ub=np.where(np.isinf(ub), G, ub),
            obj=c,
            vtype=["B"] * I + ["C"] * (nv - I),
        )
        k = np.isfinite(up)
        if k.any():
            g.addMConstr(A[k], z, "<", up[k])
        k = np.isfinite(lo)
        g.addMConstr(A[k], z, ">", lo[k])
        if ind:
            v = z.tolist()
            for i, kl, kw in products:
                g.addGenConstrIndicator(v[i], False, v[kw] == 0.0)
                g.addGenConstrIndicator(v[i], True, v[kw] - v[kl] == 0.0)
        if direct:  # w = y_i L_k disappears: its cost goes to the product itself
            i, kl, kw = np.array(products).T
            Q = sp.csr_matrix((c[kw], (i, kl)), (nv, nv))
            linear = c.copy()
            linear[kw] = 0.0
            z[kw].UB = 0.0
            g.setObjective(linear @ z + z @ Q @ z)
        g.optimize()
        s = {2: "optimal", 8: "node_limit", 9: "time_limit"}.get(g.Status, "status_%d" % g.Status)
        ok = g.SolCount > 0
        return dict(
            status=s,
            val=g.ObjVal * H if ok else np.nan,
            bound=g.ObjBound * H,
            y=np.round(z.X[:I]) if ok else None,
            sec=time.time() - t,
            nodes=int(g.NodeCount),
            Lmax=z.X[oL:oW].max() if ok else np.nan,
            runtime=g.Runtime,
        )
    if ind or direct:
        raise SystemExit("indicator constraints and products in the objective need Gurobi")
    import highspy

    i32 = lambda a: np.asarray(a, np.int32)
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, time_limit=float(tl), mip_rel_gap=1e-6).items():
        h.setOptionValue(k, v)
    h.addVars(nv, lb, ub)
    h.changeColsCost(nv, i32(np.arange(nv)), c)
    h.addRows(A.shape[0], lo, up, A.nnz, i32(A.indptr[:-1]), i32(A.indices), A.data)
    h.changeColsIntegrality(I, i32(np.arange(I)), np.array([highspy.HighsVarType.kInteger] * I))
    h.run()
    S = highspy.HighsModelStatus
    s = h.getModelStatus()
    f = h.getInfo()
    x = np.array(h.getSolution().col_value)
    ok = f.primal_solution_status == 2
    return dict(
        status={S.kOptimal: "optimal", S.kTimeLimit: "time_limit"}.get(s, str(s)),
        val=f.objective_function_value * H if ok else np.nan,
        bound=f.mip_dual_bound * H,
        y=np.round(x[:I]) if ok else None,
        sec=time.time() - t,
        nodes=int(f.mip_node_count),
        Lmax=x[oL:oW].max() if ok else np.nan,
    )
