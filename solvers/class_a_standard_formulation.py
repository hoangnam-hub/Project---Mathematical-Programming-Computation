"""Class A (separate sites): the standard big-M formulation, for comparison.

The dual of every inner problem is written out, and the products of decisions and multipliers are replaced by McCormick
inequalities with a bound ("cap") on the multipliers, or by indicator constraints.

BOUNDS THAT ARE VALID (certified_caps). Fix a site and a decision, let m be the pair of moment targets and v(m) the worst
case. An optimal dual solution (alpha, delta, gamma) at m stays feasible at every other pair m', so by weak duality
  v(m') <= v(m) + delta (mu' - mu) + gamma (S' - S).
A step of length rho1 against the sign of delta, or rho2 against the sign of gamma, that keeps the targets attainable for
every decision therefore gives |delta| <= (v(m)-v(m'))/rho1 and |gamma| <= (v(m)-v(m'))/rho2; the cost range bounds v.

METHOD NAMES: "M=100", "M=1e6", ... one number for all multipliers; "cert_site" valid bounds per site; "cert_uniform" the
largest valid bound for all sites; "indicator" indicator constraints (Gurobi only); "direct" the products of a binary
variable and a multiplier are given to Gurobi as they are, without a bound (Gurobi only)."""

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

import class_a_model as kt

INF = np.inf


def certified_caps(inst, variant):
    """Per-site bounds Md[j] >= |delta_j| and Mg[j] >= |gamma_j| that hold for every optimal dual
    solution of the inner problem of site j and every y in {0,1}^I (derivation in the header).
    Returns Md, Mg, rho1, rho2."""
    d = inst["d"]
    d1, dK, h = float(d[0]), float(d[-1]), float(np.diff(d).max())
    r_in = inst["r"] if variant == "in" else 0.0
    mubar, var_bar = inst["mubar"], inst["sigbar"] ** 2
    mu_min, mu_max = mubar, mubar * (1.0 + inst["lam_mu"].sum(axis=1))  # range of mu_j(y) over y
    v_min, v_max = var_bar * (1.0 - inst["lam_sig"].sum(axis=1)), var_bar  # range of sig2_j(y) over y
    G_min = np.minimum((mu_min - d1) * (dK - mu_min), (mu_max - d1) * (dK - mu_max))
    a = v_min - h**2 / 4.0
    # (mu +- rho1, S) stays in the moment set:  rho1^2 + 2 mu rho1 + h^2/4 <= sig2  (lower boundary),
    # sig2 <= (mu - d1)(dK - mu) - rho1 (d1 + dK)  (upper chord),  d1 <= mu -+ rho1 <= dK.
    rho1 = np.minimum.reduce(
        [-mu_max + np.sqrt(mu_max**2 + np.maximum(a, 0.0)), (G_min - v_max) / (d1 + dK), mu_min - d1, dK - mu_max]
    )
    # (mu, S +- rho2) stays in the moment set:  rho2 <= sig2 - h^2/4  and  rho2 <= (mu - d1)(dK - mu) - sig2.
    rho2 = np.minimum(a, G_min - v_max)
    if not ((rho1 > 0).all() and (rho2 > 0).all()):
        raise RuntimeError(
            "no interior margin for some site: the moment targets touch the boundary of the moment set"
        )
    cmin = inst["c"].min(axis=0)
    span = (inst["p"] - cmin) * mu_max
    return span / rho1 + np.abs(cmin - r_in), span / rho2, rho1, rho2


def build_model(inst, variant, Md, Mg, linearize="mccormick"):
    """McCormick MILP with per-site caps Md[j] (delta1, delta2) and Mg[j] (gamma1, gamma2). With
    linearize='indicator' no cap is used: 0 <= w <= eta stays as linear rows, and the two rows that
    need a cap are returned as indicator triples (z, w, eta): z = 0 -> w <= 0, z = 1 -> w >= eta."""
    nI, nJ, K = inst["nI"], inst["nJ"], inst["K"]
    c, f, C, p, r, d = inst["c"], inst["f"], inst["C"], inst["p"], inst["r"], inst["d"]
    mubar, sigbar, lam_mu, lam_sig = inst["mubar"], inst["sigbar"], inst["lam_mu"], inst["lam_sig"]
    ind = linearize == "indicator"
    r_in = r if variant == "in" else 0.0
    yobj, const = f.copy(), 0.0
    if variant == "out":
        yobj = yobj - r * (mubar[:, None] * lam_mu).sum(axis=0)
        const = -r * mubar.sum()
    m = kt.LinModel()
    indicators = []
    y = [m.var(0.0, 1.0, True, yobj[i]) for i in range(nI)]
    pairs = [(l, q) for l in range(nI) for q in range(l + 1, nI)]
    Ylm = {}
    for l, q in pairs:  # Y_lq = y_l y_q; binary where it is an indicator variable
        v = m.var(0.0, 1.0, ind, 0.0)
        m.con([v, y[l]], [1.0, -1.0], ub=0.0)
        m.con([v, y[q]], [1.0, -1.0], ub=0.0)
        m.con([v, y[l], y[q]], [1.0, -1.0, -1.0], lb=-1.0)
        Ylm[(l, q)] = v

    def product(eta, z, objcoef, cap):  # w = eta * z
        if ind:
            w = m.var(0.0, INF, False, objcoef)
            m.con([w, eta], [1.0, -1.0], ub=0.0)  # w <= eta needs no cap
            indicators.append((z, w, eta))
        else:
            w = m.var(0.0, cap, False, objcoef)
            m.con([w, z], [1.0, -cap], ub=0.0)  # w <= cap z
            m.con([w, eta], [1.0, -1.0], ub=0.0)  # w <= eta
            m.con([w, eta, z], [1.0, -1.0, -cap], lb=-cap)  # w >= eta - cap (1 - z)
        return w

    for j in range(nJ):
        capd = INF if ind else float(Md[j])
        capg = INF if ind else float(Mg[j])
        Sbar = sigbar[j] ** 2 + mubar[j] ** 2
        Lam = -sigbar[j] ** 2 * lam_sig[j] + mubar[j] ** 2 * (2.0 * lam_mu[j] + lam_mu[j] ** 2)
        a = m.var(-INF, INF, False, 1.0)
        d1 = m.var(0.0, capd, False, mubar[j])
        d2 = m.var(0.0, capd, False, -mubar[j])
        g1 = m.var(0.0, capg, False, Sbar)
        g2 = m.var(0.0, capg, False, -Sbar)
        for i in range(nI):
            product(d1, y[i], mubar[j] * lam_mu[j, i], capd)
            product(d2, y[i], -mubar[j] * lam_mu[j, i], capd)
            product(g1, y[i], Lam[i], capg)
            product(g2, y[i], -Lam[i], capg)
        for l, q in pairs:
            coef = 2.0 * mubar[j] ** 2 * lam_mu[j, l] * lam_mu[j, q]
            product(g1, Ylm[(l, q)], coef, capg)
            product(g2, Ylm[(l, q)], -coef, capg)
        costs = np.append(c[:, j], p)
        for istar in range(nI + 1):
            ch = [i for i in range(nI) if c[i, j] < costs[istar]]
            ycoef = [-(C[i] * (c[i, j] - costs[istar])) for i in ch]
            for k in range(K):
                m.con(
                    [a, d1, d2, g1, g2] + [y[i] for i in ch],
                    [1.0, d[k], -d[k], d[k] ** 2, -(d[k] ** 2)] + ycoef,
                    lb=(costs[istar] - r_in) * d[k],
                )
    return m, const, y, indicators


def solve(model, indicators, solver, time_limit=600.0, gap=0.0, threads=4, seed=0, params="", direct=False):
    """With direct=True every triple (z, w, eta) in `indicators` is replaced by the product z * eta in the objective. Returns dict(status, obj, bound, gap, seconds, nodes, x, rows, cols). obj/x are the incumbent
    (also at a time limit); status is 'optimal', 'time_limit' or the solver's own code."""
    cvec, A, rlb, rub, lb, ub, integ = model.arrays()
    n = cvec.size
    out = dict(
        status="",
        obj=np.nan,
        bound=np.nan,
        gap=np.nan,
        seconds=np.nan,
        nodes=np.nan,
        x=None,
        rows=A.shape[0] + 2 * len(indicators),
        cols=n,
    )
    has_lb, has_ub = rlb > -INF, rub < INF
    if indicators and solver != "gurobi":
        raise ValueError("the indicator model is implemented for Gurobi only")
    if solver == "gurobi":
        import gurobipy as gp

        mdl = gp.Model()
        mdl.Params.OutputFlag = 0
        mdl.Params.MIPGap = gap
        mdl.Params.TimeLimit = float(time_limit)
        mdl.Params.Threads = int(threads)
        mdl.Params.Seed = int(seed)
        for item in [s for s in params.split(",") if s]:  # e.g. "IntegralityFocus=1,NumericFocus=2"
            name, val = item.split("=")
            for cast in (int, float, str):
                try:
                    val = cast(val)
                    break
                except ValueError:
                    pass
            mdl.setParam(name, val)
        xv = mdl.addMVar(
            n,
            lb=np.where(lb == -INF, -gp.GRB.INFINITY, lb),
            ub=np.where(ub == INF, gp.GRB.INFINITY, ub),
            vtype=["B" if integ[i] else "C" for i in range(n)],
            obj=cvec,
        )
        if has_lb.any():
            mdl.addMConstr(A[has_lb], xv, ">", rlb[has_lb])
        if has_ub.any():
            mdl.addMConstr(A[has_ub], xv, "<", rub[has_ub])
        if direct:
            z, w, eta = np.array(indicators).T
            Q = sp.csr_matrix((cvec[w], (z, eta)), (n, n))
            linear = cvec.copy()
            linear[w] = 0.0
            xv[w].UB = 0.0
            mdl.setObjective(linear @ xv + xv @ Q @ xv)
        elif indicators:
            xs = xv.tolist()
            for z, w, eta in indicators:
                mdl.addGenConstrIndicator(xs[z], False, xs[w] <= 0.0)
                mdl.addGenConstrIndicator(xs[z], True, xs[w] - xs[eta] >= 0.0)
        mdl.optimize()
        out["status"] = {gp.GRB.OPTIMAL: "optimal", gp.GRB.TIME_LIMIT: "time_limit", gp.GRB.NODE_LIMIT: "node_limit"}.get(
            mdl.Status, "gurobi_%d" % mdl.Status
        )
        out["seconds"], out["nodes"] = mdl.Runtime, mdl.NodeCount
        if mdl.SolCount > 0 or mdl.Status in (gp.GRB.TIME_LIMIT, gp.GRB.NODE_LIMIT):
            out["bound"] = mdl.ObjBound
        if mdl.SolCount > 0:
            out.update(obj=mdl.ObjVal, gap=mdl.MIPGap, x=np.array(xv.X))
    elif solver == "highs":
        t0 = time.time()
        res = milp(
            c=cvec,
            constraints=LinearConstraint(A, rlb, rub),
            integrality=integ,
            bounds=Bounds(lb, ub),
            options=dict(mip_rel_gap=gap, time_limit=float(time_limit)),
        )
        out["seconds"] = time.time() - t0
        out["status"] = {0: "optimal", 1: "time_limit"}.get(res.status, "highs_%d" % res.status)
        out["nodes"] = getattr(res, "mip_node_count", np.nan)
        if res.x is not None:
            out.update(
                obj=float(res.fun),
                bound=getattr(res, "mip_dual_bound", np.nan),
                gap=getattr(res, "mip_gap", np.nan),
                x=res.x,
            )
    elif solver == "scip":
        from pyscipopt import Model, quicksum

        mdl = Model()
        mdl.hideOutput()
        xs = [
            mdl.addVar(
                vtype="B" if integ[i] else "C",
                lb=None if lb[i] == -INF else float(lb[i]),
                ub=None if ub[i] == INF else float(ub[i]),
            )
            for i in range(n)
        ]
        for row in range(A.shape[0]):
            sl = slice(A.indptr[row], A.indptr[row + 1])
            expr = quicksum(float(v) * xs[jj] for jj, v in zip(A.indices[sl], A.data[sl]))
            if has_lb[row]:
                mdl.addCons(expr >= float(rlb[row]))
            if has_ub[row]:
                mdl.addCons(expr <= float(rub[row]))
        mdl.setObjective(quicksum(float(cvec[i]) * xs[i] for i in range(n) if cvec[i] != 0.0), "minimize")
        mdl.setParam("limits/gap", float(gap))
        mdl.setParam("limits/time", float(time_limit))
        mdl.setParam("randomization/randomseedshift", int(seed))
        mdl.optimize()
        st = mdl.getStatus()
        out["status"] = {"optimal": "optimal", "timelimit": "time_limit"}.get(st, "scip_" + st)
        out["seconds"], out["nodes"] = mdl.getSolvingTime(), mdl.getNNodes()
        if mdl.getNSols() > 0:
            out.update(
                obj=float(mdl.getObjVal()),
                bound=float(mdl.getDualbound()),
                gap=float(mdl.getGap()),
                x=np.array([mdl.getVal(v) for v in xs]),
            )
    else:
        raise ValueError("unknown solver " + solver)
    return out


def true_value(inst, variant, ybits):
    """F(y) from the primal inner problems (no dualisation, no cap): the independent check."""
    Y = np.array([ybits], dtype=float)
    mu, S, _ = kt.moments(inst, Y)
    phi = kt.service_cost(inst, Y)
    if variant == "in":
        theta, base = phi - inst["r"] * inst["d"][None, None, :], Y @ inst["f"]
    else:
        theta, base = phi, Y @ inst["f"] - inst["r"] * mu.sum(axis=1)
    return float(base[0] + kt.worst_case_primal(inst, theta, mu, S).sum())


def caps_for(method, Md, Mg):
    """(caps for delta, caps for gamma, linearisation) of a method name."""
    Mu = float(max(Md.max(), Mg.max()))
    if method == "cert_site":
        return Md, Mg, "mccormick"
    if method == "cert_uniform":
        return np.full_like(Md, Mu), np.full_like(Mg, Mu), "mccormick"
    if method in ("indicator", "direct"):
        return None, None, "indicator"
    if method.startswith("M="):
        M = float(method[2:])
        return np.full_like(Md, M), np.full_like(Mg, M), "mccormick"
    raise ValueError("unknown method " + method)


def multiplier_ranges(inst, theta, mu, S, W, rel_tol=1e-7):
    """Largest |delta| and |gamma| over the (near-)optimal dual face of every inner problem
    (variables alpha, delta, gamma free; objective <= W + tau)."""
    n, J, K = theta.shape
    B, d = n * J, inst["d"]
    A1 = sp.kron(sp.identity(B, format="csr"), sp.csr_matrix(np.column_stack([np.ones(K), d, d**2])), format="csr")
    obj = np.column_stack([np.ones(B), mu.reshape(B), S.reshape(B)])
    cols = (3 * np.arange(B)[:, None] + np.arange(3)[None, :]).reshape(-1)
    A2 = sp.csr_matrix((obj.reshape(-1), (np.repeat(np.arange(B), 3), cols)), shape=(B, 3 * B))
    A = sp.vstack([A1, A2], format="csr")
    Wf = W.reshape(B)
    rlb = np.concatenate([theta.reshape(-1), np.full(B, -INF)])
    rub = np.concatenate([np.full(B * K, INF), Wf + rel_tol * np.maximum(1.0, np.abs(Wf))])
    best = {}
    for col in (1, 2):
        ext = []
        for sgn in (1.0, -1.0):
            cvec = np.zeros(3 * B)
            cvec[col::3] = -sgn
            ext.append(sgn * kt._lp(cvec, A, rlb, rub, -INF, INF, "dual face").reshape(B, 3)[:, col])
        best[col] = np.maximum(ext[0], ext[1]).reshape(n, J)
    return best[1], best[2]
