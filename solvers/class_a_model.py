"""Class A (separate sites): instances, moments, and the worst case at a given decision.

The model is the one of B. Basciftci, S. Ahmed, S. Shen, "Distributionally robust facility location problem under
decision-dependent stochastic demand", EJOR 292 (2021) 548-561. Code and instances are our own; the instances follow
the recipe of that paper (see docs/FILES_AND_MODELS.md, "Instances").

  min_y  f'y + sum_j max { E[ h_j(y,d) ] : distributions of the demand d at site j with mean mu_j(y) and second moment S_j(y) }
  mu_j(y) = mubar_j (1 + sum_i lam_mu[j,i] y_i),   variance sigbar_j^2 (1 - sum_i lam_sig[j,i] y_i)

variant "in":  the revenue -r d is part of the cost inside the worst case.
variant "out": the expected revenue r mu_j(y) is taken outside; the optimal value is the same, the dual multipliers are not.
Everything in this file works by direct evaluation or by linear programs without a bound on a multiplier, except
worst_case_dual(..., M=...), which evaluates the bounded model on purpose."""

import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

INF = np.inf


def build_instance(data, S_mu, S_sig, p=225.0, r=150.0):
    """the instance of the solvers from the data of one instance file (see instances.py)"""
    fac, cus = data["facilities"], data["sites"]
    nI, nJ, K = len(fac), len(cus), 100
    c = np.sqrt(((fac[:, None, :] - cus[None, :, :]) ** 2).sum(axis=2))  # c[i, j]
    f, C, mubar = data["fixed_cost"], data["capacity"], data["base_demand"]
    sigbar = mubar.copy()
    w = np.exp(-c.T / 25.0)  # w[j, i]
    w = w / w.sum(axis=1, keepdims=True)
    d = np.linspace(1.0, 100.0, K)  # demand values 1, 2, ..., 100
    assert p > c.max(), "the model needs p > c_ij"
    return dict(
        nI=nI,
        nJ=nJ,
        K=K,
        c=c,
        f=f,
        C=C,
        p=float(p),
        r=float(r),
        mubar=mubar,
        sigbar=sigbar,
        lam_mu=S_mu * w,
        lam_sig=S_sig * w,
        d=d,
        S_mu=S_mu,
        S_sig=S_sig,
    )


def all_binary(nI):
    return np.array(list(itertools.product([0.0, 1.0], repeat=nI)))


def moments(inst, Y):
    """mu[n, j], S[n, j] (second-moment target), sig2[n, j] for the rows of Y."""
    mu = inst["mubar"][None, :] * (1.0 + Y @ inst["lam_mu"].T)
    sig2 = inst["sigbar"][None, :] ** 2 * (1.0 - Y @ inst["lam_sig"].T)
    return mu, sig2 + mu**2, sig2


def nonempty_mask(inst, mu, S):
    """U_j(y) nonempty for eps_mu = 0, eps_lo = eps_hi = 1: (mu, S) must lie in the convex hull of
    {(d^k, (d^k)^2)}, i.e. between the piecewise-linear interpolant of d^2 and the end-point chord."""
    d = inst["d"]
    lo = np.interp(mu, d, d**2)
    hi = d[0] ** 2 + (mu - d[0]) * (d[-1] + d[0])
    return (mu >= d[0]) & (mu <= d[-1]) & (S >= lo - 1e-9) & (S <= hi + 1e-9)


def service_cost(inst, Y):
    """phi[n, j, k] = cheapest cost of serving demand d^k at site j with facilities Y[n] open:
    fill from open facilities in increasing unit cost, pay p for what is left (direct evaluation)."""
    c, C, p, d = inst["c"], inst["C"], inst["p"], inst["d"]
    phi = np.zeros((Y.shape[0], inst["nJ"], inst["K"]))
    for j in range(inst["nJ"]):
        order = np.argsort(c[:, j], kind="stable")
        cap = Y[:, order] * C[order][None, :]
        before = np.cumsum(cap, axis=1) - cap
        served = np.clip(d[None, None, :] - before[:, :, None], 0.0, cap[:, :, None])
        unmet = np.maximum(d[None, :] - cap.sum(axis=1)[:, None], 0.0)
        phi[:, j, :] = (served * c[order, j][None, :, None]).sum(axis=1) + p * unmet
    return phi


def service_cost_pieces(inst, Y):
    """The same quantity from the max-of-affine-pieces formula that the MILP uses."""
    c, C, p, d = inst["c"], inst["C"], inst["p"], inst["d"]
    phi = np.zeros((Y.shape[0], inst["nJ"], inst["K"]))
    for j in range(inst["nJ"]):
        costs = np.append(c[:, j], p)
        vals = []
        for istar in range(inst["nI"] + 1):
            ch = c[:, j] < costs[istar]
            const = (Y[:, ch] * (C[ch] * (c[ch, j] - costs[istar]))[None, :]).sum(axis=1)
            vals.append(costs[istar] * d[None, :] + const[:, None])
        phi[:, j, :] = np.max(np.array(vals), axis=0)
    return phi


def _lp(cvec, A, rlb, rub, lb, ub, what):
    res = milp(c=cvec, constraints=LinearConstraint(A, rlb, rub), bounds=Bounds(lb, ub))
    if res.status != 0:
        raise RuntimeError("LP '%s' not solved to optimality: status %s (%s)" % (what, res.status, res.message))
    return res.x


def worst_case_primal(inst, theta, mu, S, eps_mu=0.0, eps_lo=1.0, eps_hi=1.0):
    """W[n, j] = max over pi in U_j(y_n) of sum_k pi_k theta[n, j, k]  (primal inner problems,
    all blocks stacked into one LP; the blocks are independent)."""
    n, J, K = theta.shape
    B, d = n * J, inst["d"]
    R = sp.csr_matrix(np.vstack([np.ones(K), d, d**2]))
    A = sp.kron(sp.identity(B, format="csr"), R, format="csr")
    mu_f, S_f = mu.reshape(B), S.reshape(B)
    rlb = np.column_stack([np.ones(B), mu_f - eps_mu, eps_lo * S_f]).reshape(-1)
    rub = np.column_stack([np.ones(B), mu_f + eps_mu, eps_hi * S_f]).reshape(-1)
    th = theta.reshape(B, K)
    x = _lp(-th.reshape(-1), A, rlb, rub, 0.0, INF, "primal inner problems")
    return (x.reshape(B, K) * th).sum(axis=1).reshape(n, J)


def _dual_objective(mu_f, S_f, eps_mu, eps_lo, eps_hi):
    B = mu_f.size
    return np.column_stack([np.ones(B), mu_f + eps_mu, -(mu_f - eps_mu), eps_hi * S_f, -eps_lo * S_f])


def worst_case_dual(inst, theta, mu, S, M=INF, eps_mu=0.0, eps_lo=1.0, eps_hi=1.0):
    """G[n, j] = min alpha + delta1 (mu+eps_mu) - delta2 (mu-eps_mu) + gamma1 eps_hi S - gamma2 eps_lo S
    s.t. alpha + (delta1-delta2) d^k + (gamma1-gamma2) (d^k)^2 >= theta_k for all k,
         0 <= delta1, delta2, gamma1, gamma2 <= M.     (M = inf: the exact dual.)"""
    n, J, K = theta.shape
    B, d = n * J, inst["d"]
    Rd = sp.csr_matrix(np.column_stack([np.ones(K), d, -d, d**2, -(d**2)]))
    A = sp.kron(sp.identity(B, format="csr"), Rd, format="csr")
    obj = _dual_objective(mu.reshape(B), S.reshape(B), eps_mu, eps_lo, eps_hi)
    lb = np.tile([-INF, 0.0, 0.0, 0.0, 0.0], B)
    ub = np.tile([INF, M, M, M, M], B)
    x = _lp(obj.reshape(-1), A, theta.reshape(-1), np.full(B * K, INF), lb, ub, "capped dual, M=%g" % M)
    return (x.reshape(B, 5) * obj).sum(axis=1).reshape(n, J)


def minimal_cap(inst, theta, mu, S, W, eps_mu=0.0, eps_lo=1.0, eps_hi=1.0, rel_tol=1e-7, abs_tol=0.0):
    """t[n, j] = smallest common cap on (delta1, delta2, gamma1, gamma2) under which the capped dual
    still attains W[n, j] (up to the slack rel_tol * max(1, |W|) + abs_tol); also returns delta = delta1-delta2 and
    gamma = gamma1-gamma2 of that solution."""
    n, J, K = theta.shape
    B, d = n * J, inst["d"]
    T1 = sp.csr_matrix(np.column_stack([np.ones(K), d, -d, d**2, -(d**2), np.zeros(K)]))
    A1 = sp.kron(sp.identity(B, format="csr"), T1, format="csr")
    obj = _dual_objective(mu.reshape(B), S.reshape(B), eps_mu, eps_lo, eps_hi)
    rows = np.repeat(np.arange(B), 5)
    cols = (6 * np.arange(B)[:, None] + np.arange(5)[None, :]).reshape(-1)
    A2 = sp.csr_matrix((obj.reshape(-1), (rows, cols)), shape=(B, 6 * B))
    T3 = sp.csr_matrix(
        np.array([[0, 1, 0, 0, 0, -1], [0, 0, 1, 0, 0, -1], [0, 0, 0, 1, 0, -1], [0, 0, 0, 0, 1, -1]], dtype=float)
    )
    A3 = sp.kron(sp.identity(B, format="csr"), T3, format="csr")
    A = sp.vstack([A1, A2, A3], format="csr")
    Wf = W.reshape(B)
    rlb = np.concatenate([theta.reshape(-1), np.full(B, -INF), np.full(4 * B, -INF)])
    rub = np.concatenate([np.full(B * K, INF), Wf + rel_tol * np.maximum(1.0, np.abs(Wf)) + abs_tol, np.zeros(4 * B)])
    cvec = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], B)
    lb = np.tile([-INF, 0.0, 0.0, 0.0, 0.0, 0.0], B)
    z = _lp(cvec, A, rlb, rub, lb, INF, "minimal cap").reshape(B, 6)
    return z[:, 5].reshape(n, J), (z[:, 1] - z[:, 2]).reshape(n, J), (z[:, 3] - z[:, 4]).reshape(n, J)


class LinModel:
    """Minimal solver-independent container: min c'x s.t. rlb <= A x <= rub, lb <= x <= ub."""

    def __init__(self):
        self.lb, self.ub, self.integ, self.obj = [], [], [], []
        self.r, self.c, self.v, self.rlb, self.rub = [], [], [], [], []

    def var(self, lb=0.0, ub=INF, integer=False, obj=0.0):
        self.lb.append(lb)
        self.ub.append(ub)
        self.integ.append(1 if integer else 0)
        self.obj.append(obj)
        return len(self.lb) - 1

    def con(self, idx, coef, lb=-INF, ub=INF):
        row = len(self.rlb)
        self.r.extend([row] * len(idx))
        self.c.extend(idx)
        self.v.extend(coef)
        self.rlb.append(lb)
        self.rub.append(ub)

    def arrays(self):
        A = sp.csr_matrix((np.array(self.v, dtype=float), (self.r, self.c)), shape=(len(self.rlb), len(self.lb)))
        return (
            np.array(self.obj, dtype=float),
            A,
            np.array(self.rlb, dtype=float),
            np.array(self.rub, dtype=float),
            np.array(self.lb, dtype=float),
            np.array(self.ub, dtype=float),
            np.array(self.integ),
        )


def analyse(inst, variant, caps, eps_mu=0.0, eps_lo=1.0, eps_hi=1.0, tol=1e-6):
    if variant == "out" and eps_mu != 0.0:
        raise ValueError("variant 'out' is only equivalent when eps_mu = 0")
    Y = all_binary(inst["nI"])
    mu, S, sig2 = moments(inst, Y)
    if eps_mu == 0.0 and eps_lo == 1.0 and eps_hi == 1.0 and not nonempty_mask(inst, mu, S).all():
        raise RuntimeError("some ambiguity set U_j(y) is empty; reduce S_mu / S_sig")
    phi = service_cost(inst, Y)
    dev = np.abs(phi - service_cost_pieces(inst, Y)).max()
    assert dev < 1e-8 * max(1.0, np.abs(phi).max()), "recourse formulas disagree: %g" % dev
    if variant == "in":
        theta, base = phi - inst["r"] * inst["d"][None, None, :], Y @ inst["f"]
    else:
        theta, base = phi, Y @ inst["f"] - inst["r"] * mu.sum(axis=1)
    kw = dict(eps_mu=eps_mu, eps_lo=eps_lo, eps_hi=eps_hi)
    W = worst_case_primal(inst, theta, mu, S, **kw)  # truth, primal side
    F = base + W.sum(axis=1)
    Wd = worst_case_dual(inst, theta, mu, S, M=INF, **kw)  # exact dual, for a duality check
    tcap, dlt, gam = minimal_cap(inst, theta, mu, S, W, **kw)
    Mstar = tcap.max(axis=1)  # per y
    scale = max(1.0, np.abs(F).max())
    istar = int(np.argmin(F))
    Fstar = F[istar]
    optset = np.where(F <= Fstar + tol * scale)[0]
    info = dict(
        F_star=Fstar,
        y_star="y" + "".join(str(int(v)) for v in Y[istar]),
        n_opt=len(optset),
        duality_gap_max=float(np.abs(W - Wd).max()),
        M_crit=float(Mstar[optset].min()),
        M_all_y=float(Mstar.max()),
        M_median_y=float(np.median(Mstar)),
        abs_delta_max=float(np.abs(dlt).max()),
        abs_gamma_max=float(np.abs(gam).max()),
        abs_delta_at_opt=float(np.abs(dlt[istar]).max()),
        abs_gamma_at_opt=float(np.abs(gam[istar]).max()),
        second_best_gap_rel=float((np.partition(F, 1)[1] - Fstar) / abs(Fstar)),
    )
    rows, Gs = [], {}
    for M in caps:
        G = base + worst_case_dual(inst, theta, mu, S, M=M, **kw).sum(axis=1)
        Gs[M] = G
        iM = int(np.argmin(G))
        assert (G >= F - 1e-5 * scale).all(), "G_M < F: capped dual below the true value"
        rows.append(
            dict(
                M=M,
                value_under_cap=G[iM],
                y_under_cap="y" + "".join(str(int(v)) for v in Y[iM]),
                true_value_of_y_under_cap=F[iM],
                value_wrong=bool(G[iM] > Fstar + tol * scale),
                decision_wrong=bool(F[iM] > Fstar + tol * scale),
                silent=bool(F[iM] > Fstar + tol * scale and abs(G[iM] - F[iM]) <= tol * scale),
                regret_rel=float((F[iM] - Fstar) / abs(Fstar)),
                overstatement_rel=float((G[iM] - F[iM]) / abs(F[iM])),
                n_y_overpriced=int((G > F + tol * scale).sum()),
                n_y=len(F),
                predicted_value_wrong=bool(M < info["M_crit"]),
            )
        )
    return info, rows, Gs
