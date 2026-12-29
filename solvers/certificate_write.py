"""Writes a certificate of optimality for certificate_check.py from a run of the Class B solver.

make(problem, em, sl, su) solves the instance and returns the certificate (a dictionary for json.dump) and run data.
Instances with forbidden decisions are not covered."""

import time

import numpy as np
import scipy.sparse as sp

import class_b_model as sa
from class_b_solver import solve

INF = np.inf
DIG = "0123456789abcdefghijklmnopqrstuvwxyz"


def interior(pr, cap=150):
    """an affine distribution rule on the full box that satisfies every moment condition with slack t; maximise t"""
    I, m = pr.I, len(pr.u0)
    for n in sorted({min(cap, pr.N), pr.N}):
        w = np.random.default_rng(0).permutation(pr.N)[:n]
        R = np.vstack([np.ones(n), pr.R[:, w]])
        E = np.vstack([np.zeros(m), np.eye(m)])
        D = np.hstack([R, E])
        q = D.shape[1]
        e0 = np.zeros((1 + I, 1))
        T = np.vstack([[0.0], np.ones((m, 1))])
        # columns: features 1..I (y_i), I+1..2I (1-y_i) of the probabilities and of the slack, then t. rows: constant block, then slope blocks
        D_ = sp.csr_matrix(D)
        A = sp.bmat(
            [
                [None, sp.kron(sp.csr_matrix(np.ones((1, I))), D_), sp.csr_matrix(T)],
                [sp.kron(sp.identity(I, format="csr"), D_), -sp.kron(sp.identity(I, format="csr"), D_), None],
            ],
            format="csc",
        )
        b = np.concatenate([[1.0], pr.u0] + [np.r_[0.0, pr.U[:, i]] for i in range(I)])
        c = np.zeros(A.shape[1])
        c[-1] = 1
        lb = np.zeros(len(c))
        lb[-1] = -10
        v, x = sa.lp(c, A, b, b, lb, np.full(len(c), 10.0), True, ipm=True)
        if x is not None and v > 1e-7:
            break
    else:
        raise SystemExit("no interior rule found: this instance cannot be certified by this script")
    z = x[:-1].reshape(2 * I, q)[:, :n]
    f, k = np.where(z > 1e-12)
    return v, [(int(a) + 1, int(w[b]), float(z[a, b])) for a, b in zip(f, k)]


def prices(pr, z, n):
    """price index per site of the service plan at z in scenario n (I means the penalty)"""
    s = ""
    for j in range(pr.J):
        o = pr.ord[j]
        cum = np.cumsum(pr.C[o] * z[o])
        k = min(np.searchsorted(cum, pr.xi[j][n] - 1e-12), pr.I)
        s += DIG[pr.I if k == pr.I else o[k]]
    return s


def make(pr, em, sl, su, tl=600.0, eps=1e-6, log=False):
    I, J, N = pr.I, pr.J, pr.N
    ce = {}
    b = dict(em=em, sl=sl, su=su)
    q = solve(pr, "highs", tl, eps, cert=ce, log=log)
    t = time.time()
    hx = lambda a: [float(v).hex() for v in a]
    y = q["y"]
    mb = pr.mb
    sc = np.concatenate([mb, mb, 2 * mb**2, 2 * mb**2])
    assert np.allclose(pr.U, pr.u0[:, None] * np.tile(pr.lam, (4, 1)))
    inst = dict(
        I=I,
        J=J,
        N=N,
        f=hx(pr.f),
        C=hx(pr.C),
        c=[hx(v) for v in pr.c],
        lam=[hx(v) for v in pr.lam],
        mb=hx(mb),
        p=float(pr.p).hex(),
        r=float(pr.r).hex(),
        em=float(b["em"]).hex(),
        sl=float(b["sl"]).hex(),
        su=float(b["su"]).hex(),
        xi=[[int(v) for v in x] for x in pr.xi],
    )
    cuts = []
    ix = {}

    def cid(n, s):
        if (n, s) not in ix:
            ix[n, s] = len(cuts)
            cuts.append([int(n), s])
        return ix[n, s]

    memo = {}

    def pool(k):
        if k not in memo:
            memo[k] = cid(ce["w"][k], prices(pr, ce["z"][k], ce["w"][k]))
        return memo[k]

    proofs = []
    new = {}
    boxes = []
    P = len(ce["pairs"])
    for lo, hi, pid in ce["leaves"]:
        if pid is None:  # one decision: its worst-case distribution is the proof
            h = pr.h(lo)[0]
            A = np.vstack([np.ones(N), pr.R])
            v, x = sa.lp(
                h,
                A,
                np.r_[1.0, np.full(len(pr.u0), -sa.INF)],
                np.r_[1.0, pr.u0 + pr.U @ lo],
                np.zeros(N),
                np.full(N, sa.INF),
                True,
            )
            if x is None:
                raise SystemExit("empty ambiguity set at a decision: not covered by the checker")
            proofs.append(
                dict(rule=[[0, cid(n, prices(pr, lo, n)), float(x[n])] for n in np.where(x > 1e-14)[0]], mc=[])
            )
            k = len(proofs) - 1
        else:
            if pid not in new:
                o, d, mc = ce["proofs"][pid]
                M = np.abs(mc).reshape(3, P)
                proofs.append(
                    dict(
                        rule=[[int(ce["f"][a]), pool(a), float(w)] for a, w in zip(o, d)],
                        mc=[
                            [int(a), int(b), *map(float, M[:, e])]
                            for e, (a, b) in enumerate(ce["pairs"])
                            if M[:, e].max() > 0
                        ],
                    )
                )
                new[pid] = len(proofs) - 1
            k = new[pid]
        boxes.append(dict(lo=[int(v) for v in lo], hi=[int(v) for v in hi], proof=k))
    marg, inn = interior(pr)
    inn = [[f, cid(n, prices(pr, y, n)), w] for f, n, w in inn]
    # multipliers of the moment conditions at y*, in the original (unscaled) rows
    h = pr.h(y)[0]
    m = len(pr.u0)
    v, x = sa.lp(
        np.r_[1.0, pr.u0 + pr.U @ y],
        np.hstack([np.ones((N, 1)), pr.R.T]),
        h,
        np.full(N, sa.INF),
        np.r_[-sa.INF, np.zeros(m)],
        np.full(m + 1, sa.INF),
    )
    L = (np.maximum(x[1:], 0) / sc).reshape(4, J).T.ravel()  # the checker lists the four conditions site by site
    return dict(
        instance=inst,
        y=[int(v) for v in y],
        L=[float(v) for v in L],
        cuts=cuts,
        proofs=proofs,
        boxes=boxes,
        interior=inn,
    ), dict(
        status=q["status"],
        obj=q["obj"],
        bound=q["bound"],
        seconds=q["seconds"],
        nodes=q["nodes"],
        export_s=time.time() - t,
        interior_margin=marg,
    )
