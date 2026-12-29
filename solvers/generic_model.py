"""Your own model with one shared distribution, solved by class_b_solver without a bound on dual multipliers.

    minimize over y in {0,1}^I    cost'y + max over p of  sum_n p_n h_n(y)
    subject to  p >= 0,  sum_n p_n = 1,  psi p <= beta0 + beta1 y          (the ambiguity set depends on y)
    with        h_n(y) = max over the pieces (a, g) of scenario n of  a + g'y

psi is an m x N matrix, beta0 has m entries, beta1 is m x I, and pieces[n] is a list of pairs (a, g). An equality is written as two
inequalities. Decisions for which no p satisfies the conditions are excluded. If there are such decisions, every h_n must not
increase in y (Assumption 1 of the paper); otherwise h_n may be any convex piecewise linear function of y.

    model = Model(cost, psi, beta0, beta1, pieces)
    result = solve(model)          # result["status"], result["value"], result["decision"], result["nodes"], ...
    model.value(y)                 # true cost of one decision, None if it is excluded"""

import itertools

import numpy as np

import class_b_model as bm
import class_b_solver


class Model:
    def __init__(s, cost, psi, beta0, beta1, pieces):
        s.f, s.R, s.u0, s.U = (np.array(v, float) for v in (cost, psi, beta0, beta1))
        s.I, s.N = len(s.f), s.R.shape[1]
        assert s.R.shape[0] == len(s.u0) == s.U.shape[0] and s.U.shape[1] == s.I and len(pieces) == s.N
        width = max(len(p) for p in pieces)
        s.a, s.g = np.full((s.N, width), -np.inf), np.zeros((s.N, width, s.I))
        for n, p in enumerate(pieces):
            for q, (a, g) in enumerate(p):
                s.a[n, q], s.g[n, q] = a, g
        # the solver measures costs in units of 1000; bring them to a common size, and the conditions to size one
        s.scale = 1e4 / max(1e-12, np.abs(s.f).max(), np.abs(s.a[np.isfinite(s.a)]).max(), np.abs(s.g).max())
        s.f, s.a, s.g = s.f * s.scale, s.a * s.scale, s.g * s.scale
        size = np.maximum(np.abs(s.u0), np.abs(s.R).max(1))
        size[size == 0] = 1.0
        s.R, s.u0, s.U = s.R / size[:, None], s.u0 / size, s.U / size[:, None]
        s.lam, s.cache = np.abs(s.U), {}

    def h(s, y):
        """scenario costs at y and the gradient of a piece that attains each of them"""
        v = s.a + s.g @ np.asarray(y, float)
        q = v.argmax(1)
        n = np.arange(s.N)
        return v[n, q], s.g[n, q]

    V, F = bm.Shared.V, bm.Shared.F

    def value(s, y):
        v = s.F(np.asarray(y, float))
        return None if v is None else v / s.scale


def solve(model, time_limit=600.0):
    r = class_b_solver.solve(model, "highs", time_limit)
    y = None if r["y"] is None else [int(v) for v in r["y"]]
    return dict(status=r["status"], value=r["obj"] / model.scale, bound=r["bound"] / model.scale, decision=y, nodes=r["nodes"], seconds=r["seconds"])


def enumerate_all(model):
    """smallest cost over all decisions, for a check of small models"""
    v = [(model.value(y), y) for y in itertools.product([0, 1], repeat=model.I)]
    return min(((a, y) for a, y in v if a is not None), default=(np.inf, None))
