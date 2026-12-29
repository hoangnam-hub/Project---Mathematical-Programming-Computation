"""Random test of Proposition 2 (effect of the integrality tolerance), on 300 small problems with all decisions free.

F_e(z) is the linear program in which every product may miss its value by e at the decision z. Checked for every allowed decision:
(i) at a random point y within tol of z, the relaxation with a bound M has a value of at least F_e(z) - c tol, where e = M tol and
c is the constant of the proof; (ii) F(z) - e sum |beta^i_k| <= F_e(z) <= F(z); (iii) if F_e(z) is attained with multipliers of at
most M - e, the point of the proof (every y_i is tol or 1 - tol) has a value of at most F_e(z) + c tol; (iv) if one distribution
lies in all ambiguity sets, F_e(z) is at least the value of this distribution for every e; otherwise F_e(z) falls below every
bound, linearly in e. An example shows that the condition in (iii) is needed: two pairs with the same product M tol = 0.1."""

import itertools

import numpy as np

import class_b_model as bm
from random_problems_4 import INF, draw, relaxation


def missing(P, z, e, largest=INF):
    """F_e(z); with a finite number `largest`, the multipliers are restricted to at most this number"""
    I, N, m, Psi, b0, B, f, pieces, _, _ = P
    nv, L, W = 1 + m + I * m, 1 + np.arange(m), lambda i: 1 + m + i * m + np.arange(m)
    c, lb = np.r_[1.0, b0, B.ravel()], np.r_[-INF, np.zeros(nv - 1)]
    rows, lo = [], []
    for n in range(N):
        r = np.zeros(nv)
        r[0], r[L] = 1.0, Psi[n]
        rows.append(r)
        lo.append(max(a + g @ z for a, g in pieces[n]))
    for i in range(I):
        for k in range(m):
            r = np.zeros(nv)
            r[L[k]], r[W(i)[k]] = 1.0, -1.0  # w <= L
            rows.append(r)
            lo.append(0.0)
            r = np.zeros(nv)
            r[W(i)[k]] = 1.0 if z[i] else -1.0  # w >= L - e if z_i = 1, w <= e if z_i = 0
            if z[i]:
                r[L[k]] = -1.0
            rows.append(r)
            lo.append(-e)
    ub = np.full(nv, INF)
    ub[L] = largest
    v, _ = bm.lp(c, np.array(rows), np.array(lo), np.full(len(lo), INF), lb, ub)
    return -np.inf if v is None else v + f @ z


def example():
    """one binary decision, two scenarios of cost 0, conditions (1, -a), (0, a) <= (0.75 - 0.5 y, a y), a = 1e-5: all costs are 0.
    Returns the smallest F_e for e = 0.1 and, for (M, tol) = (100, 1e-3) and (1e4, 1e-5), the lowest value within the tolerance"""
    a = 1e-5
    P = [1, 2, 2, np.array([[1.0, -a], [0.0, a]]), np.array([0.75, 0.0]), np.array([[-0.5, a]]), np.zeros(1), [[(0.0, np.zeros(1))]] * 2, None, None]
    lowest = []
    for M, tol in ((100.0, 1e-3), (1e4, 1e-5)):
        v = []
        for lo, up in ((0.0, tol), (1 - tol, 1.0)):
            P[8], P[9] = np.array([lo]), np.array([up])
            v.append(relaxation(P, M))
        lowest.append(min(v))
    return min(missing(P, np.array([z]), 0.1) for z in (0.0, 1.0)), lowest


def run_checks():
    g, problems, decisions, points, common, sharp, wrong = np.random.default_rng(11), 300, 0, 0, 0, 0, [0, 0, 0, 0]
    for _ in range(problems):
        P = list(draw(g))
        I, N, m, Psi, b0, B, f, pieces = P[:8]
        P[8], P[9] = np.zeros(I), np.ones(I)
        A, one = np.vstack([np.ones(N), Psi.T]), lambda b: (np.r_[1.0, np.full(m, -INF)], np.r_[1.0, b])
        b = b0 + np.minimum(B, 0).sum(0)
        shared = bm.lp(np.zeros(N), A, *one(b), np.zeros(N), np.full(N, INF))[1]
        common += shared is not None
        size = np.abs(B).sum()
        for z in itertools.product((0.0, 1.0), repeat=I):
            z = np.array(z)
            if bm.lp(np.zeros(N), A, *one(b0 + z @ B), np.zeros(N), np.full(N, INF))[0] is None:
                continue  # forbidden
            decisions += 1
            h = np.array([max(a + q @ z for a, q in p) for p in pieces])
            F = missing(P, z, 0.0)
            v = {e: missing(P, z, e) for e in (1e-3, 0.1, 10.0, 1e3, 1e5)}
            t = lambda e: 1e-6 * (1 + e * size + abs(F))
            wrong[1] += not all(F - e * size - t(e) <= v[e] <= F + t(e) for e in v)
            if shared is not None:
                wrong[3] += not all(v[e] >= f @ z + shared @ h - 1e-6 * (1 + abs(F)) for e in v)
            else:
                wrong[3] += not (v[1e5] < v[1e3] - 1e-3 and abs((v[1e5] - v[1e3]) / (1e5 - 1e3)) > 1e-7 and (v[1e5] - F) / 1e5 < -1e-7)
            for tol, M in ((1e-2, 30.0), (1e-4, 1e4)):
                y = np.abs(z - tol * g.random(I))
                Q = list(P)
                Q[8] = Q[9] = y
                c1 = max(np.abs(q).sum() for p in pieces for _, q in p) + np.abs(f).sum()
                points += 1
                e = M * tol
                limit = missing(P, z, e)
                wrong[0] += not relaxation(Q, M) >= limit - c1 * tol - t(e)
                if missing(P, z, e, M - e) <= limit + t(e):
                    sharp += 1
                    Q[8] = Q[9] = np.abs(z - tol)
                    wrong[2] += not relaxation(Q, M) <= missing(P, z, e, M - e) + c1 * tol + t(e)
    limit, (small, large) = example()
    return dict(problems_for_proposition_2=problems, with_a_common_distribution=common, allowed_decisions=decisions, points_within_the_tolerance=points,
                cases_with_the_condition_of_part_iii=sharp, violations_of_part_i=wrong[0], violations_of_part_ii=wrong[1], violations_of_part_iii=wrong[2],
                violations_of_part_iv=wrong[3], example_limit=limit, example_lowest_value_M_100=small, example_lowest_value_M_10000=large)
