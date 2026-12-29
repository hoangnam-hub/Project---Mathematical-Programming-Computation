"""Tests for pytest:  pip install pytest ; pytest      (the same checks as `python reproduce.py check` and `tour`, and random models)"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "solvers"), os.path.join(ROOT, "experiments")]


def test_quick_check():
    import quick_check

    assert quick_check.main()


def test_tour():
    import tour

    assert tour.main()


def test_random_models_against_enumeration():
    import generic_model as gm

    g = np.random.default_rng(3)
    for t in range(60):
        I, N, m = g.integers(2, 7), g.integers(3, 12), g.integers(1, 5)
        size, psi = 10.0 ** g.integers(-3, 6), g.integers(-3, 4, (m, N)).astype(float)
        beta1, beta0 = g.normal(0, 0.3, (m, I)), psi @ g.dirichlet(np.ones(N)) + g.uniform(0, 0.8, m)
        pieces = [[(size * g.uniform(0, 5), -size * g.uniform(0, 2, I)) for _ in range(g.integers(1, 4))] for _ in range(N)]
        model = gm.Model(size * g.uniform(0, 2, I), psi, beta0, beta1, pieces)
        best, _ = gm.enumerate_all(model)
        r = gm.solve(model, 60.0)
        assert r["status"] == "optimal" and abs(r["value"] - best) <= 2e-6 * max(abs(best), 1e-3 * size)


def test_relaxation_is_solved_to_the_end():
    """the bound of the root node is reproducible and never exceeds the optimum"""
    import class_b_solver
    import instances as ins

    for S in (0.4615, 0.4616):
        r = [class_b_solver.solve(ins.class_c(32, 8, 2, 1, S), "highs", 600.0) for _ in range(2)]
        assert abs(r[0]["root"] - r[1]["root"]) < 1e-6 * abs(r[0]["root"]) and r[0]["root"] <= r[0]["obj"] * (1 + 1e-9)


def test_limit_for_the_error_of_the_tolerance():
    """Proposition 2: two pairs with the same product M tol = 0.1; the limit is attained only by the larger bound"""
    import random_problems_5

    limit, (small, large) = random_problems_5.example()
    assert abs(limit + 0.025) < 1e-9 and abs(large - limit) < 1e-6 and small > -0.001


def test_bound_of_class_c():
    """Lemma S1: the proved bound keeps an optimal dual solution"""
    import instances as ins
    import valid_bound_shared as valid
    import valid_bounds

    pr = ins.class_c(6, 4, 2, 1, 0.9)
    M = valid.by_cost(pr)
    assert all(valid_bounds.needed(pr, np.full(pr.I, v)) <= M * (1 + 1e-6) for v in (0.0, 1.0))


def test_examples_of_the_remarks():
    """Section 2.3: a common distribution limits the loss, but does not make it small; and the term c tol of Proposition 2 is needed"""
    from scipy.optimize import linprog

    for M in (1.0, 10.0, 1e4):  # f = 1, scenario costs 0 and 1, pi_2 <= 1 - y; variables y, theta, L, w
        A = [[0, -1, 0, 0], [0, -1, -1, 0], [0, 0, -1, 1], [-M, 0, 0, 1], [M, 0, 1, -1]]
        r = linprog([1, 1, 1, -1], A_ub=A, b_ub=[0, -1, 0, 0, M], bounds=[(0, 1), (None, None), (0, None), (0, None)])
        assert abs(r.fun - 1 / M) < 1e-9  # both decisions cost 1
    for tol in (1e-3, 0.1):  # f = 1, one scenario with cost max(1 - 2 y, 0), a condition 0 <= 1; y within tol of 0
        r = linprog([1, 1, 1], A_ub=[[-2, -1, 0]], b_ub=[-1], bounds=[(0, tol), (0, None), (0, None)])
        assert abs(r.fun - (1 - tol)) < 1e-9
