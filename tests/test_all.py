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


def small_class_a(g, I, J, **kw):
    """a small problem with separate distributions; small variances make nodes without a tangent point frequent"""
    w = g.uniform(0, 1, (J, I)) * (g.uniform(0, 1, (J, I)) < 0.7)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12) * g.uniform(0.5, 1.0, (J, 1))
    if kw.get("constant"):
        w[:] = 0
    S_mu, S_sig = kw.get("S_mu", 0.5), kw.get("S_sig", 0.5)
    inst = dict(nI=I, nJ=J, K=100, d=np.arange(1.0, 101.0), c=g.uniform(1, 20, (I, J)), C=g.uniform(5, 20, I), f=g.uniform(50, 400, I))
    inst.update(mubar=g.uniform(15, 40, J), sigbar=g.uniform(*kw.get("sd", (0.6, 3.0)), J), lam_mu=S_mu * w, lam_sig=S_sig * w, p=225.0, r=150.0, S_mu=S_mu, S_sig=S_sig)
    return inst


def test_bfbc_s_without_a_tangent_point():
    """Online Resource 1: a node without a tangent point keeps a valid bound and is split; the result is the enumerated optimum.
    The cases include zero scales of the mean effect and of the variance effect, and constant effects."""
    import class_a_solver as a

    g = np.random.default_rng(11)
    kinds = [dict(), dict(S_mu=0.0), dict(S_sig=0.0), dict(S_mu=0.0, S_sig=0.0), dict(constant=True), dict(sd=(0.5, 1.2)), dict(S_mu=0.9, S_sig=0.9, sd=(1.6, 2.5)), dict(S_mu=0.2, S_sig=0.7, sd=(0.9, 1.5))]
    solved = split = rejected = 0
    for case in range(160):
        inst = small_class_a(g, int(g.integers(1, 8)), int(g.integers(1, 6)), **kinds[case % 8])
        try:
            best, _ = a.Prob(inst).enum()
        except ValueError:  # a decision with an empty ambiguity set: outside the domain of BFBC-S, rejected with a message
            rejected += 1
            continue
        r = a.solve(a.Prob(inst), time_limit=60)
        assert r["status"] == "optimal" and abs(r["obj"] - best) <= 2e-6 * max(1.0, abs(best)) and r["bound"] <= best + 1e-6 * max(1.0, abs(best))
        solved, split = solved + 1, split + (r["inherited"] > 0)
    assert solved >= 120 and split >= 40 and rejected >= 1


def test_exact_tangent_test_and_certificate():
    """Online Resource 1: tangent_point() returns a point only if both lowered targets are attainable, and refuses a node only
    if no point of [t0, t1] keeps them attainable (grid search, margin 3e-6). The certificate of Assumption 2 is never given to a
    problem with a forbidden decision."""
    import class_a_solver as a

    sv = a.smallest_variance
    # the example of the fifth report: means 20 and 20.4, variances 0.30 and 0.28; Lemma 4's radii sum to 0.992 < 1
    one = dict(nI=1, nJ=1, K=100, d=np.arange(1.0, 101.0), c=np.array([[1.0]]), C=np.array([10.0]), f=np.array([100.0]), mubar=np.array([20.0]), sigbar=np.array([np.sqrt(0.30)]))
    one.update(lam_mu=np.array([[0.02]]), lam_sig=np.array([[1 / 15]]), p=225.0, r=150.0, S_mu=0.02, S_sig=1 / 15)
    pr = a.Prob(one)
    tc = a.tangent_point(pr, np.zeros(1), np.ones(1))[0]
    assert 0.5 <= tc <= 1.0 and pr.certified
    r = a.solve(pr, time_limit=30)
    assert r["status"] == "optimal" and r["inherited"] == 0 and abs(r["obj"] - pr.enum()[0]) <= 1e-6 * abs(r["obj"])

    g = np.random.default_rng(2027)
    kinds = [dict(), dict(S_mu=0.0), dict(S_sig=0.0), dict(sd=(0.5, 1.2)), dict(S_mu=0.2, S_sig=0.7, sd=(0.45, 0.9)), dict(S_mu=0.05, S_sig=0.3, sd=(0.3, 0.7)), dict(S_mu=0.02, S_sig=0.1, sd=(0.2, 0.6))]
    returned = refused = exact_step = 0
    for case in range(1500):
        I, J = int(g.integers(1, 8)), int(g.integers(1, 5))
        try:
            pr = a.Prob(small_class_a(g, I, J, **kinds[case % len(kinds)]))
        except ValueError:
            continue
        lo = (g.uniform(0, 1, I) < 0.3).astype(float)
        hi = np.maximum(lo, (g.uniform(0, 1, I) < 0.7).astype(float))
        t0, t1 = pr.wt @ lo, pr.wt @ hi
        mu, sig = (lambda t: pr.mb * (1 + pr.Sm * t)), (lambda t: pr.sb**2 * (1 - pr.Ss * t))
        if (sig(t0) < sv(mu(t0))).any() or (sig(t1) < sv(mu(t1))).any():
            continue  # an end of the node is a forbidden decision: outside Assumption 2
        slope = pr.mb * pr.Sm
        need = (t1 - t0 > 1e-12) & (slope > 0)
        low = lambda b, t: sig(b) - (mu(b) - mu(t)) ** 2  # lowered variance at the end b for the tangent point t
        try:
            tc = a.tangent_point(pr, t0, t1)
            returned += 1
            assert (((low(t0, tc) >= sv(mu(t0)) - 1e-9) & (low(t1, tc) >= sv(mu(t1)) - 1e-9) & (tc >= t0 - 1e-12) & (tc <= t1 + 1e-12)) | ~need).all()
            lemma4 = np.sqrt(np.maximum(sig(t0) - 0.2501, 0)) + np.sqrt(np.maximum(sig(t1) - 0.2501, 0)) >= slope * (t1 - t0)
            exact_step += int((need & ~lemma4).any())
        except a.NoTangent as e:
            refused += 1
            grid = np.linspace(0, 1, 2001)[:, None] * (t1 - t0)[None, :] + t0[None, :]
            exists = ((low(t0, grid) >= sv(mu(t0)) + 3e-6) & (low(t1, grid) >= sv(mu(t1)) + 3e-6)).any(0)
            assert not (e.sites & exists).any()
    assert returned >= 300 and refused >= 300 and exact_step >= 10

    certified = 0
    for case in range(200):
        inst = small_class_a(g, int(g.integers(1, 8)), int(g.integers(1, 5)), **kinds[case % len(kinds)])
        try:
            pr = a.Prob(inst)
        except ValueError:
            continue
        try:
            pr.enum()
            certified += int(pr.certified)
        except ValueError:
            assert not pr.certified  # a forbidden decision exists
    assert certified >= 50


def test_index_of_the_instance_files_is_current():
    """instances/index.csv lists every instance file with the experiments that use it; writing it again must not change it"""
    import instance_files

    assert instance_files.index_is_current(instance_files.all_files())


def test_simple_bounds_are_valid():
    """the weaker bounds of the command controls never exceed the cost of a decision of their node, and their trees end at the optimum"""
    import class_a_solver as a
    import class_b_solver as b
    import instances as ins

    g = np.random.default_rng(5)
    pr = a.Prob(ins.class_a(8, 1, 0.9))
    simple = a.SimpleBound(pr)
    for _ in range(100):
        lo = (g.uniform(size=8) < 0.3).astype(float)
        hi = np.maximum(lo, (g.uniform(size=8) < 0.7).astype(float))
        y = np.where(hi > lo, (g.uniform(size=8) < 0.5).astype(float), lo)
        assert simple(lo, hi)[0] <= pr.F(y) + 1e-6 * abs(pr.F(y))
    full, weak = a.solve(a.Prob(ins.class_a(8, 1, 0.9))), a.solve(a.Prob(ins.class_a(8, 1, 0.9)), bound="simple")
    assert weak["status"] == "optimal" and abs(weak["obj"] - full["obj"]) <= 1e-6 * abs(full["obj"]) and weak["nodes"] > full["nodes"]
    job = (5, 5, 50, 1, 0.3)
    best = b.solve(ins.class_b(*job), "highs", 120.0)["obj"]
    for mode in ("start", "simple"):
        r = b.solve(ins.class_b(*job), "highs", 120.0, relaxation=mode)
        assert r["status"] == "optimal" and abs(r["obj"] - best) <= 1e-6 * abs(best)


def test_memory_of_a_process_is_reported():
    import timing

    m = timing.peak_memory()
    assert m != m or m > 1.0  # megabytes, or nan where the system does not tell
