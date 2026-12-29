"""How to solve your own decision-dependent model. Run:  python examples/own_model.py

Two warehouses can be protected against a storm. Without protection, warehouse 1 is hit with a probability of at most 0.30 and
warehouse 2 of at most 0.20; protection cuts these numbers to 0.10 and 0.05. Nothing else is known about the probabilities, in
particular not whether both are hit together. Four scenarios: nobody is hit, only 1, only 2, both. We minimize the cost of
protection plus the worst-case expected damage. A backup generator (third decision) halves every damage."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solvers"))
from generic_model import Model, enumerate_all, solve  # noqa: E402

cost = [12, 8, 15]  # protect 1, protect 2, generator
damage = [0, 100, 80, 200]  # one number per scenario

psi = [[0, 1, 0, 1], [0, 0, 1, 1]]  # condition 1: P(1 is hit), condition 2: P(2 is hit)
beta0 = [0.30, 0.20]  # upper bounds without protection
beta1 = [[-0.20, 0, 0], [0, -0.15, 0]]  # effect of every decision on the bounds
pieces = [[(d, [0, 0, -0.5 * d])] for d in damage]  # h_n(y) = damage_n (1 - 0.5 y_3); more pairs make h_n a maximum

if __name__ == "__main__":
    model = Model(cost, psi, beta0, beta1, pieces)
    r = solve(model)
    print("BFBC, no bound on multipliers: %s, cost %.4f, decision %s, %d nodes" % (r["status"], r["value"], r["decision"], r["nodes"]))
    best, y = enumerate_all(model)
    print("all 8 decisions compared:            optimal, cost %.4f, decision %s" % (best, list(y)))
    assert abs(r["value"] - best) < 1e-6 * max(1, abs(best))
