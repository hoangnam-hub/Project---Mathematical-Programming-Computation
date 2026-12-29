"""The main findings of the paper, computed live in less than a minute, without a commercial solver."""

import glob
import os
import time

import numpy as np

import certificate_check as checker
import class_a_solver as method_a
import class_a_standard_formulation as usual_a
import class_b_solver as method_b
import class_c_standard_formulation as usual_c
import instances as ins
import root_gap
from common import ROOT

TITLE = "Tour: the main findings, computed now, without a commercial solver"


def head(k, text):
    print("\n%d. %s\n%s" % (k, text, "-" * 100), flush=True)


def main():
    t0, passed = time.time(), []

    def ok(condition, text):
        passed.append(bool(condition))
        print("   [%s] %s" % ("ok" if condition else "DIFFERENT FROM THE PAPER", text), flush=True)

    head(1, "A bound that is too small gives a suboptimal plan with an optimality gap of zero (Figure 1a, Section 4.2)")
    inst = ins.class_a(5, 1, 0.9)
    caps = np.full(inst["nJ"], 100.0)
    model, const, yv, _ = usual_a.build_model(inst, "in", caps, caps)
    q = usual_a.solve(model, [], "highs", 600.0)
    y = np.array([round(q["x"][k]) for k in yv], float)
    reported, true = -(q["obj"] + const), -usual_a.true_value(inst, "in", y)
    pr = method_a.Prob(inst)
    best = -pr.enum()[0]
    r = method_a.solve(pr, 600.0)
    print("   HiGHS, fixed bound M = 100:      gap %.0f, reported worst-case profit %9s" % (q["gap"], "{:,.0f}".format(reported)))
    print("   the same plan, evaluated again:                                   %9s" % "{:,.0f}".format(true))
    print("   best of all 32 plans (enumeration):                               %9s" % "{:,.0f}".format(best))
    print("   BFBC-S, no bound:                                                 %9s" % "{:,.0f}".format(-r["obj"]))
    ok(abs(reported - 2353) < 1 and abs(true - 17205) < 1 and abs(best - 20082) < 1, "the three numbers of Figure 1(a): 2,353 / 17,205 / 20,082")
    ok(abs(-r["obj"] - best) < 1e-6 * best, "BFBC-S returns the enumerated optimum")

    head(2, "A valid bound is expensive, and Theorem 1 predicts when (Figure 2, Section 4.3)")
    print("   Network hardening with 32 lines, valid bound M = 10^4. Theorem 1: the loss is limited for S <= 6/13 = 0.46153...,")
    print("   and grows without limit for larger S.")
    print("   %-10s %28s %22s" % ("S", "root gap of the relaxation", "nodes used by HiGHS"))
    gaps, nodes = [], []
    for S in (0.4615, 0.4616, 0.50):
        pr = ins.class_c(32, 8, 2, 1, S)
        own = method_b.solve(pr, "highs", 600.0)
        c, A, lo, up, l, u = usual_c.build(pr, 1e4, True)[:6]
        gaps.append((own["obj"] - 1000 * root_gap.relax(c, A, lo, up, l, u)) / own["obj"])
        nodes.append(usual_c.solve(pr, 1e4, "highs", 600.0, 1)["nodes"])
        print("   %-10.4f %27.0f%% %22d" % (S, 100 * gaps[-1], nodes[-1]), flush=True)
    ok(gaps[1] > 2 * gaps[0] and gaps[2] > 50 * gaps[0], "the root gap changes its behaviour between S = 0.4615 and S = 0.4616")
    ok(nodes[1] > 3 * nodes[0], "so does the size of the search tree")

    head(3, "Without a bound the relaxation stays strong (Section 4.4)")
    print("   The last instance (S = 0.50), BFBC, no bound: root gap %.2f%%, %d node(s), %.1f s" % (max(0.0, 100 * (own["obj"] - own["root"]) / own["obj"]), own["nodes"], own["seconds"]))
    pr = method_a.Prob(ins.class_a(8, 1, 0.9))
    r, best = method_a.solve(pr, 600.0), pr.enum()[0]
    print("   Class A, 8 facilities, BFBC-S: %d nodes, %.2f s (Gurobi with M = 10^6 needs 2^9 - 1 = 511 nodes, Table 4)" % (r["nodes"], r["seconds"] if "seconds" in r else float("nan")))
    ok((own["obj"] - own["root"]) / own["obj"] < 0.01, "root gap below 1% where the standard relaxation has {:,.0f}%".format(100 * gaps[2]))
    ok(abs(r["obj"] - best) < 1e-6 * abs(best) and r["nodes"] < 60, "the optimum of all 256 plans, in %d nodes" % r["nodes"])

    head(4, "The optimum can be verified without any solver, in integer arithmetic (Section 4.5)")
    path = os.path.join(ROOT, "certificates", "certificate_I30_N500_S0.3_seed1.json")
    q = checker.check(path, False)
    print("   %s: 30 facilities, 500 scenarios, proved relative gap %.1e" % (os.path.basename(path), q["gap"]))
    ok(q["gap"] < 1e-6, "certificate accepted; %d more in the folder certificates/" % (len(glob.glob(os.path.join(ROOT, "certificates", "*.json"))) - 1))

    print("\n%s (%.0f seconds)" % ("ALL FINDINGS CONFIRMED" if all(passed) else "SOME RESULTS DIFFER FROM THE PAPER", time.time() - t0))
    return all(passed)
