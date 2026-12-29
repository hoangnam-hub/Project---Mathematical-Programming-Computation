"""A quick check of the installation: small instances of every kind, each compared with complete enumeration."""

import json
import os
import tempfile
import time


import certificate_check as checker
import certificate_write as writer
import class_a_solver as method_a
import class_a_standard_formulation as usual_a
import class_b_model as bm
import class_b_solver as method_b
import class_b_standard_formulation as usual_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists

TITLE = "Quick check of the installation"


def main():
    failed, t0 = [], time.time()

    def check(text, ok, detail=""):
        print("   %-90s %s %s" % (text, "ok" if ok else "FAILED", detail), flush=True)
        if not ok:
            failed.append(text)

    near = lambda a, b, tol=1e-6: a is not None and abs(a - b) <= tol * max(1.0, abs(b))
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.addMVar(2500)
        m.optimize()
        gurobi = "works, version %d.%d.%d" % gp.gurobi.version()
    except ImportError:
        gurobi = "not installed (needed only for the baseline of Tables 3 to 5 and for Figure 2)"
    except Exception as e:
        gurobi = "installed, but without a full licence: %s" % str(e)[:80]
    print("   Gurobi:", gurobi)

    for I, seed, S in ((5, 1, 0.6), (8, 1, 0.9)):
        pr = method_a.Prob(ins.class_a(I, seed, S))
        best, _ = pr.enum()
        r = method_a.solve(pr, 120.0)
        check(
            "Class A, %d facilities: BFBC-S returns the enumerated optimum" % I,
            r["status"] == "optimal" and near(r["obj"], best),
            "(%.3f)" % best,
        )
    inst = ins.class_a(5, 1, 0.6)
    pr = method_a.Prob(inst)
    best, y = pr.enum()
    check("Class A: evaluation by linear programs in the probabilities agrees", near(usual_a.true_value(inst, "in", y), best))
    d, g, kind = usual_a.caps_for("cert_uniform", *usual_a.certified_caps(inst, "in")[:2])
    model, const, yv, _ = usual_a.build_model(inst, "in", d, g, kind)
    r = usual_a.solve(model, [], "highs", 300.0)
    check("Class A: the standard formulation with a valid bound returns the optimum", near(r["obj"] + const, best, 1e-5), "(%.0f s)" % r["seconds"])

    pr = ins.class_b(6, 10, 100, 1, 0.3)
    best, _ = bm.enum(pr)
    pr.cache = {}
    r = method_b.solve(pr, "highs", 120.0)
    check("Class B: BFBC returns the enumerated optimum", r["status"] == "optimal" and near(r["obj"], best), "(%.3f)" % best)
    c, _ = writer.make(ins.class_b(6, 10, 100, 1, 0.3), *lists.TIGHT)
    with tempfile.TemporaryDirectory() as t:
        path = os.path.join(t, "c.json")
        with open(path, "w") as f:
            json.dump(c, f)
        q = checker.check(path, False)
    check(
        "Class B: its certificate is accepted by the exact checker",
        q["lower"] <= best + 1e-3 and q["upper"] >= best - 1e-3 and q["gap"] < 2e-6,
        "(gap %.0e)" % q["gap"],
    )

    pr = ins.class_b(6, 20, 100, 5, 0.3)
    best, forbidden = bm.enum(pr)
    for use_cut in (True, False):
        pr.cache = {}
        r = method_b.solve(pr, "highs", 120.0, use_cut=use_cut)
        check(
            "Class B with a forbidden decision, %s: the enumerated optimum" % ("extra inequality" if use_cut else "splitting"),
            forbidden == 1 and r["status"] == "optimal" and near(r["obj"], best) and r["cut"] == int(use_cut),
            "(%d nodes)" % r["nodes"],
        )
    r = usual_b.solve(pr, 10.0, "highs", 300.0, 1, True)
    check(
        "Class B with a forbidden decision: the standard formulation, M = 10, returns the optimum", near(pr.F(r["y"]), best, 1e-5), "(%.0f s)" % r["sec"]
    )
    import itertools

    import numpy as np

    pr = ins.class_c(6, 4, 1, 1, 0.5)
    best = min(pr.F(np.array(y, float)) for y in itertools.product([0, 1], repeat=pr.I))
    pr.cache = {}
    r = method_b.solve(pr, "highs", 120.0)
    check("Class C (network hardening): BFBC returns the enumerated optimum", r["status"] == "optimal" and near(r["obj"], best), "(%.3f)" % best)
    r = usual_c.solve(pr, 10.0, "highs", 120.0, 1)
    check("Class C: the standard formulation, M = 10, returns the optimum", near(r["val"], best, 1e-5) and near(pr.F(r["y"]), best, 1e-5))
    print("   %s (%.0f seconds)" % ("ALL CHECKS PASSED" if not failed else "%d CHECKS FAILED" % len(failed), time.time() - t0))
    return not failed
