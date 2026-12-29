"""The example of the introduction: one instance with five facilities, solved with several bounds and by BFBC-S.

It needs no Gurobi: the bounded model is solved by HiGHS, an open-source solver, to a gap of zero."""

import numpy as np

import class_a_solver as method_a
import class_a_standard_formulation as uf
import instances as ins
from common import RECORDED, compare, read, write, ystr

TITLE = "Section 1: the example of the introduction"
RUNTIME = "20 seconds"
FILE = "example.csv"
I, SEED, S = 5, 1, 0.9
BOUNDS = (100.0, 300.0, 1000.0)


def run(folder, workers):
    inst = ins.class_a(I, SEED, S)
    rows = []
    for M in BOUNDS:
        caps = np.full(inst["nJ"], M)
        model, const, yv, _ = uf.build_model(inst, "in", caps, caps)
        r = uf.solve(model, [], "highs", 600.0)
        y = np.array([round(r["x"][k]) for k in yv], dtype=float)
        rows.append(
            dict(method="standard model, M = %g" % M, status=r["status"], gap=r["gap"], plan=ystr(y), reported_profit=-(r["obj"] + const), true_profit=-uf.true_value(inst, "in", y))
        )
    problem = method_a.Prob(inst)
    r = method_a.solve(problem, 600.0)
    y = np.asarray(r["y"], dtype=float)
    rows.append(dict(method="BFBC-S", status=r["status"], gap=max(0.0, (r["obj"] - r["bound"]) / abs(r["obj"])), plan=ystr(y), reported_profit=-r["obj"], true_profit=-uf.true_value(inst, "in", y)))
    best, y = problem.enum()
    rows.append(dict(method="all 32 plans compared", status="optimal", gap=0.0, plan=ystr(y), reported_profit=-best, true_profit=-uf.true_value(inst, "in", y)))
    write(folder, FILE, rows, [])


def show(folder=RECORDED):
    print("%-24s %-9s %-24s %18s %20s" % ("", "status", "plan (1 = open)", "reported profit", "true worst case"))
    for r in read(folder, FILE).itertuples(index=False):
        print("%-24s %-9s %-24s %18s %20s" % (r.method, r.status, " ".join(r.plan[1:]), "{:,.0f}".format(r.reported_profit), "{:,.0f}".format(r.true_profit)))
    print("The true worst case is computed by linear programs in the probabilities, without dual variables and without a bound.")


def check_new():
    return compare(FILE, ["method"], ["reported_profit", "true_profit"], 1e-4)
