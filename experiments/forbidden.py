"""Section 2.3, second effect of a bound: the standard formulation without the constraints that exclude decisions with an empty
ambiguity set, on the four instances in which "open nothing" is forbidden; and a check of the formulation with them."""

import os

import numpy as np

import class_b_model as bm
import class_b_standard_formulation as usual
import instances as ins
import lists
import timing
from common import RECORDED, compare, read, write, ystr

TITLE = "Forbidden decisions in the standard formulation"
RUNTIME = "2 hours, needs Gurobi (the check of the corrected formulation: 2 minutes, HiGHS)"
FILE, FILE_CHECK = "forbidden.csv", "forbidden_check.csv"
SMALL = [(6, 20, 100, 5, 0.3), (6, 20, 100, 8, 0.3), (6, 20, 100, 11, 0.3), (6, 20, 100, 20, 0.3)]


def record(pr, M, exclude, solver, limit):
    r = usual.solve(pr, M, solver, limit, 4, exclude)
    pr.cache = {}
    true = None if r["y"] is None else pr.F(r["y"])
    return dict(
        status={"status_5": "unbounded"}.get(r["status"], r["status"]),
        reported=r["val"],
        seconds=r["sec"],
        y=ystr(r["y"]),
        true_cost=np.nan if true is None else true,
        decision_forbidden=int(r["y"] is not None and true is None),
    )


def run(folder, workers=1):
    rows = []
    for I, J, N, seed, S in SMALL:
        pr = ins.class_b(I, J, N, seed, S)
        best, forbidden = bm.enum(pr)
        for M in (10.0, 1e4):
            rows.append(dict(I=I, S=S, seed=seed, M="%g" % M, forbidden=forbidden, enumeration=best, **record(pr, M, True, "highs", 600.0)))
            print("  ", rows[-1], flush=True)
    write(folder, FILE_CHECK, rows)
    why = timing.gurobi_ready()
    if why:
        print("Gurobi cannot be used here (%s); the runs without the excluding constraints are skipped." % why)
        return
    rows = []
    for I, J, N, seed, S in lists.FORBIDDEN:
        pr = ins.class_b(I, J, N, seed, S)
        for M in (10.0, 100.0, 1e4, "ind"):
            rows.append(dict(I=I, S=S, seed=seed, M=M if M == "ind" else "%g" % M, **record(pr, M, False, "gurobi", 600.0)))
            print("  ", rows[-1], flush=True)
    write(folder, FILE, rows)


def show(folder=RECORDED):
    if not os.path.exists(os.path.join(folder, FILE)):
        print("The runs without the excluding constraints need Gurobi. These are the recorded ones.")
    d = read(folder if os.path.exists(os.path.join(folder, FILE)) else RECORDED, FILE)
    print("Without the excluding constraints (Gurobi, 600 s). decision_forbidden = 1: the returned decision has an empty ambiguity set.")
    d = d[["I", "S", "seed", "M", "status", "reported", "true_cost", "decision_forbidden"]]
    print(d.round({"reported": 0, "true_cost": 0}).to_string(index=False))
    c = read(folder, FILE_CHECK)
    ok = (c.status == "optimal") & ((c.true_cost - c.enumeration).abs() <= 1e-5 * c.enumeration.abs())
    print(
        "\nWith the excluding constraints, small instances with forbidden decisions: %d of %d runs return the enumerated optimum."
        % (ok.sum(), len(c))
    )


def check_new():
    return compare(FILE_CHECK, ["I", "S", "seed", "M"], ["enumeration", "status", "true_cost"], 1e-5)
