"""Section 4.4: Class B on benchmark data for facility location from the OR-Library (part OR of timing.py), and
the question which formulation is faster, depending on the bound that can be proved in advance (parts BV, C and OR).

Costs, capacities and mean demands are those of the files cap41, cap71 (16 facilities), cap81 and cap101 (25 facilities);
all have 50 customers. The scenarios and the effect of the decision on the demand are added by us (instances.draw_benchmark).
As in all instances of Class B, the capacity limits how much one facility can send to one customer. In cap71 and cap101 it is
never binding."""

import numpy as np

import class_b_model as bm
import instances as ins
import timing
from common import RECORDED, whole

TITLE = "Section 4.4: benchmark data of the OR-Library"
RUNTIME = "6 hours, needs Gurobi"
NAMES = {"ours": "BFBC", "M=10": "Gurobi, M=10", "valid": "Gurobi, proved bound"}


def run(folder, workers=1):
    timing.run(folder, ["OR"])


def data_check():
    """without uncertainty and without a decision effect our model of cap71 must have the optimal value published with the data"""
    data = ins.draw_benchmark(71, 100, 1)
    data["scenarios"] = data["base_demand"][:, None]
    pr = bm.Shared(data, 0.0, r=0.0)
    y = (np.arange(1, 2**pr.I)[:, None] >> np.arange(pr.I)) & 1  # all decisions that open something
    service = data["unit_cost"] * data["base_demand"][:, None]
    cost = y @ pr.f
    for j in range(pr.J):
        cost = cost + np.where(y == 1, service[j], np.inf).min(axis=1)
    k = int(np.argmin(cost))
    ours = 100.0 * (pr.h(y[k].astype(float))[0][0] + pr.f @ y[k])
    print("  data check, cap71 without uncertainty: optimal value %.3f, published value 932615.750" % ours)
    return abs(ours - 932615.75) < 1e-3 and abs(100.0 * cost[k] - ours) < 1e-3


def which_formulation(folder):
    """BFBC against Gurobi with the proved bound, on all instances for which such a bound exists, by the size of the bound"""
    groups = {}
    for part, name in (("C", "Class C"), ("OR", "benchmark data"), ("BV", "Class B")):
        try:
            d = timing.load(folder, part)
        except SystemExit:
            continue
        for _, g in d.groupby(["I", "N", "S", "seed"]):
            ours, proved = g[g.method == "ours"], g[g.method == "valid"]
            if len(ours) and len(proved):
                ours, proved = ours.iloc[0], proved.iloc[0]
                a, b = [r.seconds if r.correct else np.inf for r in (ours, proved)]
                winner = "none" if a == b == np.inf else "ours" if a < b else "standard"
                groups.setdefault(name, []).append((float(str(proved.note).split("=")[1]), winner))
    print("\n  Which formulation is faster? Standard formulation with the bound proved in advance, against BFBC")
    print("  instances         number   proved bound          standard faster   ours faster   neither solved")
    for name, rows in groups.items():
        w = [r[1] for r in rows]
        bounds = "%.1f to %.1f" % (min(r[0] for r in rows), max(r[0] for r in rows))
        print("  %-15s %6d     %-22s %8d %15d %13d" % (name, len(rows), bounds, w.count("standard"), w.count("ours"), w.count("none")))


def show(folder=RECORDED):
    data_check()
    try:
        d = timing.load(folder, "OR")
    except SystemExit:
        return print("No runs with the data of the OR-Library are recorded yet (part OR of the timing runs).")
    print("  data     facilities  S    method                 status       seconds   nodes  largest multiplier  value            cost of the decision   gap %")
    for (I, seed, S), g in d.groupby(["I", "seed", "S"]):
        for m in NAMES:
            for r in g[g.method == m].itertuples():
                flag = "" if r.correct else "  <-- not solved" if not r.optimal else "  <-- INCORRECT"
                print("  cap%-5d %6d     %-4g %-22s %-11s %8.1f %7s  %14.2f  %14.4f  %14.4f     %8.2f%s" % (seed, I, S, NAMES[m], r.status, r.seconds, whole(r.nodes), r.Lmax, r.reported, r.true_value, 100 * r.gap, flag))
    for m in NAMES:
        g = d[d.method == m]
        if len(g):
            print("  %-22s solved %d of %d" % (NAMES[m], g.correct.sum(), len(g)))
    print("  speed check: %.2f to %.2f s" % (d.speed_check.min(), d.speed_check.max()))
    which_formulation(folder)


def check_new():
    return timing.check_new("OR")
