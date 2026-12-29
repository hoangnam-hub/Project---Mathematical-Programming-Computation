"""Section 4.3, within one instance class: the same Class B instances with ambiguity sets of different width.

The width e replaces the number 0.1 of Table 1: the mean demand lies within a factor 1 -+ e and the second moment within a factor
1 -+ 2e of its target. Nothing else changes. Theorem 1 says when a large bound weakens the relaxation of the standard formulation:
exactly if the ambiguity sets of all decisions have no common member. This is a linear feasibility problem (column "common").
For every instance: the smallest bound that can be proved in advance, the gap of the linear relaxation of the standard formulation
with this bound at the root node, and the root gap and the number of nodes of BFBC."""

import numpy as np

import class_b_model as bm
import class_b_solver as method_b
import class_b_standard_formulation as usual_b
import instances as ins
import lists
import valid_bound_shared as valid
from common import RECORDED, compare, parallel, read, write

TITLE = "One instance class, ambiguity sets of different width (Section 4.3)"
RUNTIME = "10 minutes"
FILE = "width.csv"


def common_member(pr):
    """is there one distribution that satisfies the conditions of every decision?"""
    b = pr.u0 + np.minimum(pr.U, 0.0).sum(1)  # the smallest right-hand sides over all decisions
    A = np.vstack([np.ones((1, pr.N)), pr.R])
    v, _ = bm.lp(np.zeros(pr.N), A, np.r_[1.0, np.full(len(b), -bm.INF)], np.r_[1.0, b], np.zeros(pr.N), np.full(pr.N, bm.INF))
    return v is not None


def one(job):
    I, J, N, seed, S, e = job
    pr = ins.class_b(I, J, N, seed, S, *lists.band(e))
    r = method_b.solve(pr, "highs", 900.0)
    best = r["obj"]
    pr.cache = {}
    M = valid.by_rule(pr, valid.known_decision(pr)[0])[0]
    gap = np.nan
    if M == M:
        c, A, lo, up, lb, ub = usual_b.build(pr, M, True)[:6]
        gap = (best - 1000.0 * bm.lp(c, A, lo, up, lb, ub, ipm=True)[0]) / abs(best)
    return dict(I=I, J=J, N=N, seed=seed, S=S, width=e, status=r["status"], optimal_cost=best, common=int(common_member(pr)), proved_bound=M, gap_standard=gap, gap_ours=(best - r["root"]) / abs(best), nodes_ours=r["nodes"])


def run(folder, workers):
    write(folder, FILE, parallel(one, lists.WIDTH, workers, "instances"), ["I", "J", "N", "S", "seed", "width"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    print("Median over the instances with the same S and width; gaps in percent of the optimal cost.")
    print("  %4s %6s %10s %13s %15s %20s %10s %11s" % ("S", "width", "instances", "common member", "proved bound", "gap, standard form.", "gap, BFBC", "nodes, BFBC"))
    for (S, e), g in d.groupby(["S", "width"]):
        print("  %4.1f %6.2f %10d %13s %15.0f %20.1f %10.1f %11.0f" % (S, e, len(g), "%d of %d" % (g.common.sum(), len(g)), g.proved_bound.median(), 100 * g.gap_standard.median(), 100 * g.gap_ours.median(), g.nodes_ours.median()))
    for k, name in ((1, "with"), (0, "without")):
        g = d[d.common == k]
        print("Instances %s a common member: %d; bound %.0f to %.0f; gap of the standard formulation %.1f%% to %.1f%%" % (name, len(g), g.proved_bound.min(), g.proved_bound.max(), 100 * g.gap_standard.min(), 100 * g.gap_standard.max()))


def check_new():
    return compare(FILE, ["I", "J", "N", "seed", "S", "width"], ["optimal_cost", "common", "proved_bound", "gap_standard"], 1e-3)
