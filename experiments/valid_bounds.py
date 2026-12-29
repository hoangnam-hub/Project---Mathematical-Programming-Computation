"""Section 4.3: bounds that can be proved in advance, compared with the largest optimal multipliers.

Class A: sensitivity of the worst case; compared by enumeration of all decisions.
Class B: a distribution rule with a slack (valid_bound_shared.py). On small instances the bound is compared with the largest
sum of multipliers over all optimal dual solutions of all decisions; there, the bound is computed for the most expensive decision.
Class C: Lemma S1 of Online Resource 1; on the small instances compared with the smallest correct bound of six decisions, computed with
zero multipliers for the lower conditions."""

import numpy as np

import class_a_model as am
import class_a_standard_formulation as uf
import class_b_model as bm
import valid_bound_shared as vb
import instances as ins
import lists
from common import RECORDED, compare, parallel, read, write

TITLE = "Bounds on the multipliers that can be proved in advance"
RUNTIME = "3 minutes"
FILE = "valid_bounds.csv"
FILE_SHARED = "valid_bounds_shared.csv"
FILE_C = "valid_bounds_class_c.csv"


def one(job):
    I, seed, S, variant = job
    inst = ins.class_a(I, seed, S)
    Y = am.all_binary(I)
    mu, S2, _ = am.moments(inst, Y)
    theta = am.service_cost(inst, Y)
    if variant == "in":
        theta = theta - inst["r"] * inst["d"][None, None, :]
    W = am.worst_case_primal(inst, theta, mu, S2)
    delta, gamma = uf.multiplier_ranges(inst, theta, mu, S2, W)  # largest value over all optimal dual solutions
    bound_d, bound_g, _, _ = uf.certified_caps(inst, variant)
    return dict(
        I=I,
        S=S,
        seed=seed,
        revenue="inside" if variant == "in" else "outside",
        largest_delta=delta.max(),
        largest_gamma=gamma.max(),
        bound_delta=bound_d.max(),
        bound_gamma=bound_g.max(),
        one_number=max(bound_d.max(), bound_g.max()),
        ratio_delta=(delta.max(axis=0) / bound_d).max(),
        ratio_gamma=(gamma.max(axis=0) / bound_g).max(),
    )


def largest_sum(pr, y, hv, value):
    """largest sum(L) over all optimal dual solutions at y, in units of 1000"""
    A = np.vstack([np.c_[np.ones(pr.N), pr.R.T], np.r_[1.0, pr.u0 + pr.U @ y][None]])
    lo, up = np.r_[hv, -bm.INF], np.r_[np.full(pr.N, bm.INF), value + 1e-9 * max(1.0, abs(value))]
    m = len(pr.u0)
    v, _ = bm.lp(np.r_[0.0, -np.ones(m)], A, lo, up, np.r_[-bm.INF, np.zeros(m)], np.full(m + 1, bm.INF))
    return -v


def shared(job):
    kind, args = job[0], job[1:]
    pr = ins.class_b(*args[:5])
    row = dict(kind=kind, I=pr.I, N=pr.N, J=args[1], S=args[4], seed=args[3], known_cost=vb.known_decision(pr)[0], checked=0, largest_sum=np.nan)
    if pr.I <= 8 and args[1] <= 10:  # test: the bound for the most expensive decision covers all decisions
        Y = am.all_binary(pr.I)
        F = [pr.F(y) for y in Y]
        row["known_cost"], row["checked"] = max(F), len(Y)
        row["largest_sum"] = max(largest_sum(pr, y, pr.h(y)[0] / vb.H, (v - pr.f @ y) / vb.H) for y, v in zip(Y, F))
    row["bound"], row["slack"] = vb.by_rule(pr, row["known_cost"])
    return row


def needed(pr, y):
    """smallest M for which the dual at y has an optimal solution with multipliers of at most M, and zero for the lower conditions"""
    m, hv, V = len(pr.u0), pr.h(y)[0] / vb.H, (pr.F(y) - pr.f @ y) / vb.H
    A = np.vstack([np.c_[np.ones(pr.N), pr.R.T, np.zeros(pr.N)], np.r_[1.0, pr.u0 + pr.U @ y, 0.0][None], np.c_[np.zeros(m), np.eye(m), -np.ones(m)]])
    lo, up = np.r_[hv, -bm.INF, np.full(m, -bm.INF)], np.r_[np.full(pr.N, bm.INF), V + 1e-9 * max(1.0, abs(V)), np.zeros(m)]
    ub = np.r_[bm.INF, np.full(m // 2, bm.INF), np.zeros(m - m // 2), bm.INF]
    return bm.lp(np.r_[np.zeros(m + 1), 1.0], A, lo, up, np.r_[-bm.INF, np.zeros(m + 1)], ub)[0]


def class_c(job):
    pr = ins.class_c(*job)
    row = dict(Ih=job[0], Ig=job[1], K=job[2], seed=job[3], S=job[4], bound=vb.by_cost(pr), largest_needed=np.nan)
    if job in lists.HARDENING_SMALL:
        g = np.random.default_rng(1)
        Y = [np.zeros(pr.I), np.ones(pr.I)] + [g.integers(0, 2, pr.I).astype(float) for _ in range(4)]
        row["largest_needed"] = max(needed(pr, y) for y in Y)
    return row


def run(folder, workers):
    jobs = [j + (v,) for j in lists.VALID_BOUNDS for v in ("in", "out")]
    write(folder, FILE, parallel(one, jobs, workers, "cases"), ["revenue", "I", "S", "seed"])
    jobs = [("B",) + j for j in lists.MEASURED_B] + [("B",) + j[:5] for j in lists.ENUMERATION_B if j[5] == lists.TIGHT]
    write(folder, FILE_SHARED, parallel(shared, jobs, workers, "instances"), ["kind", "I", "J", "N", "S", "seed"])
    write(folder, FILE_C, parallel(class_c, list(dict.fromkeys(lists.HARDENING_SMALL + lists.TIMING_C + lists.THRESHOLD)), workers, "Class C, instances"), ["Ih", "K", "S", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    print(
        "%d cases. Largest optimal multiplier divided by its valid bound: %.3f (mean condition), %.3f (second moment)."
        % (len(d), d.ratio_delta.max(), d.ratio_gamma.max())
    )
    r = [(S, max(np.max(b) for b in uf.certified_caps(ins.class_a(I, seed, S), "in")[:2])) for I, seed, S in lists.TIMING_A]
    for S in (0.3, 0.9):
        v = [x for s, x in r if s == S]
        print("The instances of Table 4, S = %.1f: valid bound as one number between %.0f and %.0f." % (S, min(v), max(v)))
    d = read(folder, FILE_SHARED)
    b = d[(d.kind == "B") & (d.J == 20)]
    g = b[b.bound.notna()]
    print(
        "\nClass B, 24 instances of Table 5 (seeds 1 to 3): %d have a distribution rule with a slack (%.3f to %.3f); bound from %.0f to %.0f, median %.0f."
        % (len(g), g.slack.min(), g.slack.max(), g.bound.min(), g.bound.max(), g.bound.median())
    )
    print("  For the other %d a decision is forbidden, and there is no such bound." % (len(b) - len(g)))
    e = d[d.largest_sum.notna() & d.bound.notna()]
    print(
        "  %d small instances, %d decisions: largest sum of multipliers divided by the bound: at most %.3f."
        % (len(e), e.checked.sum(), (e.largest_sum / e.bound).max())
    )
    c = read(folder, FILE_C)
    big = c[(c.Ih == 32) & (c.S.isin([0.5, 0.9])) & (c.seed <= 3)]
    print("\nClass C, the 12 instances of Table 5: bound of Lemma S1 from %.2f to %.2f." % (big.bound.min(), big.bound.max()))
    print(
        "  All %d instances: bound from %.2f to %.2f."
        % (len(c), c.bound.min(), c.bound.max())
    )
    c = c[c.largest_needed.notna()]
    print("  %d small instances, six decisions each: largest needed bound divided by the bound of Lemma S1: at most %.4f." % (len(c), (c.largest_needed / c.bound).max()))


def check_new():
    compare(FILE_C, ["Ih", "K", "S", "seed"], ["bound"], 1e-3)
    compare(FILE_SHARED, ["kind", "I", "J", "N", "S", "seed"], ["known_cost", "bound"], 1e-3)
    return compare(FILE, ["revenue", "I", "S", "seed"], ["largest_delta", "largest_gamma", "one_number"], 1e-4)
