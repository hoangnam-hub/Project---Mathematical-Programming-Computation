"""Section 4.4: a comparison that does not depend on the units of the costs, on the 52 instances of Table 5 and of the benchmark
data for which a bound can be proved in advance.

The size of a proved bound M depends on the units: if all costs are multiplied by a positive number, the bound is multiplied by the
same number. The gap of the linear relaxation at the root node, in percent of the optimal cost, does not change. This experiment
computes this gap for the standard formulation with the proved bound (one linear program, no cuts of a solver) and compares it
with the root gap of BFBC and with the recorded times of both. It also prints the shares of the running time of BFBC."""

import numpy as np

import class_b_model as bm
import class_b_standard_formulation as usual_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists
import timing
import valid_bound_shared as valid
from common import RECORDED, compare, parallel, read, write

TITLE = "Root gaps with the proved bound, independent of the units (Section 4.4)"
RUNTIME = "15 minutes"
FILE = "scale_free.csv"
MAKE = {"B": ins.class_b, "C": ins.class_c, "OR": ins.benchmark}
PART = {"B": "BV", "C": "C", "OR": "OR"}


def root_gap(pr, M, best, build):
    c, A, lo, up, lb, ub = build(pr, M, True)[:6]
    return (best - 1000.0 * bm.lp(c, A, lo, up, lb, ub, ipm=True)[0]) / abs(best)


def one(job):
    kind, args = job[0], job[1:]
    pr = MAKE[kind](*args)
    seed, S = (args[0], args[3]) if kind == "OR" else (args[3], args[4])
    M = valid.by_cost(pr) if kind == "C" else valid.by_rule(pr, valid.known_decision(pr)[0])[0]
    d = timing.load(RECORDED, PART[kind])
    d = d[(d.I == pr.I) & (d.N == pr.N) & ((d.S - S).abs() < 1e-9) & (d.seed == seed)]
    if not M < np.inf or not len(d):  # a decision is forbidden: no bound
        return None
    best = d.best.iloc[0]
    gap = root_gap(pr, M, best, usual_c.build if kind == "C" else usual_b.build)
    return dict(kind=kind, I=pr.I, N=pr.N, S=S, seed=seed, best=best, proved_bound=M, gap_standard=gap)


def run(folder, workers):
    jobs = [("B",) + q for q in lists.TIMING_B] + [("C",) + q for q in lists.TIMING_C] + [("OR",) + q for q in lists.BENCHMARK]
    write(folder, FILE, [r for r in parallel(one, jobs, workers, "instances") if r], ["kind", "I", "N", "S", "seed"])


def winner(ours, standard):
    a, b = [r.seconds if r.correct else np.inf for r in (ours, standard)]
    return "neither" if a == b == np.inf else "BFBC" if a < b else "standard"


def show(folder=RECORDED):
    d = read(folder, FILE)
    rows = []
    for r in d.itertuples():
        t = timing.load(RECORDED, PART[r.kind])
        t = t[(t.I == r.I) & (t.N == r.N) & ((t.S - r.S).abs() < 1e-9) & (t.seed == r.seed)].set_index("method")
        rows.append((winner(t.loc["ours"], t.loc["valid"]), 100 * t.loc["ours"].root_gap))
    d["faster"], d["gap_ours"] = zip(*rows)
    print("Gap of the linear relaxation at the root node, in percent of the best known cost, without cuts of a solver:")
    print("  %-10s %9s %22s %30s %28s %6s %9s %8s" % ("class", "instances", "proved bound", "standard form., proved bound", "BFBC", "BFBC", "standard", "neither"))
    span = lambda s, f: "%s to %s, median %s" % tuple(f % v for v in (s.min(), s.max(), s.median()))
    for k, g in d.groupby("kind"):
        w = g.faster.value_counts()
        print("  %-10s %9d %22s %30s %28s %6d %9d %8d" % (k, len(g), "%.1f to %.1f" % (g.proved_bound.min(), g.proved_bound.max()), span(100 * g.gap_standard, "%.0f"), span(g.gap_ours, "%.1f"), w.get("BFBC", 0), w.get("standard", 0), w.get("neither", 0)))
    for k, p in (("B", "B"), ("C", "C"), ("OR", "OR")):
        t = timing.load(RECORDED, p)
        t = t[t.method == "ours"]
        print("  BFBC, class %-2s: %.0f%% of the time in linear programs, %.0f%% in the separation, %.0f%% in the search for a rule" % ((k,) + tuple(100 * t[c].sum() / t.seconds.sum() for c in ("lp_seconds", "sep_seconds", "rule_seconds"))))


def check_new():
    return compare(FILE, ["kind", "I", "N", "S", "seed"], ["proved_bound", "gap_standard"], 1e-3)
