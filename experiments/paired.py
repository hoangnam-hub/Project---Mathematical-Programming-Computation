"""Section 4.4, instance by instance: BFBC against Gurobi on the standard formulation with the bound that is proved in advance.

For every group of instances the command prints, from the recorded timing runs (parts BV, BT, C and OR of timing.py):
  - which method solved each instance: both, only one, or none;
  - on the instances that both solved, the ratio of the times (Gurobi / BFBC): quartiles and range;
  - for a run that the time limit stopped: the primal gap (cost of its best decision against the best known cost) and the dual
    gap (best known cost against its lower bound). Such a run has no time to solution. In a mean time it counts with the time
    limit, which is a lower bound on the time that it would have needed;
  - the time of Gurobi with and without the time to compute the bound.
THE REFERENCE of an instance is the smallest recomputed cost over all runs of the instance, with and without a bound. It is
proved optimal up to 1e-6 by BFBC, which uses no bound, on all instances of Class B, and by Gurobi with a proved bound on the
instances of Class C and on five of the six benchmark instances (the sixth has only a best known cost).
GUROBI uses four threads and BFBC one (HiGHS with one thread)."""

import numpy as np

import timing
from common import RECORDED

TITLE = "Section 4.4: BFBC and Gurobi with the proved bound, instance by instance"
RUNTIME = "uses the recorded timing runs (commands proved_bound, network, benchmark, extra)"
KEY = ["I", "J", "N", "S", "seed"]


def run(folder, workers=1):
    print("This command only reads the timing runs. Run proved_bound, network, benchmark and extra with --run to repeat them.")


def gaps(g):
    """primal and dual gap of the stopped runs, in percent of the best known cost"""
    primal = 100 * (g.true_value - g.best) / g.best.abs()
    dual = 100 * (g.best - g["bound"]) / g.best.abs()
    return primal, dual


def group(name, d, ours, other, bound_seconds=None):
    a, b = d[d.method == ours].set_index(KEY), d[d.method == other].set_index(KEY)
    b = b.reindex(a.index)
    both, only_a, only_b = a.correct & b.correct, a.correct & ~b.correct, ~a.correct & b.correct
    limit = float(a.time_limit.max())
    print("\n%s: %d instances, time limit %.0f s" % (name, len(a), limit))
    print("  solved by both %d, only by BFBC %d, only by Gurobi %d, by none %d" % (both.sum(), only_a.sum(), only_b.sum(), (~a.correct & ~b.correct).sum()))
    if both.any():
        r = (b.seconds / a.seconds)[both]
        q = r.quantile([0.25, 0.5, 0.75])
        print("  solved by both: BFBC faster on %d; time of Gurobi / time of BFBC: quartiles %.2f / %.2f / %.2f, range %.2f to %.1f" % ((r > 1).sum(), q[0.25], q[0.5], q[0.75], r.min(), r.max()))
        if bound_seconds is not None:
            t = bound_seconds.reindex(a.index)
            r2 = ((b.seconds + t) / a.seconds)[both]
            print("  with the time to compute the bound (%.1f to %.1f s): BFBC faster on %d; median ratio %.2f" % (t[both].min(), t[both].max(), (r2 > 1).sum(), r2.median()))
    for label, g, h in (("Gurobi", b[~b.correct], a), ("BFBC", a[~a.correct], b)):
        if len(g):
            p, q = gaps(g)
            other_time = h.seconds.reindex(g.index).where(h.correct.reindex(g.index))
            text = "  %s stopped by the time limit on %d: primal gap %.2f%% to %.2f%%, dual gap %.1f%% to %.1f%%"
            print(text % (label, len(g), p.min(), p.max(), q.min(), q.max()), end="")
            print("; time of the other method on these: %s" % ", ".join("not solved" if np.isnan(v) else "%.0f s" % v for v in other_time))
    mean = lambda t: np.exp(np.log(t + 10.0).mean()) - 10.0  # noqa: E731
    ta, tb = np.where(a.correct, a.seconds, limit), np.where(b.correct, b.seconds, limit)
    print("  shifted geometric mean of the times (shift 10 s; a stopped run counts with the limit): BFBC %.1f s, Gurobi %.1f s" % (mean(ta), mean(tb)))


def show(folder=RECORDED):
    try:
        v, bt = timing.load(RECORDED, "BV"), timing.load(RECORDED, "BT")
    except SystemExit:
        return print("The timing runs are not recorded yet.")
    t = bt[(bt.method == "class B") & bt.optimal].set_index(KEY).seconds
    group("Class B, proved bound (Table 5, column 'Proved')", v, "ours", "valid", t)
    b = timing.load(RECORDED, "B")
    group("Class B, M = 10, which is valid but not known in advance (Table 5, column 'M=10')", b, "ours", "M=10")
    c = timing.load(RECORDED, "C")
    c = c[c.time_limit == 600.0]
    group("Class C, proved bound (Table 5, rows of Class C)", c, "ours", "valid")
    o = timing.load(RECORDED, "OR")
    t = bt[(bt.method == "benchmark") & bt.optimal].set_index(KEY).seconds
    group("Benchmark data, proved bound", o, "ours", "valid", t)
    print("\nBFBC is faster where a small bound cannot be proved (Class B), and Gurobi where one can (Class C and the benchmark data).")
