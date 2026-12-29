"""Section 4.2, "Detection": can a suboptimal result of the bounded model be recognized by evaluating the returned decision again?

Uses the recorded results of table2 (480 instances, revenue inside and outside the worst case) and of hardening (30 instances of
Class C, five bounds). No solver is involved in either: both evaluate the bounded model by complete enumeration."""

import lists
from common import RECORDED, read
from table2 import flags

TITLE = "Section 4.2: detection of suboptimal results"
RUNTIME = "10 minutes"


def run(folder, workers):
    import hardening
    import table2

    table2.run(folder, workers)
    hardening.run(folder, workers)


def show(folder=RECORDED):
    total = found = 0
    d = flags(read(folder, "table2.csv"))
    rows = [("Class A, M = 100, revenue %s" % v, d[v + "_set_wrong"], (d[v + "_reported"] - d[v + "_true"]).abs() > 1e-6 * d[v + "_true"].abs()) for v in ("inside", "outside")]
    c = read(folder, "hardening.csv")
    for b in lists.HARDENING_BOUNDS:
        k = "b%03d" % round(100 * b)
        wrong = (c["true_" + k] - c.optimal_cost) > 1e-6 * c.optimal_cost.abs()
        rows.append(("Class C, M = %.2f" % b, wrong, (c["reported_" + k] - c["true_" + k]).abs() > 1e-6 * c["true_" + k].abs()))
    print("%-34s %10s %12s %36s" % ("", "instances", "suboptimal", "reported value differs from true cost"))
    for name, wrong, differs in rows:
        n, k = int(wrong.sum()), int((wrong & differs).sum())
        total, found = total + n, found + k
        print("%-34s %10d %12d %36d" % (name, len(wrong), n, k))
    print("A second evaluation of the returned decision exposes %d of %d suboptimal results." % (found, total))


def check_new():
    import hardening
    import table2

    table2.check_new()
    return hardening.check_new()
