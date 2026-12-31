"""Section 4.2, "Detection": can a suboptimal result of the bounded model be recognized by evaluating the returned decision again?

Uses the recorded results of table2 (480 instances, revenue inside and outside the worst case) and of hardening (30 instances of
Class C, five bounds). No solver is involved in either: both evaluate the bounded model by complete enumeration.

BOTH DIMENSIONS. A result is flagged if the reported value differs from the recomputed cost of the returned decision by more
than 1e-6 in relative terms. The table counts the flags among the results with a suboptimal decision and among those with an
optimal decision. A flag therefore shows that the reported value is not the cost of the decision. It does not show that the
decision is suboptimal: a bound that is too small changes the value at the optimal decision as well."""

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
    print("%-34s %10s %12s %36s %10s %36s" % ("", "instances", "suboptimal", "reported value differs from true cost", "optimal", "reported value differs from true cost"))
    right = flagged = 0
    for name, wrong, differs in rows:
        n, k = int(wrong.sum()), int((wrong & differs).sum())
        total, found = total + n, found + k
        right, flagged = right + int((~wrong).sum()), flagged + int((~wrong & differs).sum())
        print("%-34s %10d %12d %36d %10d %36d" % (name, len(wrong), n, k, (~wrong).sum(), (~wrong & differs).sum()))
    print("A second evaluation of the returned decision exposes %d of %d suboptimal results." % (found, total))
    print("It also flags %d of the %d results with an optimal decision, whose reported value is incorrect as well." % (flagged, right))
    print("Threshold of a flag and of a suboptimal decision: a relative difference of more than 1e-6.")


def check_new():
    import hardening
    import table2

    table2.check_new()
    return hardening.check_new()
