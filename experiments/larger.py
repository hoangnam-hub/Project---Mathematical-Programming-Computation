"""Section 4.4, larger instances: our methods alone (parts AS and BS of timing.py)."""

import timing
from common import RECORDED, num, print_rows, whole

TITLE = "Larger instances (Section 4.4)"
RUNTIME = "75 minutes"


def run(folder, workers=1):
    timing.run(folder, ["BS", "AS"])


def show(folder=RECORDED):
    rows, a, b = [], timing.load(folder, "AS"), timing.load(folder, "BS")
    for label, d in (("A", a[a.method == "ours"]), ("B", b)):
        for (I, N), g in d.groupby(["I", "N"]):
            t = g.seconds.where(g.optimal, float("inf")).sort_values().tolist()
            k = len(t) // 2
            median = t[k] if len(t) % 2 else (t[k - 1] + min(t[k], g.time_limit.max())) / 2 if t[k - 1] < float("inf") else float("inf")
            f = lambda v: "limit" if v == float("inf") else "%.1f" % v
            rows.append(
                "%s & %d & %s & %d & %d & %s & %s & %s\\\\"
                % (label, I, num(N), len(g), g.optimal.sum(), f(median), f(t[-1]), whole(g.nodes.median()))
            )
    print_rows(["class", "I", "scenarios", "instances", "solved", "median s", "max s", "nodes"], rows)
    a_ours = a[a.method == "ours"]
    r = a_ours.groupby("I").root_gap.median()
    print("\nClass A, median gap at the root node:", ", ".join("%d: %.1f%%" % (i, 100 * v) for i, v in r.items()))
    e = a[(a.method == "enumeration") & (a.I == 20)].seconds
    if len(e):
        o = a_ours[a_ours.I == 20].seconds
        print("Complete enumeration at 20 facilities: %.0f to %.0f s; BFBC-S %.1f to %.1f s." % (e.min(), e.max(), o.min(), o.max()))
    u = a_ours[~a_ours.optimal]
    if len(u):
        print("Class A, not solved: %d, largest gap %.2f%%." % (len(u), 100 * u.gap.max()))
    u = b[~b.optimal]
    if len(u):
        print("Class B, not solved: %d, largest gap %.1f%%." % (len(u), 100 * u.gap.max()))
    big = b[b.I >= 20]
    if not len(big):
        return rows
    print(
        "Class B from 20 facilities: %.0f%% of the time in linear programs; at most %s constraints at a time, up to %s generated."
        % (100 * big.lp_seconds.sum() / big.seconds.sum(), num(big.peak_rows.max()).replace("{,}", ","), num(big.generated.max()).replace("{,}", ","))
    )
    return rows


def check_new():
    return timing.check_new("AS", "BS")
