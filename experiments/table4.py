"""Table 4: Class A, BFBC-S against Gurobi with seven treatments of the products (part A of timing.py), and with the revenue
outside the worst case and for 12 and 15 facilities (part AX, command extra)."""

import numpy as np

import timing
from common import RECORDED, print_rows, whole

TITLE = "Table 4: comparison on Class A"
RUNTIME = "20 minutes, needs Gurobi"
NAMES = {
    "ours": "BFBC-S (Section~\\ref{sec:sites})",
    "direct": "Products as they are",
    "indicator": "Indicator constraints",
    "M=1e6": "$M=10^6$",
    "cert_uniform": "Proved bound, uniform",
    "cert_site": "Proved bound, per site",
    "M=100": "$M=100$",
    "M=1e8": "$M=10^8$",
}


def run(folder, workers=1):
    timing.run(folder, ["A"])


def show(folder=RECORDED):
    d = timing.load(folder, "A")
    key = ["I", "S", "seed"]
    d = d.join(d[d.method == "ours"].set_index(key).seconds.rename("ours_seconds"), on=key)
    d["ratio"] = d.seconds / d.ours_seconds
    try:
        x = timing.load(folder, "AX")
    except SystemExit:
        x = d[:0]
    med = lambda I, m: "--" if not ((x.I == I) & (x.method == m)).any() else ("%.2f" if m == "ours" else "%.1f" if I == 8 else "%.0f") % x[(x.I == I) & (x.method == m)].seconds.median()
    rows = []
    for m, name in NAMES.items():
        g = d[d.method == m]
        if not len(g):
            continue
        cells = [name, g.optimal.sum(), g.value_ok.sum(), g.set_ok.sum(), ("%.2f" if m == "ours" else "%.1f") % g.seconds.median()]
        cells += ["" if m == "ours" else med(8, m + " out"), whole(g.nodes.median()), med(12, m), "" if m == "ours" else med(12, m + " out")]
        h = x[(x.I == 15) & x.method.isin([m, m + " out"])]
        cells.append("--" if not len(h) else "%d of %d" % (h.correct.sum(), len(h)))
        rows.append(" & ".join(str(c) for c in cells) + "\\\\")
    print("Medians of the times in seconds; 'in' and 'out': the revenue is inside or outside the worst case.")
    print_rows(["method", "optimal", "value", "set", "8: in", "out", "nodes", "12: in", "out", "15: solved"], [r.replace("\\ref{sec:sites}", "3.4") for r in rows])
    ours, others = d[d.method == "ours"], d[d.method != "ours"]
    print("\nBFBC-S: %d to %d nodes." % (ours.nodes.min(), ours.nodes.max()))
    if len(others):
        print("Smallest ratio of times, over all instances and all settings of the solver: %.1f." % others.ratio.min())
    g = d[d.method == "M=100"]
    e = (g.reported - g.best).abs() / g.best.abs()
    if len(g):
        print("M=100: reported value differs from the true one by %.0f%% to %.0f%%." % (100 * e.min(), 100 * e.max()))
    g = d[(d.method == "M=1e8") & d.optimal & ~d.set_ok]
    for r in g.itertuples():
        print(
            "M=1e8: reported optimal, but the returned set costs %.1f%% more (S=%.1f, seed %d)."
            % (100 * (r.true_value - r.best) / abs(r.best), r.S, r.seed)
        )
    print("Speed check: %.2f to %.2f s." % (d.speed_check.min(), d.speed_check.max()))
    return rows


def check_new():
    return timing.check_new("A")
