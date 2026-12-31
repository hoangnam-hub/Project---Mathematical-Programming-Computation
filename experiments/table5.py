"""Table 5: prints the whole table as in the paper (Classes B and C), then BFBC against Gurobi on Class B with all bounds (part B of timing.py)."""

import numpy as np

import timing
from common import RECORDED, num, print_rows, whole

TITLE = "Table 5: comparison on Classes B and C"
RUNTIME = "10 hours, needs Gurobi"
METHODS = ["ours", "M=10", "M=100", "M=1e4", "ind", "direct"]


def run(folder, workers=1):
    timing.run(folder, ["B"])


def mean_time(g):
    """shifted geometric mean, shift 10 seconds; an instance that is not solved counts with the time limit"""
    t = np.where(g.correct, np.minimum(g.seconds, g.time_limit), g.time_limit)
    return np.exp(np.log(t + 10.0).mean()) - 10.0


def part(folder, name):
    """the runs of one part of the timing runs, and whether they had to be taken from the recorded results"""
    try:
        return timing.load(folder, name), False
    except SystemExit:
        return timing.load(RECORDED, name), True


def short(t):
    """a time as in Table 5: whole seconds, and one decimal below 3 seconds"""
    return "--" if np.isnan(t) else ("%.1f" % t if t < 3 else whole(t))


def cell(g):
    return [str(int(g.correct.sum())), short(mean_time(g))] if len(g) else ["--", "--"]


def nodes_row(groups):
    """median number of nodes over the solved instances: the row in LaTeX, and the same row as plain cells"""
    cells = [num(g[g.correct].nodes.median()) if len(g) and g.correct.any() else "--" for g in groups]
    return "Nodes & " + " & ".join("\\multicolumn{2}{c}{%s}" % c for c in cells) + "\\\\", " & ".join(["Nodes"] + [c + " & " for c in cells])


def paper_table(folder=RECORDED):
    """Table 5 as it is printed in the paper: Class B (command table5), its column "Proved" (command proved_bound),
    and Class C (command network). Returns the rows of the table in LaTeX."""
    (b, _), (v, old_v), (c, old_c) = part(folder, "B"), part(folder, "BV"), part(folder, "C")
    v = v[v.method == "valid"].merge(b[["I", "S", "seed"]].drop_duplicates(), on=["I", "S", "seed"])  # a sample has fewer instances
    rows = []
    for I, g in list(b.groupby("I")) + [("All", b)]:
        p = v if I == "All" else v[v.I == I]
        n = len(g[g.method == "ours"])
        proved = [str(int(p.correct.sum())) if len(p) == n else "%d/%d" % (p.correct.sum(), len(p)), short(mean_time(p))]
        cells = ["All of B" if I == "All" else "B, $I=%d$" % I] + cell(g[g.method == "ours"]) + proved
        for m in ("M=10", "M=1e4", "ind", "direct"):
            cells += cell(g[g.method == m])
        rows.append(" & ".join(cells) + "\\\\")
    plain = list(rows)
    for r, p in [nodes_row([b[b.method == "ours"], v] + [b[b.method == m] for m in ("M=10", "M=1e4", "ind", "direct")])]:
        rows.append(r), plain.append(p)
    for K, N in enumerate(sorted(set(c.N)), 2):
        g = c[c.N == N]
        cells = ["C, $K=%d$" % K]
        for m in ("ours", "valid", "M=10", "M=1e4", "ind", "direct"):
            cells += cell(g[g.method == m])
        rows.append(" & ".join(cells) + "\\\\"), plain.append(rows[-1])
    for r, p in [nodes_row([c[c.method == m] for m in ("ours", "valid", "M=10", "M=1e4", "ind", "direct")])]:
        rows.append(r), plain.append(p)
    head = ["instances"] + [t for m in ("BFBC", "Proved", "M=10", "M=10^4", "Indicator", "Products") for t in (m + ": solved", "time")]
    size = lambda d, k: int(d[d.method == "ours"].groupby(k).size().max())
    print("Table 5 %s. 'solved': instances solved correctly; 'time': shifted geometric mean in seconds" % ("as it is printed in the paper" if folder == RECORDED else "in the layout of the paper, for the runs in this folder"))
    print("(one decimal below 3 seconds). Rows of Class B: %d instances; rows of Class C: %d instances. 'Nodes': median over the solved instances." % (size(b, "I"), size(c, "N")))
    print_rows(head, plain)
    for old, what, command in ((old_v, "the column 'Proved'", "proved_bound"), (old_c, "the rows of Class C", "network")):
        if old:
            print("  Note: %s: recorded results, because this folder has no new runs for them (command %s --run)." % (what, command))
    print("  'Proved' (command proved_bound): Gurobi with the bound that is proved in advance. 8/8 means: 8 of the 10 instances of the")
    print("  row have such a bound, and all 8 are solved. The rows of Class C come from the command network.")
    return rows


def show(folder=RECORDED):
    table = paper_table(folder)
    print("\nClass B with all bounds that were tried, and comparisons instance by instance:")
    d = timing.load(folder, "B")
    rows = []
    for I, g in list(d.groupby("I")) + [("All", d)]:
        cells = [str(I)]
        for m in METHODS:
            h = g[g.method == m]
            cells += [str(int(h.correct.sum())), whole(mean_time(h)) if len(h) else "--"]
        rows.append(" & ".join(cells) + "\\\\")
    print_rows(["I"] + [t for m in METHODS for t in (m + " solved", "time")], rows)
    nodes = [whole(d[(d.method == m) & d.correct].nodes.median()) for m in METHODS]
    rows.append("Nodes & " + " & ".join("\\multicolumn{2}{c}{%s}" % n for n in nodes) + "\\\\")
    print("  median nodes over solved instances:", ", ".join("%s %s" % t for t in zip(METHODS, nodes)))
    p = d.pivot_table(index=["I", "S", "seed"], columns="method", values=["seconds", "correct"], aggfunc="first")
    for m in METHODS[1:]:
        if m not in p["seconds"]:
            continue
        both = (p["correct"]["ours"] == True) & (p["correct"][m] == True)  # noqa: E712
        r = p["seconds"][m][both] / p["seconds"]["ours"][both]
        print(
            "  against %-6s both solve %d, ours faster on %d, ratio of times: median %.1f, range %.2f to %.1f"
            % (m, both.sum(), (r > 1).sum(), r.median(), r.min(), r.max())
        )
    print("  largest multiplier in a correct solution: %.1f" % d[d.correct].Lmax.max())
    print("  incorrect results reported as optimal: %d" % int((d.optimal & ~d.correct).sum()))
    g = d[(d.method == "direct") & d.correct]
    if len(g):
        for I, h in g.groupby("I"):
            print("  products without a bound, I = %d: complete tree of %s nodes on %d of %d solved instances" % (I, whole(2 ** (I + 1) - 1), (h.nodes == 2 ** (I + 1) - 1).sum(), len(h)))
    if "ours_split" in set(d.method):
        g = d[d.no_root_rule == 1]
        print("  instances whose root node has no rule, seconds:")
        print(g.pivot_table(index=["I", "S", "seed"], columns="method", values="seconds").round(0).to_string())
    print("  speed check: %.2f to %.2f s" % (d.speed_check.min(), d.speed_check.max()))
    return table


def check_new():
    return timing.check_new("B")
