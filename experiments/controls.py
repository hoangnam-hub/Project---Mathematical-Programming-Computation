"""Controlled comparisons (Online Resource 1): what do the parts of BFBC-S and BFBC contribute?

Part KA, Class A.  BFBC-S against the same tree, local search and branching rule with a simpler bound ("simple"): the service
                   costs are taken at the upper decision of the node, and the distribution of a site is any one whose mean and
                   second moment lie in the ranges of the node. 32 instances, 300 seconds. The simpler bound differs from the
                   bound of BFBC-S in three respects at once (the smallest instead of the worst-case expected cost, a relaxed
                   moment region, frozen service costs), so the comparison shows the gain of the complete bound of Section
                   3.4 and does not isolate the effect of the interpolation alone.
Part KB, Class B.  BFBC ("full") against the same tree with (a) the multiplied relaxation and its starting constraints only,
                   without separation ("start"), and (b) the bound of problem (24) alone ("simple"). The 40 instances of
                   Table 5, of which six have a forbidden decision, and the eight difficult instances of Section 4.5; 300 s.
                   Every run has its own process; "memory" is the largest memory of that process.
Part G1, Class B.  Gurobi with the proved bound and ONE thread, next to BFBC (one thread), on the 16 instances with the seeds 1
                   and 2. In Table 5, Gurobi uses four threads.
Inequalities.      The valid inequalities of Basciftci, Ahmed and Shen (2021, Proposition 3) state that the moment targets of a
                   site are attainable. They are not part of our standard formulation of Class A. For the 32 instances of part
                   KA the file controls_inequalities.csv records (a) the smallest value of their left-hand sides over ALL points
                   of the relaxation (y in [0,1], products relaxed), and (b) the root relaxation with and without them. A
                   positive value in (a) means that the relaxation implies them at every node.
Difficult.         For the eight difficult instances of Section 4.5 the file controls_difficult.csv records whether the root node
                   has an affine rule, and whether "open nothing" and "open everything" are forbidden. The extra inequality of
                   Proposition 4 (sum of y >= 1) can only be used if "open nothing" is forbidden.

The lower bound after 10 and 60 seconds is the bound of the node that the search takes from its list at that time (the search
is best-first, so this is the bound of the whole tree). The times of this command depend on the machine; nodes, linear programs
and rows do not."""

import numpy as np

import class_a_standard_formulation as usual_a
import class_b_model as bm
import class_b_solver as method_b
import instances as ins
import lists
import timing
import limits
from common import RECORDED, compare, parallel, read, write

TITLE = "Controlled comparisons: simpler bounds in the same tree, and Gurobi with one thread"
RUNTIME = "6 hours, part G1 needs Gurobi"
PARTS = ["KA", "KB", "G1"]
FILE = "controls_inequalities.csv"
FILE_D = "controls_difficult.csv"
KEY = ["I", "J", "N", "S", "seed"]


def rays(d):
    """the three extreme rays (alpha, delta, gamma) of Lemma 1 of Basciftci et al.: alpha + delta mu + gamma S >= 0"""
    return ((d[0] * d[1], -(d[0] + d[1]), 1.0), (d[-2] * d[-1], -(d[-2] + d[-1]), 1.0), (-d[0] * d[-1], d[0] + d[-1], -1.0))


def inequalities(job):
    I, seed, S = job
    inst = ins.class_a(I, seed, S)
    nI, nJ, d = inst["nI"], inst["nJ"], inst["d"]
    mubar, sigbar, lam_mu, lam_sig = inst["mubar"], inst["sigbar"], inst["lam_mu"], inst["lam_sig"]
    pairs = [(l, q) for l in range(nI) for q in range(l + 1, nI)]
    Yv = {pq: nI + k for k, pq in enumerate(pairs)}  # build_model creates y first and the products of two decisions next
    idx = list(range(nI)) + [Yv[pq] for pq in pairs]
    rows = []
    for j in range(nJ):
        Sbar = sigbar[j] ** 2 + mubar[j] ** 2
        Lam = -sigbar[j] ** 2 * lam_sig[j] + mubar[j] ** 2 * (2.0 * lam_mu[j] + lam_mu[j] ** 2)
        co = np.array([2.0 * mubar[j] ** 2 * lam_mu[j, l] * lam_mu[j, q] for l, q in pairs])
        for al, de, ga in rays(d):
            rows.append((np.r_[de * mubar[j] * lam_mu[j] + ga * Lam, ga * co], al + de * mubar[j] + ga * Sbar))
    # (a) smallest left-hand side over the relaxation of (y, Y): Y_lq <= y_l, Y_lq <= y_q, Y_lq >= y_l + y_q - 1, all in [0, 1]
    n, P = nI + len(pairs), len(pairs)
    A = np.zeros((3 * P, n))
    for k, (l, q) in enumerate(pairs):
        A[3 * k, [nI + k, l]] = 1, -1
        A[3 * k + 1, [nI + k, q]] = 1, -1
        A[3 * k + 2, [nI + k, l, q]] = 1, -1, -1
    lo, up = np.tile([-np.inf, -np.inf, -1.0], P), np.tile([0.0, 0.0, np.inf], P)
    smallest = min(bm.lp(coef, A, lo, up, np.zeros(n), np.ones(n))[0] + const for coef, const in rows)
    out = dict(I=I, S=S, seed=seed, inequalities=len(rows), smallest_value=smallest)
    # (b) the root relaxation of the standard formulation with the proved bounds, without and with the inequalities
    for name in ("without", "with"):
        Md, Mg = usual_a.certified_caps(inst, "in")[:2]
        m, const, _, _ = usual_a.build_model(inst, "in", Md, Mg)
        if name == "with":
            for coef, c0 in rows:
                m.con(idx, list(coef), lb=-c0)
        c, A2, rl, ru, l, u, _ = m.arrays()
        out["root_" + name] = bm.lp(c, A2, rl, ru, l, u, ipm=True)[0] + const
    return out


def difficult(job):
    """where the forbidden decisions of a difficult instance lie (no search: a few linear programs)"""
    I, J, N, seed, S = job
    pr = ins.class_b(I, J, N, seed, S)
    z0, z1 = np.zeros(I), np.ones(I)
    AL = method_b.Allowed(pr)
    return dict(
        I=I,
        J=J,
        N=N,
        S=S,
        seed=seed,
        root_rule=int(method_b.RuleCG(pr, z0, z1).feasible()),
        nothing_forbidden=int(AL.why_not(z0) is not None),
        everything_forbidden=int(AL.why_not(z1) is not None),
    )


def run(folder, workers=1):
    write(folder, FILE, parallel(inequalities, lists.TIMING_A + lists.EXTRA_A, workers, "instances (inequalities)"), ["I", "S", "seed"])
    if lists.CONTROL_FORBIDDEN:
        write(folder, FILE_D, parallel(difficult, lists.CONTROL_FORBIDDEN, workers, "difficult instances"), KEY)
    timing.run(folder, PARTS)


def extras(d):
    """the lower bounds after 10 and 60 seconds and the memory, from the column note"""
    for name, pattern in (("lb10", r"lb10=(\S+)"), ("lb60", r"lb60=(\S+)"), ("memory", r"mem=(\S+)")):
        d[name] = d.note.astype(str).str.extract(pattern)[0].astype(float)
    return d


def med(v, form="%.0f"):
    v = v[np.isfinite(v)]
    return form % np.median(v) if len(v) else "--"


def mean_time(g):
    """shifted geometric mean (shift 10 s); a run that the limit stopped counts with the limit"""
    t = np.where(g.correct, np.minimum(g.seconds, g.time_limit), g.time_limit)
    return np.exp(np.log(t + 10.0).mean()) - 10.0


def table(d, groups, methods, rows_too):
    head = "  %-36s %-12s %9s %8s %8s" + (" %10s" if rows_too else "") + " %9s %9s %12s %12s %12s"
    cells = ["instances", "bound", "solved", "nodes", "LPs"] + (["peak rows"] if rows_too else []) + ["memory", "time", "gap at 10 s", "gap at 60 s", "final gap"]
    print(head % tuple(cells))
    for name, g in groups:
        for m, label in methods.items():
            h = g[g.method == m]
            if not len(h):
                continue
            gap = lambda c: med(np.maximum(0.0, 100 * (h.best - h[c]) / h.best.abs()), "%.2f%%")  # noqa: E731
            cells = [name, label, "%d of %d" % (h.correct.sum(), len(h)), med(h.nodes), med(h.lps)] + ([med(h.peak_rows)] if rows_too else [])
            cells += [med(h.memory, "%.0f MB"), "%.1f s" % mean_time(h), gap("lb10"), gap("lb60"), gap("bound")]
            print(head % tuple(cells))
            name = ""


def show(folder=RECORDED):
    try:
        q = read(folder, FILE)
        print("Inequalities of Basciftci, Ahmed and Shen (Proposition 3) on the %d instances of part KA (%d inequalities):" % (len(q), q.inequalities.sum()))
        print("  smallest value of a left-hand side over the whole relaxation: %.0f (positive: the relaxation implies all of them)" % q.smallest_value.min())
        print("  largest change of the root relaxation when they are added: %.1e (relative)" % ((q.root_with - q.root_without).abs() / q.root_without.abs()).max())
    except (OSError, SystemExit):
        print("The inequalities are not checked yet.")
    try:
        a = extras(timing.load(folder, "KA"))
    except SystemExit:
        a = None
        print("\nNo runs of part KA yet.")
    if a is not None:
        print("\nPart KA, Class A: BFBC-S and the same tree with the simpler bound (time limit %.0f s; medians; time: shifted geometric mean)" % a.time_limit.max())
        table(a, [("I = %d" % I, g) for I, g in a.groupby("I")] + [("all", a)], {"ours": "BFBC-S", "ours simple": "simple"}, False)
        p = a.pivot_table(index=KEY, columns="method", values=["nodes", "seconds", "correct"], aggfunc="first")
        both = (p["correct"]["ours"] == True) & (p["correct"]["ours simple"] == True)  # noqa: E712
        r, t = (p["nodes"]["ours simple"] / p["nodes"]["ours"])[both], (p["seconds"]["ours simple"] / p["seconds"]["ours"])[both]
        print("  solved by both: %d; nodes with the simple bound / nodes of BFBC-S: median %.0f, %.0f to %.0f; ratio of the times: median %.1f, %.1f to %.0f" % (both.sum(), r.median(), r.min(), r.max(), t.median(), t.min(), t.max()))
        by = lambda v, form: ", ".join("I = %d: %s" % (I, form % x) for I, x in v.groupby(level=0).median().items())  # noqa: E731
        print("  medians by size: nodes simple / BFBC-S: %s; times simple / BFBC-S: %s; the simple bound is faster on %d of %d" % (by(r, "%.1f"), by(t, "%.1f"), (t < 1).sum(), len(t)))
        for m, label in (("ours", "BFBC-S"), ("ours simple", "simple")):
            h = a[a.method == m]
            print("  %-6s median nodes, LPs, seconds, root gap by size: %s; root gap %.2f%% to %.2f%%" % (label, "; ".join("I = %d: %.0f, %.0f, %.2f, %.2f%%" % (I, g.nodes.median(), g.lps.median(), g.seconds.median(), 100 * g.root_gap.median()) for I, g in h.groupby("I")), 100 * h.root_gap.min(), 100 * h.root_gap.max()))
    try:
        b = extras(timing.load(folder, "KB"))
    except SystemExit:
        b = None
        print("\nNo runs of part KB yet.")
    if b is not None:
        rec = timing.load(RECORDED, "B")
        forbidden = set(map(tuple, rec[rec.no_root_rule == 1][KEY].drop_duplicates().values))
        hard = set((I, J, N, S, seed) for I, J, N, seed, S in lists.LIMITS_FORBIDDEN)
        kind = np.array(["hard" if k in hard else ("forbidden" if k in forbidden else "plain") for k in map(tuple, b[KEY].values)])
        names = {"forbidden": "Table 5, a forbidden decision", "hard": "the difficult instances of Sect. 4.5"}
        print("\nPart KB, Class B: BFBC and two weaker bounds in the same tree (time limit %.0f s; medians; time: shifted geometric mean)" % b.time_limit.max())
        groups = [("every decision allowed, I = %d" % I, g) for I, g in b[kind == "plain"].groupby("I")] + [("every decision allowed, all", b[kind == "plain"])]
        table(b, [g for g in groups if len(g[1])] + [(names[k], b[kind == k]) for k in names if (kind == k).any()], {"ours": "full", "ours start": "start", "ours simple": "problem (24)"}, True)
        pl = b[kind == "plain"].pivot_table(index=KEY, columns="method", values=["nodes", "seconds"], aggfunc="first")
        if len(pl) and {"ours", "ours start", "ours simple"} <= set(pl["nodes"].columns):
            by = lambda v, form: ", ".join("I = %d: %s" % (I, form % x) for I, x in v.groupby(level=0).median().items())  # noqa: E731
            ts, tp = pl["seconds"]["ours start"] / pl["seconds"]["ours"], pl["seconds"]["ours simple"] / pl["seconds"]["ours"]
            print("  every decision allowed, medians by size: nodes start / full: %s; nodes (24) / full: %s" % (by(pl["nodes"]["ours start"] / pl["nodes"]["ours"], "%.0f"), by(pl["nodes"]["ours simple"] / pl["nodes"]["ours"], "%.0f")))
            print("  every decision allowed: start is faster than full on %d of %d (smallest ratio of the times %.2f); (24) is faster than full on %d (%s)" % ((ts < 1).sum(), len(ts), ts.min(), (tp < 1).sum(), ", ".join("I = %d: %d of %d" % (I, (x < 1).sum(), len(x)) for I, x in tp.groupby(level=0))))
        hd = b[kind == "hard"]
        if len(hd):
            print("  the difficult instances one by one (seconds and nodes; * = stopped by the limit):")
            for (I, N, S), g in hd.groupby(["I", "N", "S"]):
                cell = lambda m: "".join("%6.0f s%s %6d nodes" % (h.seconds, " " if h.correct else "*", h.nodes) for h in g[g.method == m].itertuples())  # noqa: E731
                print("    I = %d, N = %4d, S = %.1f   full %s   start %s   (24) %s" % (I, N, S, cell("ours"), cell("ours start"), cell("ours simple")))
            fs = hd.pivot_table(index=["I", "N", "S"], columns="method", values=["nodes", "lb10", "lb60", "correct"], aggfunc="first")
            same = (fs["nodes"]["ours"] == fs["nodes"]["ours start"]) & (fs["lb60"]["ours"] == fs["lb60"]["ours start"]) & (fs["correct"]["ours"] == False)  # noqa: E712
            print("  full and start process the same nodes, with the same bounds after 60 seconds, on %d of the %d that full does not solve (%s nodes)" % (same.sum(), (fs["correct"]["ours"] == False).sum(), ", ".join("%d" % v for v in fs["nodes"]["ours"][same])))  # noqa: E712
            try:
                old = read(RECORDED, limits.FILE_B).set_index(["I", "N", "S"])
                new = hd[hd.method == "ours"].set_index(["I", "N", "S"]).reindex(old.index)
                both = (old.status == "optimal") & (new.correct == True)  # noqa: E712
                print("  earlier series of these runs, several at a time (command limits): solved %d of %d, here %d; solved in both: %d, nodes then and now %s, seconds %s" % ((old.status == "optimal").sum(), len(old), (new.correct == True).sum(), both.sum(), ", ".join("%d and %d" % (x, y) for x, y in zip(old.nodes[both], new.nodes[both])), ", ".join("%.0f and %.0f" % (x, y) for x, y in zip(old.seconds[both], new.seconds[both]))))  # noqa: E712
            except (OSError, SystemExit):
                pass
        try:
            q = read(folder, FILE_D)
            print("  the difficult instances: an affine rule on the whole root node on %d of %d; \"open nothing\" forbidden on %d, \"open everything\" on %d" % (q.root_rule.sum(), len(q), q.nothing_forbidden.sum(), q.everything_forbidden.sum()))
            print("  (the extra inequality of Proposition 4, sum of y >= 1, needs \"open nothing\" to be forbidden: it %s)" % ("is not used on any of them" if q.nothing_forbidden.sum() == 0 else "can be used on %d" % q.nothing_forbidden.sum()))
        except (OSError, SystemExit):
            pass
    try:
        g1 = timing.load(folder, "G1")
    except SystemExit:
        g1 = None
        print("\nNo runs of part G1 yet (Gurobi with one thread).")
    if g1 is not None:
        name = "Gurobi" if (g1.solver == "gurobi").any() else "HiGHS"
        o, v = g1[g1.method == "ours"].set_index(KEY), g1[g1.method == "valid 1 thread"].set_index(KEY)
        both = o.correct & v.correct
        r = (v.seconds / o.seconds)[both]
        print("\nPart G1, Class B: %s with the proved bound and one thread, next to BFBC (one thread), %d instances, time limit %.0f s" % (name, len(o), o.time_limit.max()))
        print("  solved: BFBC %d, %s %d, both %d; BFBC faster on %d of these; time of %s / time of BFBC: quartiles %.2f / %.2f / %.2f, range %.2f to %.1f" % (o.correct.sum(), name, v.correct.sum(), both.sum(), (r > 1).sum(), name, r.quantile(0.25), r.median(), r.quantile(0.75), r.min(), r.max()))
        try:
            if name != "Gurobi":
                raise SystemExit
            four = timing.load(RECORDED, "BV")
            four = four[four.method == "valid"].set_index(KEY).reindex(v.index)
            ok = v.correct & (four.correct == True)  # noqa: E712
            k = (v.seconds / four.seconds)[ok]
            print("  against the runs with four threads (part BV): solved %d with one thread and %d with four; time with one thread / time with four: median %.2f, range %.2f to %.1f" % (v.correct.sum(), int((four.correct == True).sum()), k.median(), k.min(), k.max()))  # noqa: E712
            o4 = timing.load(RECORDED, "BV")
            o4 = o4[o4.method == "ours"].set_index(KEY).reindex(v.index)
            b4 = (four.correct == True) & (o4.correct == True)  # noqa: E712
            r4 = (four.seconds / o4.seconds)[b4]
            print("  the same instances in part BV (Gurobi with four threads): time of Gurobi / time of BFBC: quartiles %.2f / %.2f / %.2f" % (r4.quantile(0.25), r4.quantile(0.5), r4.quantile(0.75)))
        except SystemExit:
            pass
        u = v[~v.correct]
        if len(u):
            print("  not solved with one thread: %s; cost of the returned decision above the optimum: %s; time of BFBC there: %s" % ("; ".join("I = %d, S = %.1f, seed %d" % (k[0], k[3], k[4]) for k in u.index), ", ".join("%.2f%%" % x for x in 100 * (u.true_value - u.best) / u.best.abs()), ", ".join("%.0f s" % x for x in o.seconds.reindex(u.index))))
        print("  shifted geometric mean of the time: BFBC %.1f s, %s with one thread %.1f s" % (mean_time(o), name, mean_time(v)))


def check_new():
    ok = compare(FILE, ["I", "S", "seed"], ["smallest_value", "root_without", "root_with"], 1e-5)
    try:
        ok = compare(FILE_D, KEY, ["root_rule", "nothing_forbidden", "everything_forbidden"]) and ok
    except SystemExit:
        print("\nThe check of the difficult instances was not run (expected with --sample).")
    return timing.check_new(*PARTS) and ok
