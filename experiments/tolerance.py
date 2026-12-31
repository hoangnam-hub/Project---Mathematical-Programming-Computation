"""Table 3: errors through the integrality tolerance, predicted before the run (Proposition 2).

A solver accepts a decision whose components lie within the tolerance d of 0 or 1. In the standard formulation with a bound M
every product may then miss its value by up to k = M d. Let B(k) be the optimal value of the model in which every product may miss
its value by k. By Proposition 2 (i), no point within the tolerance has a value below B(k) - c d. If the multipliers in the solution
of the model are at most M - k, the lowest value within the tolerance is at most B(k) + c d (Proposition 2 (iii)). The column "limit"
of Table 3 is the leading term 100 (F* - B(k)) / |F*|; the function remainder gives a bound on the other term, 100 c d / |F*|. The model needs only a small bound: Lemma S1 of
Online Resource 1 shows that its multipliers are at most by_cost(pr) + 2 k (valid_bound_shared.py). It is solved here by HiGHS.

limit    the largest possible error on the 80 network instances of the threshold test, for six products k
large    the same on both sides of the threshold S = 6/13 for k = 1, 10, 100
solvers  HiGHS and SCIP with their own tolerance 1e-6 and M = 1e5, so k = 0.1 (SCIP needs "pip install pyscipopt")
The errors of Gurobi come from the timing runs (parts TH and TO of timing.py)."""

import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import class_c_standard_formulation as usual_c
import instances as ins
import lists
import valid_bound_shared as valid
from common import RECORDED

TITLE = "Table 3: errors through the integrality tolerance"
RUNTIME = "10 minutes; 60 minutes with the runs of HiGHS and SCIP"
FILE = "tolerance.csv"
PRODUCTS = (0.00001, 0.001, 0.01, 0.1, 1.0, 10.0)
H = 1000.0
REACHED = 1e-3  # a run reaches the limit if its error differs from the leading term by at most this many percentage points


def highs(c, A, lo, up, lb, ub, I, limit, gap=1e-6):
    import highspy

    i32, h, n = lambda a: np.asarray(a, np.int32), highspy.Highs(), len(c)
    for k, v in dict(output_flag=False, threads=1, time_limit=float(limit), mip_rel_gap=gap).items():
        h.setOptionValue(k, v)
    A = A.tocsr()
    h.addVars(n, lb, ub)
    h.changeColsCost(n, i32(np.arange(n)), c)
    h.addRows(A.shape[0], lo, up, A.nnz, i32(A.indptr[:-1]), i32(A.indices), A.data)
    h.changeColsIntegrality(I, i32(np.arange(I)), np.array([highspy.HighsVarType.kInteger] * I))
    h.run()
    f = h.getInfo()
    status = {"kOptimal": "optimal", "kTimeLimit": "time_limit"}.get(h.getModelStatus().name, h.getModelStatus().name)
    return status, f.objective_function_value * H, np.array(h.getSolution().col_value), int(f.mip_node_count)


def scip(c, A, lo, up, lb, ub, I, limit, gap=1e-6):
    from pyscipopt import Model, quicksum

    m = Model()
    m.hideOutput()
    m.setParam("limits/time", limit)
    m.setParam("limits/gap", gap)
    end = lambda v: None if np.isinf(v) else float(v)
    x = [m.addVar(lb=end(lb[j]), ub=end(ub[j]), obj=float(c[j]), vtype="B" if j < I else "C") for j in range(len(c))]
    A = A.tocsr()
    for r in range(A.shape[0]):
        s = slice(A.indptr[r], A.indptr[r + 1])
        e = quicksum(float(v) * x[j] for j, v in zip(A.indices[s], A.data[s]))
        if np.isfinite(lo[r]):
            m.addCons(e >= float(lo[r]))
        if np.isfinite(up[r]):
            m.addCons(e <= float(up[r]))
    m.optimize()
    if not m.getNSols():
        return m.getStatus(), np.nan, None, m.getNTotalNodes()
    status = {"gaplimit": "optimal", "timelimit": "time_limit"}.get(m.getStatus(), m.getStatus())
    return status, m.getObjVal() * H, np.array([m.getVal(v) for v in x]), m.getNTotalNodes()


def relaxed(pr, k, limit=600.0):
    """lowest value if every product may miss its value by k; by Lemma S1 the bound on the multipliers cuts off no optimum"""
    M = 30.0 + 3.0 * k
    assert M >= valid.by_cost(pr) + 2 * k
    c, A, lo, up, lb, ub, w = usual_c.build(pr, M)
    P, lo, up = len(w[3]), lo.copy(), up.copy()
    up[-2 * P : -P] += k  # w <= M y + k
    lo[-P:] -= k  # w >= L - M (1 - y) - k
    status, value, x, nodes = highs(c, A, lo, up, lb, ub, pr.I, limit)
    top = x[w[0] : w[1]].max()
    assert top < 0.99 * M, "the bound on the multipliers is active"
    return status, value, x, nodes, top


def remainder(pr):
    """the constant c of Proposition 2: fixed costs, and the largest change of a scenario cost (Online Resource 1)"""
    return np.abs(pr.f).sum() + (pr.member @ (pr.wgt.max(1) * pr.inc.sum(1))).max()


def one(job):
    what, (Ih, Ig, K, seed, S), k = job
    pr = ins.class_c(Ih, Ig, K, seed, S)
    t = time.time()
    if what in ("limit", "large"):
        status, value, x, nodes, top = relaxed(pr, k)
    else:
        M = k / 1e-6
        c, A, lo, up, lb, ub, w = usual_c.build(pr, M)
        status, value, x, nodes = (highs if what == "highs" else scip)(c, A, lo, up, lb, ub, pr.I, 60.0)
        top = np.nan if x is None else x[w[0] : w[1]].max()
    y = None if x is None else np.round(x[: pr.I])
    true = np.nan if y is None else pr.F(y)
    return dict(what=what, S=S, seed=seed, product=k, status=status, value=value, true_value=true, nodes=nodes, top=top, seconds=round(time.time() - t, 2))


def jobs(what):
    if what == "limit":
        return [(what, q, k) for k in (0.0,) + PRODUCTS for q in lists.THRESHOLD]
    if what == "large":
        return [(what, q, k) for k in (1.0, 10.0, 100.0) for q in lists.THRESHOLD if q[4] in (0.4615, 0.4616)]
    return [(what, q, 0.1) for q in lists.THRESHOLD]


def run(folder, workers=1, parts=("limit", "large", "highs", "scip")):
    path = os.path.join(folder, FILE)
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["what"], r["S"], r["seed"], r["product"]) for r in rows}
    for what in parts:
        if what == "scip":
            try:
                import pyscipopt  # noqa: F401
            except ImportError:
                print("SCIP is not installed (pip install pyscipopt); its runs are left out.")
                continue
        todo = [j for j in jobs(what) if (what, j[1][4], j[1][3], j[2]) not in done]
        with Pool(workers) as p:
            for n, r in enumerate(p.imap_unordered(one, todo, chunksize=1), 1):
                rows.append(r)
                pd.DataFrame(rows).to_csv(path, index=False)
                if n % 20 == 0 or n == len(todo):
                    print("%-7s %d of %d" % (what, n, len(todo)), flush=True)


def optimum(d):
    """optimal cost of every instance; k = 0 gives the exact model"""
    g = d[(d.what == "limit") & (d["product"] == 0.0)]
    assert (g.status == "optimal").all()
    return g.set_index(["S", "seed"]).value


def paper_table(folder, limit, best):
    """Table 3 as it is printed in the paper: one row for every pair of M and tolerance. The column "limit" is computed here
    without Gurobi; the other columns are the runs of Gurobi (command solver_effects, parts TH and TO of the timing runs).
    Returns the rows of the table in LaTeX."""
    import timing
    from common import print_rows

    try:
        g = pd.concat([timing.load(folder if os.path.exists(os.path.join(folder, timing.FILE)) else RECORDED, p) for p in ("TH", "TO")])
    except SystemExit:
        print("Table 3 needs the runs of Gurobi (command solver_effects), which are not there yet.\n")
        return []
    g = g.join(g[g.method == "valid"].set_index(["S", "seed"]).best.rename("optimum"), on=["S", "seed"])
    g = g[np.array([(S, seed) in best.index for S, seed in zip(g.S, g.seed)])]  # a sample has fewer instances
    pairs = {"M=100": (1e2, 1e-5), "M=1e3": (1e3, 1e-5), "M=1e4": (1e4, 1e-5), **timing.TOLERANCES}
    power = lambda v: int(round(np.log10(v)))
    pct = lambda v: "0" if v < 0.05 else "%.1f" % v
    rows = []
    for m, (M, tol) in sorted(pairs.items(), key=lambda p: (power(p[1][0] * p[1][1]), p[1][0])):
        h = g[g.method == m]
        if not len(h):
            continue
        k = float("%.0e" % (M * tol))
        top = np.median([limit[(S, seed, k)] for S, seed in best.index])
        e = 100 * (h.reported - h.optimum).abs() / h.optimum.abs()
        sub = h.true_value - h.optimum > timing.COST_TOL * h.optimum.abs()
        extra = 100 * ((h.true_value - h.optimum) / h.optimum.abs()).max()
        cells = ["$10^{%d}$" % power(M), "$10^{%d}$" % power(tol), "$10^{%d}$" % power(M * tol), "%.2f" % top if top < 0.1 else "%.1f" % top]
        cells += [pct(e.median()), pct(e.max()), str(int((e > 100 * timing.VALUE_TOL).sum())), str(int(sub.sum())), pct(extra)]
        rows.append(" & ".join(cells) + "\\\\")
    if folder == RECORDED:
        print("Table 3 as it is printed in the paper: Gurobi on %d instances of Class C; every bound M is valid." % len(best))
    else:
        print("Table 3 in the layout of the paper, for the %d instances of this run; the columns of Gurobi are its runs on these instances." % len(best))
    print("Errors and extra costs in percent of the optimal cost; 'limit': median of the leading term of the limit in Proposition 2.")
    head = ["M", "tol", "M*tol", "limit", "median error", "largest error", "incorrect values", "suboptimal decisions", "largest extra cost"]
    print_rows(head, [r.replace("^{", "^").replace("}$", "$") for r in rows])
    print()
    return rows


def show(folder=RECORDED):
    from common import read

    d = read(folder, FILE)
    best = optimum(d)
    d["best"] = [best[(r.S, r.seed)] for r in d.itertuples()]
    d["error"] = 100 * (d.best - d.value) / d.best.abs()
    d["extra"] = 100 * (d.true_value - d.best) / d.best.abs()
    limit = d[d.what == "limit"].set_index(["S", "seed", "product"]).error
    table = paper_table(folder, limit, best)
    large = d[d.what == "limit"].set_index(["S", "seed", "product"]).top  # largest multiplier in the solution of the model
    print("Leading term of the limit for the error that the tolerance of a solver can cause, in percent of the optimal cost (%d instances):" % len(best))
    print(limit.groupby("product").describe()[["count", "min", "50%", "max"]].round(2).to_string())
    g = d[d.what == "large"]
    if len(g):
        print("\nThe same on both sides of the threshold 6/13 = 0.46154, median of five instances:")
        print(g.pivot_table(index="S", columns="product", values="error", aggfunc="median").round(1).to_string())
    print("\nOther solvers with their own tolerance 1e-6 and M = 1e5, time limit 60 seconds:")
    for what in ("highs", "scip"):
        g = d[d.what == what]
        if not len(g):
            print("  no runs of", what)
            continue
        above = sum(r.error > limit[(r.S, r.seed, 0.1)] for r in g.itertuples())
        done = g[g.status == "optimal"]
        print("  %-5s %d runs, %d reported as optimal; %d of these with a suboptimal decision, up to %.1f%% more expensive" % (what, len(g), len(done), (done.extra > 1e-3).sum(), done.extra.max()))
        print("        largest error of the value in all runs %.1f%%; errors above the limit: %d" % (g.error.max(), above))
    try:
        import timing

        t = [timing.load(folder if os.path.exists(os.path.join(folder, timing.FILE)) else RECORDED, p) for p in ("TH", "TO")]
    except SystemExit:
        print("\nThe runs of Gurobi (solver_effects) are not there yet.")
        return table
    pairs = {"M=100": (1e2, 1e-5), "M=1e3": (1e3, 1e-5), "M=1e4": (1e4, 1e-5), **timing.TOLERANCES}
    c = {}
    for q in lists.THRESHOLD:
        if (q[4], q[3]) in best.index:
            pr = ins.class_c(*q)
            c[(q[4], q[3])], bound = 100 * remainder(pr) / abs(best[(q[4], q[3])]), valid.by_cost(pr)
            assert all(bound + 3 * M * tol <= M for M, tol in pairs.values()), "the condition of Proposition 2 (iii) does not hold"
    print("\nThe other term, c tol, in percent of the optimal cost: %.0f tol to %.0f tol" % (min(c.values()), max(c.values())))
    print("The condition of Proposition 2 (iii) holds for all pairs of M and tolerance: bound of Lemma S1 + 3 * product <= M")
    print("\nGurobi (parts TH and TO of the timing runs) against the leading term; 'c tol' is the largest value of the other term:")
    for m, (M, tol) in sorted(pairs.items(), key=lambda p: (p[1][0] * p[1][1], p[1][0])):
        g = pd.concat(t)
        g = g[(g.method == m) & np.array([(S, seed) in best.index for S, seed in zip(g.S, g.seed)])]  # a sample has fewer instances
        if not len(g):
            continue
        k = float("%.0e" % (M * tol))
        e = [100 * (best[(r.S, r.seed)] - r.reported) / abs(best[(r.S, r.seed)]) for r in g.itertuples()]
        top = [limit[(r.S, r.seed, k)] for r in g.itertuples()]
        assert all(large[(r.S, r.seed, k)] <= M - k for r in g.itertuples()), "Proposition 2 (iii) does not apply"
        above, reached = sum(v > t for v, t in zip(e, top)), sum(abs(v - t) <= REACHED for v, t in zip(e, top))
        rest = max(c[(r.S, r.seed)] for r in g.itertuples()) * tol
        text = "  M=%.0e tol=%.0e product=%.0e  %d runs, median error %.2f%%, largest %.2f%%, c tol %.6f%%, above the leading term: %d, equal to it: %d"
        print(text % (M, tol, k, len(g), abs(np.median(e)), max(e), rest, above, reached))
    print("('equal': the two numbers differ by at most %g percentage points)" % REACHED)
    return table


def check_new():
    from common import compare

    return compare(FILE, ["what", "S", "seed", "product"], ["value"], 1e-4)
