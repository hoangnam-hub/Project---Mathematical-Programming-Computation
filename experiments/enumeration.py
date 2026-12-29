"""Section 4.5: agreement of both methods with complete enumeration. (The second row uses the runs of part AS of timing.py.)"""

import numpy as np

import class_a_solver as method_a
import class_b_model as bm
import class_b_solver as method_b
import instances as ins
import lists
from common import RECORDED, compare, parallel, print_rows, read, write, ystr

TITLE = "Section 4.5: agreement with enumeration"
RUNTIME = "25 minutes"
FILE, FILE_SEARCH = "enumeration.csv", "enumeration_search.csv"
LIMIT = 150.0
NAMES = {
    "A small": "$I\\in\\{5,8,10,12\\}$; $S\\in\\{0.3,0.6,0.9\\}$; $p\\in\\{150,225,300\\}$",
    "A larger": "$I\\in\\{12,15,18,20\\}$; $S\\in\\{0.3,0.9\\}$",
    "B two sets": "$I\\in\\{5,6,8\\}$; $N\\in\\{50,100\\}$; two ambiguity sets",
    "B strong effect": "$I\\in\\{5,6,8,10\\}$; $S\\in\\{0.7,0.8,0.9,1\\}$",
    "B narrow sets": "$I=5,6,7$; narrow ambiguity sets",
    "B extra inequality": "$I\\in\\{6,8,10\\}$; $S\\in\\{0.3,0.6\\}$; with Proposition~\\ref{prop:cut}",
}


def one(job):
    group, a = job
    if group == "A small":
        I, seed, S, p = a
        pr = method_a.Prob(ins.class_a(I, seed, S, p))
        best, forbidden = pr.enum()[0], 0
        r = method_a.solve(pr, LIMIT)
        extra = dict(J=2 * I, N=100, p=p)
    else:
        I, J, N, seed, S, band = a
        pr = ins.class_b(I, J, N, seed, S, *band)
        best, forbidden = bm.enum(pr)
        pr.cache = {}  # the method gets no evaluation from the enumeration
        r = method_b.solve(pr, "highs", LIMIT, use_cut=group == "B extra inequality")
        extra = dict(J=J, N=N, em=band[0], sl=band[1], su=band[2], cut=r["cut"])
    return dict(
        group=group,
        I=I,
        S=S,
        seed=seed,
        **extra,
        decisions=2**I,
        forbidden=forbidden,
        enumeration=best,
        status=r["status"],
        cost=r["obj"],
        bound=r["bound"],
        y=ystr(r["y"]),
        nodes=r["nodes"],
        seconds=r["seconds"]
    )


def forbidden_zero(a):
    I, J, N, seed, S, band = a
    pr = ins.class_b(I, J, N, seed, S, *band)
    return dict(I=I, S=S, seed=seed, open_nothing_forbidden=int(method_b.Allowed(pr).why_not(np.zeros(I)) is not None))


def run(folder, workers):
    write(folder, FILE_SEARCH, parallel(forbidden_zero, lists.ENUMERATION_CUT_SEARCHED, workers, "searched"), ["I", "S", "seed"])
    jobs = [("B strong effect", a) for a in sorted(lists.ENUMERATION_STRONG, key=lambda a: (-a[0], -a[4]))]
    jobs += [("B extra inequality", a) for a in lists.ENUMERATION_CUT] + [("B two sets", a) for a in lists.ENUMERATION_B]
    jobs += [("B narrow sets", a) for a in lists.ENUMERATION_NARROW] + [("A small", a) for a in lists.ENUMERATION_A]
    write(folder, FILE, parallel(one, jobs, workers, "instances"), ["group", "I", "J", "N", "S", "p", "em", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE)
    d["equal"] = ((d.status == "optimal") & ((d.cost - d.enumeration).abs() <= 1e-6 * d.enumeration.abs().clip(lower=1))) | (
        (d.status == "no_allowed_decision") & (d.forbidden == d.decisions)
    )
    d["solved"] = d.status.isin(["optimal", "no_allowed_decision"])
    rows = []
    for group, name in NAMES.items():
        if group == "A larger":
            t = read(folder, "timing.csv") if _has(folder, "timing.csv") else read(RECORDED, "timing.csv")
            t = t[(t.part == "AS") & (t.I <= 20)]
            m = t[t.method == "ours"].merge(t[t.method == "enumeration"], on=["I", "S", "seed"], suffixes=("", "_enum"))
            ok = (m.status == "optimal") & ((m.reported - m.reported_enum).abs() <= 1e-6 * m.reported_enum.abs())
            n = (len(m), 0, int((m.status == "optimal").sum()), int(ok.sum()))
        else:
            g = d[d.group == group]
            n = (len(g), int((g.forbidden > 0).sum()), int(g.solved.sum()), int(g.equal.sum()))
        rows.append("%s & %s & %d & %d & %d & %d\\\\" % ((group[0], name) + n))
    print_rows(["class", "instances", "number", "forbidden", "solved", "equal"], [r.replace("\\ref{prop:cut}", "4") for r in rows])
    g = d[(d.group.isin(["B strong effect", "B narrow sets"])) & (d.forbidden > 0)]
    s = g[g.forbidden < g.decisions]
    print(
        "\nRows 4 and 5: %d instances with forbidden decisions; share of forbidden decisions %.1f%% to %.0f%%; %d instances without any allowed decision."
        % (len(g), 100 * (s.forbidden / s.decisions).min(), 100 * (s.forbidden / s.decisions).max(), len(g) - len(s))
    )
    u = d[~d.solved]
    if len(u):
        print(
            "Not solved in %.0f seconds: %d; gaps %.0f%% to %.0f%%; the decision held is optimal in %d; the lower bound is valid in %d."
            % (
                LIMIT,
                len(u),
                100 * ((u.cost - u.bound) / u.cost.abs()).min(),
                100 * ((u.cost - u.bound) / u.cost.abs()).max(),
                int(((u.cost - u.enumeration).abs() <= 1e-6 * u.enumeration.abs()).sum()),
                int((u.bound <= u.enumeration + 1e-6 * u.enumeration.abs()).sum()),
            )
        )
    c, q = d[d.group == "B extra inequality"], read(folder, FILE_SEARCH)
    print(
        "Last row: 'open nothing' is forbidden in %d of %d instances; the inequality was used in %d of the %d solved ones; forbidden decisions in the others: %d to %d."
        % (int(q.open_nothing_forbidden.sum()), len(q), int(c.cut.sum()), len(c), c[c.cut == 0].forbidden.min(), c[c.cut == 0].forbidden.max())
    )
    return rows


def _has(folder, name):
    import os

    return os.path.exists(os.path.join(folder, name))


def check_new():
    key = ["group", "I", "J", "N", "S", "p", "em", "seed"]
    return compare(FILE, key, ["forbidden", "enumeration", "status", "cost"], 1e-6)
