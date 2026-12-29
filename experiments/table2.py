"""Table 2 and the text around it: a fixed bound of 100, on 480 generated instances."""

import numpy as np

import class_a_fixed_bound as pb
import class_a_standard_formulation as uf
import instances as ins
import lists
from common import RECORDED, compare, num, parallel, print_rows, read, write, ystr

TITLE = "Table 2: a fixed bound of 100"
RUNTIME = "2 minutes"
FILE, FILE_MIP = "table2.csv", "table2_mip_check.csv"


def one(job):
    I, seed, S = job
    inst = ins.class_a(I, seed, S)
    Y, _, _, F, inside, outside, delta, gamma = pb.tables(inst)[1:]
    o, i, u = int(np.argmin(F)), int(np.argmin(inside)), int(np.argmin(outside))
    assert (inside >= F - 1e-6).all() and (outside >= F - 1e-6).all()
    return dict(
        I=I,
        S=S,
        seed=seed,
        optimal_cost=F[o],
        optimal_y=ystr(Y[o]),
        largest_multiplier=np.abs(delta[o]).max(),
        inside_reported=inside[i],
        inside_true=F[i],
        inside_y=ystr(Y[i]),
        outside_reported=outside[u],
        outside_true=F[u],
        outside_y=ystr(Y[u]),
        forbidden=2**I - len(F),
    )


def mip_check(job):
    """the bounded model as a mixed-integer program (HiGHS), without the enumeration"""
    I, seed, S = job
    inst = ins.class_a(I, seed, S)
    cap = np.full(inst["nJ"], 100.0)
    model, const, yv, _ = uf.build_model(inst, "in", cap, cap)
    r = uf.solve(model, [], "highs", 1800.0)
    return dict(I=I, S=S, seed=seed, status=r["status"], reported=r["obj"] + const, y=ystr([r["x"][k] for k in yv]))


def run(folder, workers):
    write(folder, FILE, parallel(one, lists.TABLE2, workers, "instances"), ["I", "S", "seed"])
    write(folder, FILE_MIP, parallel(mip_check, lists.TABLE2_MIP_CHECK, workers, "mixed-integer programs"), ["I", "S", "seed"])


def flags(d):
    t = 1e-6 * d.optimal_cost.abs().clip(lower=1)
    for v in ("inside", "outside"):
        d[v + "_value_wrong"] = (d[v + "_reported"] - d.optimal_cost).abs() > t
        d[v + "_set_wrong"] = (d[v + "_true"] - d.optimal_cost) > t
    return d


def show(folder=RECORDED):
    d = flags(read(folder, FILE))
    rows = []
    for S, g in list(d.groupby("S")) + [("All", d)]:
        m = g.largest_multiplier
        rows.append(
            "%s & %d & %d & %s / %s / %s & %d & %d\\\\"
            % (
                S if S == "All" else "%.1f" % S,
                g.inside_value_wrong.sum(),
                g.inside_set_wrong.sum(),
                num(m.min()),
                num(m.median()),
                num(m.max()),
                g.outside_value_wrong.sum(),
                g.outside_set_wrong.sum(),
            )
        )
    print_rows(["S", "inside: incorrect value", "suboptimal set", "largest multiplier min / median / max", "outside: incorrect value", "suboptimal set"], rows)
    w = d[d.inside_set_wrong]
    loss = w.inside_true - w.optimal_cost
    print(
        "\nA suboptimal facility set costs %.1f%% more in the median (%.0f units, largest %.0f; median |optimal cost| %.0f)."
        % (100 * (loss / w.optimal_cost.abs()).median(), loss.median(), loss.max(), d.optimal_cost.abs().median())
    )
    per = d.groupby("S")[["inside_true", "optimal_cost"]].sum()
    print(
        "Loss of worst-case profit summed over the 120 instances of a row:",
        ", ".join("S=%.1f %.1f%%" % (S, 100 * (r.inside_true - r.optimal_cost) / abs(r.optimal_cost)) for S, r in per.iterrows()),
    )
    print(
        "Median distance of the reported from the true optimal value: %.0f%%."
        % (100 * ((d.inside_reported - d.optimal_cost) / d.optimal_cost.abs()).median())
    )
    print("Largest share of forbidden decisions in an instance: %.1f%%." % (100 * (d.forbidden / 2.0**d.I).max()))
    e = d[(d.I == 5) & (d.S == 0.9) & (d.seed == 1)].iloc[0]
    print("Example of the introduction (5 facilities, S=0.9, seed 1): reported %.0f, true optimum %.0f." % (e.inside_reported, e.optimal_cost))
    relative = loss / w.optimal_cost.abs()
    own = (e.inside_true - e.optimal_cost) / abs(e.optimal_cost)
    print("The returned set costs %.0f, a loss of %.0f%%; the loss is larger on %d of the %d instances with a suboptimal set." % (e.inside_true, 100 * own, (relative > own).sum(), len(w)))
    c = read(folder, FILE_MIP).merge(d, on=["I", "S", "seed"])
    print(
        "Mixed-integer programs: %d of %d give the same decision and value."
        % (int(((c.y == c.inside_y) & ((c.reported - c.inside_reported).abs() <= 1e-6 * c.inside_reported.abs())).sum()), len(c))
    )
    return rows


def check_new():
    key = ["I", "S", "seed"]
    return compare(FILE, key, ["optimal_cost", "largest_multiplier", "inside_reported", "inside_true", "outside_reported", "outside_true"], 1e-5)
