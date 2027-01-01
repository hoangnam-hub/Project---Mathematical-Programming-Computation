"""Table 2 and the text around it: a fixed bound of 100, on 480 generated instances.

AUDIT (file table2_audit.csv). The compiled evaluation bounds the multiplier of the mean and leaves the multiplier of the
second moment free. The audit shows that this gives the values of the model with both bounds, that the reference values are
those of the model without a bound, and that the column "largest multiplier" is the smallest bound over all optimal dual
solutions and all optimal decisions:
  second_inside, second_outside   largest |multiplier of the second moment| over all decisions and sites in the problems with
                                  the mean multiplier bounded by 100. A value of at most 100 means that the returned solution
                                  also satisfies the second bound, so both models have the same value at every decision.
  free_mean, free_second          largest |multipliers| of the reference problem, which is solved on the interval
                                  [-1e5, 1e5]. A value inside the interval means that the interval is not active.
  smallest_bound                  smallest common bound on all four multipliers of a site for which the dual still attains its
                                  value at the optimal decision (a linear program with the row "dual value <= optimal value";
                                  largest over the sites, smallest over the optimal decisions). This is a computation in
                                  floating point, not a certificate: HiGHS (through scipy) solves the linear programs with its
                                  default primal and dual feasibility tolerances of 1e-7.
  face_residual, face_residual_rel  how well the returned multipliers satisfy that row: the dual value at these multipliers,
                                  with the smallest feasible constant term computed directly from the constraints, minus the
                                  optimal value (largest over the sites and the optimal decisions; absolute, and relative to
                                  max(1, |optimal value|)).
  smallest_bound_slack            the same smallest bound if the row is relaxed by an absolute slack of 1e-7, the feasibility
                                  tolerance of the solver: how much such a tolerance can lower the bound.
  optimal_decisions, runner_up    number of decisions within 1e-9 of the optimal cost, and the relative distance of the
                                  second-best cost.
All counts refer to the allowed decisions: the one forbidden decision of each instance with S = 1 is left out."""

import numpy as np

import class_a_fixed_bound as pb
import class_a_standard_formulation as uf
import instances as ins
import lists
from common import RECORDED, compare, num, parallel, print_rows, read, write, ystr

TITLE = "Table 2: a fixed bound of 100"
RUNTIME = "4 minutes"
FILE, FILE_MIP, FILE_AUDIT = "table2.csv", "table2_mip_check.csv", "table2_audit.csv"
SLACK = 1e-7  # audit: an absolute slack of the size of the solver's feasibility tolerance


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


def audit(job):
    """see the header"""
    import class_a_model as kt

    I, seed, S = job
    inst = ins.class_a(I, seed, S)
    Y = kt.all_binary(I)
    mu, S2, _ = kt.moments(inst, Y)
    ok = kt.nonempty_mask(inst, mu, S2).all(1)
    Y, mu, S2 = Y[ok], mu[ok], S2[ok]
    service = kt.service_cost(inst, Y)
    T = service - inst["r"] * inst["d"]
    W, D, G = pb.worst(inst["d"], T, mu, S2, -1e5, 1e5)
    F = Y @ inst["f"] + W.sum(1)
    order = np.argsort(F, kind="stable")
    tol = 1e-9 * max(1.0, abs(F[order[0]]))
    best = order[: int((F <= F[order[0]] + tol).sum())]
    # the row "dual value <= optimal value" without a slack (rel_tol = 0): a slack would let the bound fall below the smallest
    # valid one. The residual says how well the returned multipliers satisfy this row.
    smallest, relaxed, residual, residual_rel, d = np.inf, np.inf, 0.0, 0.0, inst["d"]
    for o in best:
        value = kt.worst_case_dual(inst, T[[o]], mu[[o]], S2[[o]])
        cap, delta, gamma = kt.minimal_cap(inst, T[[o]], mu[[o]], S2[[o]], value, rel_tol=0.0)
        smallest = min(smallest, cap.max())
        relaxed = min(relaxed, kt.minimal_cap(inst, T[[o]], mu[[o]], S2[[o]], value, rel_tol=0.0, abs_tol=SLACK)[0].max())
        alpha = (T[o] - delta[0][:, None] * d[None, :] - gamma[0][:, None] * d[None, :] ** 2).max(1)  # smallest feasible constant term
        excess = alpha + delta[0] * mu[o] + gamma[0] * S2[o] - value[0]
        residual = max(residual, excess.max())
        residual_rel = max(residual_rel, (excess / np.maximum(1.0, np.abs(value[0]))).max())
    return dict(
        I=I,
        S=S,
        seed=seed,
        decisions=len(F),
        second_inside=np.abs(pb.worst(inst["d"], T, mu, S2, -100.0, 100.0)[2]).max(),
        second_outside=np.abs(pb.worst(inst["d"], T, mu, S2, -100.0 - inst["r"], 100.0 - inst["r"])[2]).max(),
        free_mean=np.abs(D).max(),
        free_second=np.abs(G).max(),
        smallest_bound=smallest,
        face_residual=residual,
        face_residual_rel=residual_rel,
        smallest_bound_slack=relaxed,
        optimal_decisions=len(best),
        runner_up=(F[order[1]] - F[order[0]]) / max(1.0, abs(F[order[0]])),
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
    write(folder, FILE_AUDIT, parallel(audit, lists.TABLE2, workers, "instances (audit)"), ["I", "S", "seed"])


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
    show_audit(folder, d)
    return rows


def show_audit(folder, d):
    a = read(folder, FILE_AUDIT).merge(d[["I", "S", "seed", "largest_multiplier"]], on=["I", "S", "seed"])
    print("\nAudit of these numbers on all %d allowed decisions of the %d instances (see the header of experiments/table2.py):" % (a.decisions.sum(), len(a)))
    print("  (%d forbidden decisions, one in each instance with S = 1, are left out.)" % int(d.forbidden.sum()))
    print(
        "  Bound of 100 on the mean multiplier only: the second-moment multiplier of the solution is at most %.3f (revenue inside)"
        % a.second_inside.max()
    )
    print("    and %.3f (outside). A bound of 100 on it is never active, so the table holds for the model with both bounds." % a.second_outside.max())
    print(
        "  Reference without a bound: the mean multiplier is at most %.1f and the second-moment multiplier at most %.3f in absolute"
        % (a.free_mean.max(), a.free_second.max())
    )
    print("    value, inside the search interval [-1e5, 1e5], which is therefore not active.")
    print(
        "  Smallest bound over all optimal dual solutions (a linear program with the row 'dual value <= optimal value'): between"
    )
    print("    %.0f and %.0f; it differs from the column 'largest multiplier' of the table by at most %.1e." % (a.smallest_bound.min(), a.smallest_bound.max(), (a.smallest_bound - a.largest_multiplier).abs().max()))
    if "face_residual" in a:
        print("    This is a numerical cross-check of two computations, not a certificate: HiGHS solves the linear programs with its")
        print("    default feasibility tolerances of 1e-7. At the returned multipliers, the dual value exceeds the optimal value by at")
        print("    most %.1e (%.1e relative to the value) on the %d instances. A slack of %.0e in this row, the size of the tolerance," % (a.face_residual.max(), a.face_residual_rel.max(), len(a), SLACK))
        fall = a.smallest_bound - a.smallest_bound_slack
        print("    lowers the bound by at most %.1e (%.1e relative)." % (fall.max(), (fall / a.smallest_bound).max()))
    print(
        "  The optimal decision is unique on %d of the %d instances (second-best cost at least %.1e above, relative)."
        % ((a.optimal_decisions == 1).sum(), len(a), a.runner_up[a.optimal_decisions == 1].min())
    )


def check_new():
    key = ["I", "S", "seed"]
    ok = compare(FILE, key, ["optimal_cost", "largest_multiplier", "inside_reported", "inside_true", "outside_reported", "outside_true"], 1e-5)
    return compare(FILE_AUDIT, key, ["second_inside", "second_outside", "free_mean", "free_second", "smallest_bound", "smallest_bound_slack", "optimal_decisions"], 1e-5) and ok
