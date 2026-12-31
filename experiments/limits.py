"""Section 4.5, "Limits": Class B with several forbidden decisions, and two-stage robust problems with binary uncertainty."""

import class_b_solver as method_b
import binary_uncertainty as bu
import instances as ins
import lists
from common import RECORDED, compare, parallel, read, write

TITLE = "Limits of the methods"
RUNTIME = "25 minutes"
FILE_B, FILE_U = "limits_forbidden.csv", "limits_binary_uncertainty.csv"


def forbidden(a):
    I, J, N, seed, S = a
    q = method_b.solve(ins.class_b(I, J, N, seed, S), "highs", 300.0, use_cut=False)
    return dict(
        I=I,
        N=N,
        S=S,
        seed=seed,
        status=q["status"],
        cost=q["obj"],
        bound=q["bound"],
        gap=(q["obj"] - q["bound"]) / abs(q["obj"]),
        seconds=q["seconds"],
        nodes=q["nodes"],
    )


def binary(a):
    P, M = ins.binary(*a)
    p, c = bu.product_bnb(P, 60.0), bu.capped(P, M, 60.0)
    e = bu.enumerate_all(P)["val"] if P.p <= 20 else None
    return dict(
        kind=a[0],
        a=a[1],
        b=a[2],
        failures=a[3],
        seed=a[4],
        product_status=p["status"],
        product_value=p["val"],
        product_seconds=p["sec"],
        bound_status=c["status"],
        bound_value=c["val"],
        bound_seconds=c["sec"],
        enumeration=e,
    )


def run(folder, workers):
    write(folder, FILE_B, parallel(forbidden, lists.LIMITS_FORBIDDEN, workers, "strong effect"), ["I", "N", "S"])
    write(folder, FILE_U, parallel(binary, lists.LIMITS_BINARY, workers, "binary uncertainty"), ["kind", "a", "b", "failures", "seed"])


def show(folder=RECORDED):
    d = read(folder, FILE_B)
    print("Class B with a strong decision effect, 300 seconds, splitting only, several runs at the same time:")
    print(d.round(4).to_string(index=False))
    u = d[d.status != "optimal"]
    print("Solved %d of %d; gaps of the others %.1f%% to %.1f%%." % ((d.status == "optimal").sum(), len(d), 100 * u.gap.min(), 100 * u.gap.max()))
    print("Section 4.5 reports the same search with one run at a time, as all times of the paper are measured: command controls, part KB.")
    b = read(folder, FILE_U)
    print(
        "\nBinary uncertainty, 60 seconds: product formulation solved %d of %d, standard formulation with the valid bound %d of %d."
        % ((b.product_status == "optimal").sum(), len(b), (b.bound_status == "optimal").sum(), len(b))
    )


def check_new():
    return compare(FILE_U, ["kind", "a", "b", "failures", "seed"], ["bound_status", "bound_value"], 1e-5)
