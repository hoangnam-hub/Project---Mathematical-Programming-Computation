"""Section 4.5, "Checks".

show    checks the seven certificates in the folder certificates/ again, with certificate_check.py
run     solves the seven instances again and writes new certificates; then 48 small instances, whose certificates are also
        altered on purpose in eight ways, to see whether the checker can be misled"""

import copy
import json
import os
import random
import tempfile

import numpy as np

import certificate_check as checker
import certificate_write as writer
import class_b_model as bm
import instances as ins
import lists
from common import NEW, RECORDED, ROOT, compare, parallel, read, write

TITLE = "Certificates of optimality"
RUNTIME = "6 minutes"
FILE = "certificates_small.csv"
CHANGES = [
    "decision changed",
    "box removed",
    "weights changed",
    "prices randomised",
    "scenarios randomised",
    "product multipliers changed",
    "moment multipliers changed",
    "negative weights",
]


def make_large(a):
    folder, (I, J, N, seed, S) = a
    c, _ = writer.make(ins.class_b(I, J, N, seed, S), *lists.TIGHT)
    with open(os.path.join(folder, "certificate_I%d_N%d_S%g_seed%d.json" % (I, N, S, seed)), "w") as f:
        json.dump(c, f, separators=(",", ":"))


def alter(c, how, g, I, J, N):
    d = copy.deepcopy(c)
    if how == "decision changed":
        i = g.randrange(I)
        d["y"][i] = 1 - d["y"][i]
    elif how == "box removed":
        d["boxes"].pop()
    elif how == "weights changed":
        for p in d["proofs"]:
            for a in p["rule"]:
                a[2] *= g.choice([1, 1, 3, 0.1])
    elif how == "prices randomised":
        for a in d["cuts"]:
            a[1] = "".join(g.choice(writer.DIG[: I + 1]) for _ in range(J))
    elif how == "scenarios randomised":
        for a in d["cuts"]:
            a[0] = g.randrange(N)
    elif how == "product multipliers changed":
        for p in d["proofs"]:
            p["mc"] = [[a, b] + [v * g.uniform(0, 3) for v in rest] for a, b, *rest in p["mc"]]
    elif how == "moment multipliers changed":
        d["L"] = [v * g.uniform(0, 2) for v in d["L"]]
    else:
        for p in d["proofs"]:
            for a in p["rule"]:
                if g.random() < 0.1:
                    a[2] = -a[2]
    return d


def check(c):
    """result of the checker, or None if it rejects the certificate"""
    with tempfile.TemporaryDirectory() as t:
        path = os.path.join(t, "c.json")
        with open(path, "w") as f:
            json.dump(c, f, separators=(",", ":"))
        try:
            return checker.check(path, False)
        except checker.Reject:
            return None


def small(a):
    I, J, N, seed, S, band = a
    pr = ins.class_b(I, J, N, seed, S, *band)
    best = bm.enum(ins.class_b(I, J, N, seed, S, *band))[0]
    c, _ = writer.make(pr, *band)
    r = check(c)
    tol = 1e-6 * abs(best)
    row = dict(
        I=I,
        J=J,
        N=N,
        S=S,
        seed=seed,
        em=band[0],
        enumeration=best,
        accepted=int(r is not None),
        gap=r["gap"] if r else np.nan,
        contains_optimum=int(r is not None and r["lower"] <= best + tol and r["upper"] >= best - tol),
        altered=0,
        rejected=0,
        misled=0,
    )
    g = random.Random("%s" % (a,))
    for how in CHANGES:
        if how == "box removed" and len(c["boxes"]) == 1:
            continue  # nothing would be left
        d = alter(c, how, g, I, J, N)
        r = check(d)
        row["altered"] += 1
        if r is None:
            row["rejected"] += 1
        else:  # accepted: the proved interval must still be true
            cost = pr.F(np.array(d["y"], float))
            row["misled"] += int(not (r["lower"] <= best + tol and r["upper"] >= cost - 1e-6 * abs(cost)))
    return row


def run(folder, workers):
    target = os.path.join(folder, "certificates")
    os.makedirs(target, exist_ok=True)
    parallel(make_large, [(target, a) for a in lists.CERTIFICATES[::-1]], workers, "large instances")
    write(folder, FILE, parallel(small, lists.CERTIFICATES_SMALL, workers, "small instances"), ["em", "I", "S", "seed"])


def show(folder=RECORDED):
    source = os.path.join(ROOT, "certificates") if folder == RECORDED else os.path.join(NEW, "certificates")
    files = sorted(f for f in os.listdir(source) if f.endswith(".json"))
    print("Checking the certificates in %s:" % os.path.relpath(source))
    for f in files:
        r = checker.check(os.path.join(source, f), False)
        print(
            "  %-42s cost at most %.4f, optimum at least %.4f, relative gap %.1e, %2d boxes, %3.0f kB, %.2f s"
            % (f, r["upper"], r["lower"], r["gap"], r["boxes"], os.path.getsize(os.path.join(source, f)) / 1e3, r["seconds"])
        )
    d = read(folder, FILE)
    print(
        "\nSmall instances: %d of %d certificates accepted, %d proved intervals contain the enumerated optimum, largest gap %.1e."
        % (d.accepted.sum(), len(d), d.contains_optimum.sum(), d.gap.max())
    )
    print(
        "Certificates altered on purpose: %d; rejected %d; accepted, and the proved interval is still true, %d; false proofs %d."
        % (d.altered.sum(), d.rejected.sum(), d.altered.sum() - d.rejected.sum() - d.misled.sum(), d.misled.sum())
    )


def check_new():
    return compare(FILE, ["em", "I", "S", "seed"], ["enumeration", "accepted", "contains_optimum", "misled"], 1e-6)
