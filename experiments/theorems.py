"""The statements of Sections 2 and 3 on 750 small random problems, 300 random nodes, and 300 problems with a tolerance, by enumeration."""

import importlib

from common import RECORDED, compare, parallel, read, write

TITLE = "Random tests of the theorems"
RUNTIME = "1 minute"
FILE = "theorems.csv"


def one(k):
    r = importlib.import_module("random_problems_%d" % k).run_checks()
    return [dict(test=k, quantity=a, value=float(b)) for a, b in r.items()]


def run(folder, workers):
    write(folder, FILE, [r for part in parallel(one, [1, 2, 3, 4, 5], workers, "tests") for r in part])


def show(folder=RECORDED):
    d = read(folder, FILE)
    names = {1: "Theorems 2 to 4, all decisions allowed", 2: "no rule at the root", 3: "forbidden decisions", 4: "Theorem 1, loss of the standard relaxation", 5: "Proposition 2, integrality tolerance"}
    for k, g in d.groupby("test"):
        print("Test %d (%s)" % (k, names[k]))
        for r in g.itertuples():
            print("   %-42s %s" % (r.quantity.replace("_", " "), "%d" % r.value if r.value == int(r.value) else "%.4g" % r.value))
    print("Problems in total: %d" % d[d.quantity == "problems"].value.sum())


def check_new():
    return compare(FILE, ["test", "quantity"], ["value"], 1e-5)
