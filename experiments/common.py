"""Helpers shared by the experiments: result files, parallel runs, comparison with the recorded results, table output."""

import multiprocessing
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDED = os.path.join(ROOT, "results", "recorded")  # the results reported in the paper
NEW = os.path.join(ROOT, "results", "new")  # written by --run
DRAWN = os.path.join(ROOT, "results", "drawn")  # figures drawn again from the recorded results


def figure_path(folder, name):
    """where a figure is written: drawn from the recorded results, it goes to results/drawn, so that no recorded file changes"""
    target = DRAWN if os.path.abspath(folder) == os.path.abspath(RECORDED) else folder
    os.makedirs(target, exist_ok=True)
    return os.path.join(target, name)


def ystr(y):
    """a decision as text: y01101 means that facilities 2, 3 and 5 are open"""
    return "" if y is None else "y" + "".join(str(int(round(float(v)))) for v in y)


def read(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise SystemExit("There is no file %s yet. Run the experiment with --run first." % path)
    return pd.read_csv(path)


def write(folder, name, rows, sort=None):
    os.makedirs(folder, exist_ok=True)
    d = pd.DataFrame(rows)
    if sort:
        d = d.sort_values(sort)
    d.to_csv(os.path.join(folder, name), index=False)


def parallel(function, jobs, workers, label=""):
    """function(job) for every job, in several processes; prints the progress; keeps the order of the jobs"""
    out, step = [None] * len(jobs), max(1, len(jobs) // 10)
    if workers <= 1:
        results = ((k, function(j)) for k, j in enumerate(jobs))
    else:
        pool = multiprocessing.get_context("spawn").Pool(workers)
        results = pool.imap_unordered(_numbered, [(function, k, j) for k, j in enumerate(jobs)])
    for n, (k, r) in enumerate(results, 1):
        out[k] = r
        if n % step == 0 or n == len(jobs):
            print("   %s %d of %d" % (label, n, len(jobs)), flush=True)
    if workers > 1:
        pool.close()
        pool.join()
    return out


def _numbered(a):
    function, k, job = a
    return k, function(job)


def num(v, digits=0):
    """number for a LaTeX table: 1{,}173"""
    return "{:,.{d}f}".format(v, d=digits).replace(",", "{,}")


def whole(v):
    """rounded to a whole number, halves upwards"""
    return "--" if np.isnan(v) else "%d" % int(np.floor(v + 0.5))


def print_rows(header, rows):
    """rows of a table as plain text; the rows are LaTeX rows"""
    tex = [("{,}", ","), ("\\%", "%"), ("$", ""), ("\\in\\{", " in {"), ("\\}", "}"), ("~", " ")]
    plain = []
    for r in rows:
        r = r.rstrip("\\ ")
        for old, new in tex:
            r = r.replace(old, new)
        plain.append([c.strip() for c in r.split("&")])
    cells = [header] + plain
    width = [max(len(r[i]) for r in cells if i < len(r)) for i in range(max(map(len, cells)))]
    for r in cells:
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))))


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


def compare(name, key, columns, tol=1e-6):
    """compares a new result file with the recorded one, on the columns that do not depend on the machine"""
    new, old = read(NEW, name), read(RECORDED, name)
    m = new.merge(old, on=key, suffixes=("", "_recorded"), how="outer", indicator=True)
    both = m[m._merge == "both"]
    bad = pd.Series(False, index=both.index)
    for c in columns:
        a, b = both[c], both[c + "_recorded"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            a, b = a.astype(float), b.astype(float)
            same = (a - b).abs() <= tol * np.maximum(1.0, b.abs())
            same |= a.isna() & b.isna()
            same |= a == b
        else:
            same = a.fillna("").astype(str) == b.fillna("").astype(str)
        bad |= ~same
    n = int(bad.sum())
    print("\nComparison with the recorded results (%s): %d of %d recomputed rows agree." % (name, len(both) - n, int((m._merge != "right_only").sum())))
    print("   compared: %s" % ", ".join(columns))
    if len(both) < len(old):
        print("   not recomputed: %d recorded rows (expected with --sample)" % (len(old) - len(both)))
    print("   VERDICT: %s" % ("REPRODUCED" if n == 0 and len(both) else "%d ROWS DIFFER" % n))
    if n:
        print(both[bad][list(key) + [c for c in columns if c in both][:4]].head(10).to_string())
    return n == 0
