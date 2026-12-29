"""Draws all instance files again from their seeds and compares them with the files in instances/.

python reproduce.py instances           compare
python reproduce.py instances --run     write files that are missing (an existing file is never changed)"""

import csv
import os

import numpy as np

import instances as ins
import lists

TITLE = "Instance files"
RUNTIME = "10 seconds"


def all_files():
    """path -> (function that draws the data, experiments that use the file)"""
    files = {}

    def add(path, draw, target):
        files.setdefault(path, (draw, []))
        if target not in files[path][1]:
            files[path][1].append(target)

    for target, runs in lists.USES_A.items():
        for r in runs:
            I, seed = r[0], r[1]
            add(ins.path_a(I, 2 * I, seed), lambda I=I, seed=seed: ins.draw_a(I, 2 * I, seed), target)
    for target, runs in lists.USES_B.items():
        for r in runs:
            I, J, N, seed = r[:4]
            add(ins.path_b(I, J, N, seed), lambda a=(I, J, N, seed): ins.draw_b(*a), target)
    for target, runs in lists.USES_C.items():
        for r in runs:
            add(ins.path_c(r[0], r[1], r[3]), lambda a=(r[0], r[1], r[3]): ins.draw_c(*a), target)
    for number, N, seed, *_ in lists.BENCHMARK:
        add(ins.path_benchmark(number, N, seed), lambda a=(number, N, seed): ins.draw_benchmark(*a), "benchmark")
    for k in lists.LIMITS_BINARY:
        add(ins.path_binary(*k), lambda a=k: ins.draw_binary(*a), "limits")
    return files


def show(folder=None):
    files, same, close, wrong, missing = all_files(), 0, 0, [], []
    for path, (draw, _) in sorted(files.items()):
        if not os.path.exists(os.path.join(ins.ROOT, path)):
            missing.append(path)
            continue
        stored, drawn = ins.read(path), draw()
        if stored.keys() == drawn.keys() and all(np.array_equal(stored[k], drawn[k]) for k in drawn):
            same += 1
        elif all(stored[k].shape == np.shape(drawn[k]) and np.allclose(stored[k], drawn[k], rtol=1e-12, atol=1e-9) for k in drawn):
            close += 1
        else:
            wrong.append(path)
    print("%d instance files: %d identical to a new draw from the seed, %d equal up to rounding." % (len(files), same, close))
    if missing:
        print("%d files are missing, for example %s" % (len(missing), missing[0]))
    if wrong:
        print("%d files differ from a new draw, for example %s." % (len(wrong), wrong[0]))
        print("This can happen if numpy has changed its random streams. The files are the reference, not the seeds.")
    return not missing and not wrong


def run(folder=None, workers=1):
    files, new = all_files(), 0
    for path, (draw, _) in files.items():
        full = os.path.join(ins.ROOT, path)
        if not os.path.exists(full):
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", newline="\n") as f:
                f.write(ins.text(draw()))
            new += 1
    with open(os.path.join(ins.ROOT, "index.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "used_by"])
        for path, (_, targets) in sorted(files.items()):
            w.writerow([path.replace(os.sep, "/"), " ".join(targets)])
    print("%d new files written." % new)
