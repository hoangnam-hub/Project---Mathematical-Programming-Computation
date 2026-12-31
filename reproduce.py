#!/usr/bin/env python3
"""One command per table and figure of the paper.

    python reproduce.py                    list of all commands
    python reproduce.py tour               the main findings, computed live in less than a minute, without Gurobi
    python reproduce.py check              quick check of the installation (half a minute)
    python reproduce.py version            version number of this archive, and a check that its files are complete and unchanged
    python reproduce.py table2             print Table 2 and the numbers of the text around it, from the recorded results
    python reproduce.py table2 --run       compute the results again, print the table, and compare with the recorded results
    python reproduce.py all [--run]        everything
    python reproduce.py table4 table5      several commands, one after the other

Options:  --workers N   number of parallel processes for --run (default: half of the processors); the timing runs (table4,
                        table5, network, larger, proved_bound, benchmark, solver_effects, extra, controls) always run one after the other
          --sample      with --run: only a small part of the instances (minutes instead of hours)
          --latex       also print the rows of a table as LaTeX

Recorded results are in results/recorded, new ones are written to results/new."""

import argparse
import importlib
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # our methods use one thread; the number of Gurobi threads is set in the model
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "solvers"), os.path.join(HERE, "experiments"), os.environ.get("PYTHONPATH", "")])
sys.path[:0] = [os.path.join(HERE, "solvers"), os.path.join(HERE, "experiments")]

TARGETS = {
    "example": "example",
    "table2": "table2",
    "detection": "detection",
    "table3": "tolerance",
    "table4": "table4",
    "table5": "table5",
    "network": "network",
    "larger": "larger",
    "proved_bound": "proved_bound",
    "paired": "paired",
    "controls": "controls",
    "benchmark": "benchmark",
    "solver_effects": "solver_effects",
    "extra": "extra",
    "width": "width",
    "scale_free": "scale_free",
    "figure1": "figure1",
    "figure2": "figure2",
    "slope": "slope",
    "forbidden": "forbidden",
    "enumeration": "enumeration",
    "theorems": "theorems",
    "valid_bounds": "valid_bounds",
    "certificates": "certificates",
    "limits": "limits",
    "hardening": "hardening",
    "instances": "instance_files",
}


def overview():
    print(__doc__)
    print("Commands, with the time that --run took (timing runs: on the laptop named in README.md; others: two processes on two cores):")
    for name, module in TARGETS.items():
        m = importlib.import_module(module)
        print("  %-15s %-62s %s" % (name, m.TITLE, m.RUNTIME))


def do(name, a):
    import common

    m = importlib.import_module(TARGETS[name])
    print("\n" + "=" * 100 + "\n" + m.TITLE + "\n" + "=" * 100, flush=True)
    folder = common.RECORDED
    if a.run:
        folder = common.NEW
        os.makedirs(folder, exist_ok=True)
        m.run(folder, a.workers)
        print()
    rows = m.show(folder)
    if a.latex and isinstance(rows, list):
        print("\n" + "\n".join(rows))
    if a.run and hasattr(m, "check_new"):
        m.check_new()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", nargs="*", help="check, all, or one or more of: " + ", ".join(TARGETS))
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--latex", action="store_true")
    p.add_argument("--sample", action="store_true", help="with --run: a small part of the instances, for a quick check of a long experiment")
    a = p.parse_args()
    if not a.target:
        return overview()
    if a.sample:
        import lists

        lists.use_sample()
    wrong = [t for t in a.target if t not in TARGETS and t not in ("check", "tour", "version", "all")]
    if wrong:
        p.error("unknown command: %s (known: tour, check, version, all, %s)" % (", ".join(wrong), ", ".join(TARGETS)))
    for name in ("version", "tour", "check"):
        if name in a.target:
            m = importlib.import_module({"tour": "tour", "check": "quick_check"}.get(name, name))
            print("\n" + m.TITLE)
            if not m.main():
                raise SystemExit(1)
    for name in TARGETS if "all" in a.target else [t for t in a.target if t not in ("check", "tour", "version")]:
        do(name, a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Finished timing runs are kept; the same command continues with the others.")
