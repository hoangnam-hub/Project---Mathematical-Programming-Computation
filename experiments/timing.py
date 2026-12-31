"""The timing runs of Sections 4.2 to 4.4 (Tables 3 to 5), one after the other on one machine.

  part B    Class B, 40 instances: BFBC against Gurobi on the standard formulation (M = 10, 100, 10^4, indicator constraints,
            and the products without a bound, method "direct")
  part A    Class A, 20 instances: BFBC-S against Gurobi with seven treatments of the products
  part BS   Class B, larger instances: BFBC
  part AS   Class A, larger instances: BFBC-S, and complete enumeration up to 20 facilities
  part BV   Class B, the 34 instances of part B without a forbidden decision: BFBC, and Gurobi with the smallest bound
            that we can prove in advance (valid_bound_shared.py)
  part C    Class C (network hardening), 12 instances: BFBC against Gurobi on the standard formulation, with a bound proved
            in advance, M = 100, 10^4, indicator constraints, and the products without a bound
  part CS   Class C, the 30 small instances of hardening.py: the same methods and the bound 10^6; also M = 10^4 and 10^6 with
            Gurobi's parameter IntegralityFocus = 1
  part TH   Class C, the 80 runs of Figure 2(b) with Gurobi: the bound proved in advance, M = 100, 10^3, 10^4, and 10^4 with
            IntegralityFocus = 1; and BFBC
  part TO   the same 80 runs with other pairs of a bound M and an integrality tolerance of Gurobi
  part OR   Class B on four data sets of the OR-Library
  part BT   the time that it takes to compute the bound proved in advance, on the instances of parts B and OR (for Class C the bound
            is a formula)
  part W    Class B with ambiguity sets of five widths, 60 instances: BFBC, and Gurobi with the bound proved in advance. All other
            data are the same, so only the bound and the common members of the ambiguity sets change (experiment width.py)
  part AX   Class A, the 20 instances of part A and the instances of part AS with 12 and 15 facilities: BFBC-S, and Gurobi with the
            correct treatments of the products, for both ways of writing the revenue (inside the worst case, outside it: "out")
  parts RA, RB, RC   the 36 instances of Figure 2(a): Gurobi stops after the root node, so that its bound includes its own cuts and
            presolve; with the smallest correct bound M* and, for Classes A and B, with the bound proved in advance

Rules: both sides stop at the relative gap 1e-6; Gurobi uses 4 threads, our methods 1; for each instance the methods run in a
random but reproducible order; a fixed computation is timed before and after every run (speed_check), and a run during which
the machine was slow is repeated by the next call of the command; every returned decision is evaluated again, independently of the method (true_value). Every finished run is written
to timing.csv at once; a repeated command continues where it stopped."""

import ctypes
import json
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

import class_a_solver as method_a
import class_a_standard_formulation as usual_a
import class_b_solver as method_b
import class_b_standard_formulation as usual_b
import class_c_standard_formulation as usual_c
import instances as ins
import lists
import valid_bound_shared as valid
from class_b_rules import RuleCG
from common import ystr

FILE = "timing.csv"
NAN = float("nan")
COLS = [
    "part",
    "method",
    "solver",
    "I",
    "J",
    "N",
    "S",
    "seed",
    "status",
    "seconds",
    "solver_seconds",
    "sec_min",
    "sec_max",
    "reported",
    "bound",
    "gap",
    "true_value",
    "y",
    "nodes",
    "lps",
    "lp_seconds",
    "sep_seconds",
    "root_gap",
    "root_seconds",
    "cut",
    "rule_seconds",
    "splits",
    "boxes",
    "peak_rows",
    "generated",
    "Lmax",
    "no_root_rule",
    "order",
    "started",
    "speed_check",
    "on_ac",
    "time_limit",
    "threads",
    "version",
    "note",
]
B_BOUNDS = {"M=10": 10.0, "M=100": 100.0, "M=1e4": 1e4, "ind": "ind", "direct": "direct"}
C_BOUNDS = {"valid": "valid", "M=100": 100.0, "M=1e4": 1e4, "M=1e4 IF": 1e4, "ind": "ind", "direct": "direct"}
# part TO: bound M and integrality tolerance of Gurobi (its default is 1e-5)
TOLERANCES = {"M=1e3 tol 1e-4": (1e3, 1e-4), "M=1e5 tol 1e-6": (1e5, 1e-6), "M=1e5": (1e5, 1e-5), "M=1e6": (1e6, 1e-5), "M=1e4 tol 1e-9": (1e4, 1e-9)}
# a decision is suboptimal if its recomputed cost, a reported value is incorrect if it differs by more than this share from the best cost
COST_TOL, VALUE_TOL = 1e-5, 1e-4
SLOW = 1.5  # a run counts as slow if the fixed computation takes this many times as long as at the best moment
A_METHODS = ["M=100", "M=1e6", "M=1e8", "cert_site", "cert_uniform", "indicator", "direct"]
GUROBI_ONLY = ("ind", "indicator", "direct")


def speed_check():
    """seconds for a fixed computation"""
    a = np.random.default_rng(0).random(4000000)
    t = time.perf_counter()
    for _ in range(8):
        np.sort(a)
    return time.perf_counter() - t


def full_speed():
    """Windows slows down programs whose window is in the background, by a factor of up to six on the computer used for the
    paper. This asks Windows not to do so for this program, and to stay awake. It changes nothing on other systems."""
    if os.name != "nt":
        return True
    try:
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        me = k.GetCurrentProcess()
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # version 1; control the execution speed; no throttling
        ok = bool(k.SetProcessInformation(me, 4, ctypes.byref(state), ctypes.sizeof(state)))  # 4: ProcessPowerThrottling
        k.SetPriorityClass(me, 0x8000)  # above normal
        k.SetThreadExecutionState(0x80000003)  # no sleep
        return ok
    except Exception:
        return False


def version(package):
    try:
        import importlib.metadata as m

        return m.version(package)
    except Exception:
        return ""


def gap(value, bound):
    ok = value is not None and bound is not None and np.isfinite(value) and np.isfinite(bound) and value != 0
    return (value - bound) / abs(value) if ok else NAN


# ------------------------------------------------------------------------------------------- one run of each kind
def true_b(pr, y):
    """cost of a decision from the maximization over the distributions itself"""
    if y is None:
        return NAN, ""
    pr.cache = {}
    v = pr.F(np.asarray(y, float))
    return (NAN, "returned decision is not allowed") if v is None else (float(v), "")


def ours_b(pr, limit, use_cut=True):
    pr.cache = {}
    q = method_b.solve(pr, "highs", limit, use_cut=use_cut)
    obj = NAN if q["y"] is None else q["obj"]
    value, note = true_b(pr, q["y"])
    return dict(
        status=q["status"],
        seconds=q["seconds"],
        reported=obj,
        bound=q["bound"],
        gap=gap(obj, q["bound"]),
        nodes=q["nodes"],
        lps=q["lps"],
        lp_seconds=q["t_lp"],
        sep_seconds=q["t_sep"],
        root_gap=gap(obj, q["root"]),
        root_seconds=q["root_s"],
        cut=q["cut"],
        rule_seconds=q["rule_s"],
        splits=q["splits"],
        boxes=q["boxes"],
        peak_rows=q["peak"],
        generated=q["generated"],
        true_value=value,
        y=ystr(q["y"]),
        note=note,
    )


def usual_form_b(pr, M, exclude_forbidden, solver, limit, threads, params=None):
    return usual_row(pr, usual_b.solve(pr, M, solver, limit, threads, exclude_forbidden, params=params))


def usual_form_c(pr, M, solver, limit, threads, params=None):
    return usual_row(pr, usual_c.solve(pr, M, solver, limit, threads, params))


def usual_row(pr, r):
    if r["status"] == "status_11":  # Gurobi was interrupted with Ctrl+C
        raise KeyboardInterrupt
    value, note = true_b(pr, r["y"])
    return dict(
        status=r["status"],
        seconds=r["sec"],
        solver_seconds=r.get("runtime", NAN),
        reported=r["val"],
        bound=r["bound"],
        gap=gap(r["val"], r["bound"]),
        nodes=r["nodes"],
        Lmax=r["Lmax"],
        true_value=value,
        y=ystr(r["y"]),
        note=note,
    )


def with_bound(row, M):
    """keeps the value of the bound in the note"""
    row["note"] = ("M=%s %s" % (M if M in ("ind", "direct") else "%.6g" % M, row.get("note", ""))).strip()
    return row


def ours_a(inst, limit, repetitions):
    runs, secs = [], []
    for _ in range(repetitions):
        pr = method_a.Prob(inst)  # a new object, so nothing is reused between repetitions
        t = time.perf_counter()
        runs.append(method_a.solve(pr, time_limit=limit, gap=1e-6))
        secs.append(time.perf_counter() - t)
    r = runs[int(np.argsort(secs)[len(secs) // 2])]
    y = np.round(r["y"])
    return dict(
        status=r["status"],
        seconds=float(np.median(secs)),
        sec_min=min(secs),
        sec_max=max(secs),
        reported=r["obj"],
        bound=r["bound"],
        gap=gap(r["obj"], r["bound"]),
        nodes=r["nodes"],
        root_gap=gap(r["obj"], r["root_bound"]),
        true_value=usual_a.true_value(inst, "in", y),
        y=ystr(y),
    )


def usual_form_a(inst, method, valid, solver, limit, threads, params="", revenue="in"):
    cap_d, cap_g, kind = usual_a.caps_for(method, *valid)
    model, const, yv, indicators = usual_a.build_model(inst, revenue, cap_d, cap_g, kind)
    q = usual_a.solve(model, indicators, solver, limit, 1e-6, threads, params=params, direct=method == "direct")
    if q["status"] == "gurobi_11":
        raise KeyboardInterrupt
    y = None if q["x"] is None else np.round(np.array([q["x"][i] for i in yv]))
    return dict(
        status=q["status"],
        seconds=q["seconds"],
        solver_seconds=q["seconds"],
        reported=q["obj"] + const,
        bound=q["bound"] + const,
        gap=gap(q["obj"] + const, q["bound"] + const),
        nodes=q["nodes"],
        true_value=NAN if y is None else usual_a.true_value(inst, "in", y),
        y=ystr(y),
    )


def enumeration_a(inst):
    pr = method_a.Prob(inst)
    t = time.perf_counter()
    v, y = pr.enum()
    s = time.perf_counter() - t
    return dict(status="optimal", seconds=s, reported=v, bound=v, nodes=2**pr.I, true_value=usual_a.true_value(inst, "in", y), y=ystr(y))


# ------------------------------------------------------------------------------------------- the session
class Session:
    def __init__(self, folder, solver="gurobi"):
        self.path, self.solver, self.done, self.flag, reference = os.path.join(folder, FILE), solver, set(), {}, NAN
        os.makedirs(folder, exist_ok=True)
        if os.path.exists(self.path):
            d = pd.read_csv(self.path)
            assert list(d.columns) == COLS, "%s has other columns; please move it away" % self.path
            reference = d.speed_check.min()
            slow = d.speed_check > SLOW * reference
            if slow.any():
                d = d[~slow]
                d.to_csv(self.path, index=False)
                print("%d runs were slowed down by the system; they are removed and repeated now." % slow.sum())
            for r in d[~d.status.astype(str).str.startswith("error")].itertuples():
                inst = (r.part, int(r.I), int(r.N), round(float(r.S), 4), int(r.seed))
                self.done.add(inst + (r.method,))
                if r.no_root_rule == r.no_root_rule:
                    self.flag[inst] = int(r.no_root_rule)
            print("Continuing: %d finished runs are in %s." % (len(self.done), self.path))
        full_speed()
        self.best, self.slow, self.patience = min(speed_check() for _ in range(3)), 0, True
        print("Speed of this computer: %.2f s for a fixed computation (0.32 s in the runs of the paper)." % self.best)
        if self.best > SLOW * reference:
            print("THE COMPUTER IS SLOWER THAN IN ITS EARLIER RUNS (%.2f s)." % reference)
            print("Please plug it in, choose the power mode 'Best performance', and keep this window in front.", flush=True)
            self.best = reference
        info = dict(
            system=platform.platform(),
            processor=platform.processor(),
            cores=os.cpu_count(),
            python=sys.version.split()[0],
            **{p: version(p) for p in ("numpy", "scipy", "pandas", "highspy", "gurobipy")}
        )
        with open(os.path.join(folder, "timing_machine.json"), "w") as f:
            json.dump(info, f, indent=1)

    def has(self, inst, methods):
        return all(inst + (m,) in self.done for m in methods)

    def wait_for_speed(self):
        """a slow computer gets ten minutes to recover before the next run starts"""
        for k in range(40 if self.patience else 1):
            t = speed_check()
            self.best = min(self.best, t)
            if t <= SLOW * self.best:
                self.patience = True
                return t
            if k == 0 and self.patience:
                print("   The computer is slow at the moment (%.2f s instead of %.2f s). Waiting up to ten minutes." % (t, self.best), flush=True)
            full_speed()
            time.sleep(15 if self.patience else 0)
        self.patience = False  # wait only once; the slow runs are repeated by the next call
        return t

    def job(self, part, method, solver, I, J, N, S, seed, limit, threads, order, work, **extra):
        inst = (part, I, N, round(S, 4), seed)
        if inst + (method,) in self.done:
            return
        before = self.wait_for_speed()
        row = dict(
            part=part,
            method=method,
            solver=solver,
            I=I,
            J=J,
            N=N,
            S=S,
            seed=seed,
            order=order,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
            time_limit=limit,
            threads=threads,
            version=version({"gurobi": "gurobipy", "highs": "highspy"}.get(solver, "")) if solver else "",
            **extra
        )
        try:
            row.update(work())
        except KeyboardInterrupt:
            raise
        except Exception as e:
            row["status"] = "error: " + repr(e)[:200].replace(",", " ")
        row["speed_check"] = max(before, speed_check())
        self.slow += row["speed_check"] > SLOW * self.best
        pd.DataFrame([{c: row.get(c, NAN) for c in COLS}])[COLS].to_csv(self.path, mode="a", header=not os.path.exists(self.path), index=False)
        self.done.add(inst + (method,))
        print(
            "%s  %-2s %-12s I=%-2d N=%-4d S=%-6.4g seed=%d  %-11s %8.2f s  value %.3f  recomputed %.3f"
            % (
                row["started"][11:],
                part,
                method,
                I,
                N,
                S,
                seed,
                row["status"][:60],
                row.get("seconds", NAN),
                row.get("reported", NAN),
                row.get("true_value", NAN),
            ),
            flush=True,
        )


def order(methods, key):
    return [methods[k] for k in np.random.default_rng(key).permutation(len(methods))]


def part_b(s, runs=lists.TIMING_B, limit=600.0):
    for I, J, N, seed, S in runs:
        inst = ("B", I, N, round(S, 4), seed)
        methods = lambda no_rule: ["ours"] + [m for m in B_BOUNDS if m not in GUROBI_ONLY or s.solver == "gurobi"] + (["ours_split"] if no_rule else [])
        no_rule = s.flag.get(inst)
        if no_rule is not None and s.has(inst, methods(no_rule)):
            continue
        pr = ins.class_b(I, J, N, seed, S)
        if no_rule is None:  # does the root node have an affine rule? if not, forbidden decisions are possible
            no_rule = s.flag[inst] = int(not RuleCG(pr, np.zeros(I), np.ones(I)).feasible())
        for pos, m in enumerate(order(methods(no_rule), [I, N, int(round(100 * S)), seed]), 1):
            if m in ("ours", "ours_split"):
                s.job("B", m, "highs", I, J, N, S, seed, limit, 1, pos, lambda: ours_b(pr, limit, m == "ours"), no_root_rule=no_rule)
            else:
                s.job(
                    "B",
                    m,
                    s.solver,
                    I,
                    J,
                    N,
                    S,
                    seed,
                    limit,
                    4,
                    pos,
                    lambda: usual_form_b(pr, B_BOUNDS[m], bool(no_rule), s.solver, limit, 4),
                    no_root_rule=no_rule,
                )


def part_bv(s, runs=lists.TIMING_B, limit=600.0):
    for I, J, N, seed, S in runs:
        inst, methods = ("BV", I, N, round(S, 4), seed), ["ours", "valid"]
        if s.has(inst, methods):
            continue
        pr = ins.class_b(I, J, N, seed, S)
        M = valid.by_rule(pr, valid.known_decision(pr)[0])[0]
        if not M < math.inf:  # some decision is forbidden: there is no rule with a slack and no such bound
            continue
        for pos, m in enumerate(order(methods, [2, I, N, int(round(100 * S)), seed]), 1):
            if m == "ours":
                s.job("BV", m, "highs", I, J, N, S, seed, limit, 1, pos, lambda: ours_b(pr, limit))
            else:
                s.job("BV", m, s.solver, I, J, N, S, seed, limit, 4, pos, lambda: with_bound(usual_form_b(pr, M, False, s.solver, limit, 4), M))


def part_or(s, runs=lists.BENCHMARK, limit=1800.0):
    """Class B on data of the OR-Library; the column seed holds the number of the file (41 for cap41)"""
    for number, N, seed, S, r in runs:
        pr = ins.benchmark(number, N, seed, S, r)
        methods = ["ours", "M=10", "valid"]
        if s.has(("OR", pr.I, N, round(S, 4), number), methods):
            continue
        M = {"M=10": 10.0, "valid": valid.by_rule(pr, valid.known_decision(pr)[0])[0]}
        for pos, m in enumerate(order(methods, [5, pr.I, N, int(round(100 * S)), number]), 1):
            if m == "ours":
                s.job("OR", m, "highs", pr.I, pr.J, N, S, number, limit, 1, pos, lambda: ours_b(pr, limit))
            elif M[m] < math.inf:
                s.job("OR", m, s.solver, pr.I, pr.J, N, S, number, limit, 4, pos, lambda: with_bound(usual_form_b(pr, M[m], False, s.solver, limit, 4), M[m]))


def part_c(s, runs=lists.TIMING_C, limit=600.0, part="C", more={}):
    for Ih, Ig, K, seed, S in runs:
        I, N = Ih + Ig, sum(math.comb(32, k) for k in range(K + 1))
        bounds = {k: v for k, v in dict(C_BOUNDS, **more).items() if v is not None}
        methods = ["ours"] + [m for m in bounds if s.solver == "gurobi" or m not in GUROBI_ONLY and not m.endswith("IF")]
        if s.has((part, I, N, round(S, 4), seed), methods):
            continue
        pr = ins.class_c(Ih, Ig, K, seed, S)
        assert pr.N == N
        bounds["valid"] = valid.by_cost(pr)
        for pos, m in enumerate(order(methods, [3, I, N, int(round(100 * S)), seed]), 1):
            if m == "ours":
                s.job(part, m, "highs", I, Ig, N, S, seed, limit, 1, pos, lambda: ours_b(pr, limit))
            else:
                focus = {"IntegralityFocus": 1} if m.endswith("IF") else None
                top = min(limit, 60.0) if focus and part != "CS" else limit  # seconds; the parameter can make a run much longer
                s.job(part, m, s.solver, I, Ig, N, S, seed, top, 4, pos, lambda: with_bound(usual_form_c(pr, bounds[m], s.solver, top, 4, focus), bounds[m]))


def part_cs(s):
    part_c(s, lists.HARDENING_SMALL, 600.0, "CS", {"M=1e6": 1e6, "M=1e6 IF": 1e6})


def part_th(s):
    part_c(s, lists.THRESHOLD, 600.0, "TH", {"M=1e3": 1e3, "ind": None, "direct": None})


def part_to(s, limit=60.0):
    """the 80 runs of part TH with other pairs of a bound and an integrality tolerance; three pairs have the product 0.1"""
    if s.solver != "gurobi":
        return print("This part needs Gurobi.")
    for Ih, Ig, K, seed, S in lists.THRESHOLD:
        pr = ins.class_c(Ih, Ig, K, seed, S)
        for pos, m in enumerate(order(list(TOLERANCES), [4, Ih, pr.N, int(round(1e4 * S)), seed]), 1):
            M, tol = TOLERANCES[m]
            s.job("TO", m, "gurobi", Ih + Ig, Ig, pr.N, S, seed, limit, 4, pos, lambda: with_bound(usual_form_c(pr, M, "gurobi", limit, 4, {"IntFeasTol": tol}), M))


def proved_bound(pr):
    """(M, seconds) for the bound proved in advance for Class B; the time includes the search for the known decision"""
    t = time.perf_counter()
    pr.cache = {}
    M = valid.by_rule(pr, valid.known_decision(pr)[0])[0]
    return M, time.perf_counter() - t


def part_bt(s):
    """how long does it take to compute the bound proved in advance? no optimization model is solved here"""
    jobs = [("class B", ins.class_b, q, q[1], q[2], q[4], q[3]) for q in lists.TIMING_B]
    jobs += [("benchmark", ins.benchmark, q, 50, q[1], q[3], q[0]) for q in lists.BENCHMARK]
    for name, make, args, J, N, S, seed in jobs:
        pr = make(*args)

        def work():
            M, t = proved_bound(pr)
            return dict(status="optimal" if M < math.inf else "no such bound", seconds=t, note="M=%.6g" % M)

        s.job("BT", name, "highs", pr.I, J, N, S, seed, NAN, 1, 1, work)


def part_w(s, limit=600.0):
    """Class B with ambiguity sets of different width; the column note holds the width, the bound and the seconds to compute it"""
    for I, J, N, seed, S, e in lists.WIDTH:
        names = {"ours e=%g" % e: "ours", "valid e=%g" % e: "valid"}
        if s.has(("W", I, N, round(S, 4), seed), names):
            continue
        pr = ins.class_b(I, J, N, seed, S, *lists.band(e))
        M, t = proved_bound(pr)
        for pos, m in enumerate(order(list(names), [6, I, N, int(round(100 * S)), seed, int(round(100 * e))]), 1):
            if names[m] == "ours":
                s.job("W", m, "highs", I, J, N, S, seed, limit, 1, pos, lambda: ours_b(pr, limit))
            elif M < math.inf:

                def work():
                    row = with_bound(usual_form_b(pr, M, False, s.solver, limit, 4), M)
                    row["note"] += " bound_seconds=%.3f" % t
                    return row

                s.job("W", m, s.solver, I, J, N, S, seed, limit, 4, pos, work)


def part_ax(s, limit=300.0):
    kinds = ["cert_uniform", "cert_site"] + (["indicator", "direct"] if s.solver == "gurobi" else [])
    for I, seed, S in lists.TIMING_A + lists.EXTRA_A:
        todo = [(k, v) for k in kinds for v in ("in", "out") if I > 8 or v == "out"]  # the form "in" with 8 facilities is part A
        names = ["ours"] + [k if v == "in" else k + " out" for k, v in todo]
        if s.has(("AX", I, 100, round(S, 4), seed), names):
            continue
        inst = ins.class_a(I, seed, S)
        for pos, m in enumerate(order(names, [7, I, int(round(100 * S)), seed]), 1):
            if m == "ours":
                s.job("AX", m, "highs", I, 2 * I, 100, S, seed, limit, 1, pos, lambda: ours_a(inst, limit, 3))
            else:
                k, v = m.split()[0], "out" if m.endswith(" out") else "in"
                caps = usual_a.certified_caps(inst, v)[:2]
                s.job("AX", m, s.solver, I, 2 * I, 100, S, seed, limit, 4, pos, lambda: usual_form_a(inst, k, caps, s.solver, limit, 4, revenue=v))


def part_rc(s, limit=600.0):
    """Gurobi's bound after the root node; M* is read from the results of the command figure2"""
    if s.solver != "gurobi":
        return print("This part needs Gurobi.")
    d = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "recorded", "root_gap.csv"))
    for r in d.itertuples():
        I, J, N, S, seed = int(r.I), int(r.J), int(r.N), float(r.S), int(r.seed)
        kind = "R" + r.kind
        bounds = {"root M*": r.needed_bound * (1 + 1e-6)}
        if r.kind != "C":  # with the proved bound, Gurobi solves the instances of Class C at the root node (part C)
            bounds["root proved"] = r.proved_bound
        if s.has((kind, I, N, round(S, 4), seed), list(bounds)):
            continue
        for pos, (m, M) in enumerate(bounds.items(), 1):
            if r.kind == "A":
                inst = ins.class_a(I, seed, S)
                work = lambda: usual_form_a(inst, "M=%.12g" % M, (np.zeros(J), np.zeros(J)), "gurobi", limit, 4, "NodeLimit=1")
            else:
                pr = ins.class_b(I, J, N, seed, S) if r.kind == "B" else ins.class_c(I - J, J, 2, seed, S)
                form = (lambda: usual_form_b(pr, M, False, "gurobi", limit, 4, {"NodeLimit": 1})) if r.kind == "B" else (lambda: usual_form_c(pr, M, "gurobi", limit, 4, {"NodeLimit": 1}))
                work = form
            s.job(kind, m, "gurobi", I, J, N, S, seed, limit, 4, pos, lambda: with_bound(work(), M))


def part_a(s, runs=lists.TIMING_A, limit=600.0):
    for I, seed, S in runs:
        methods = ["ours"] + [m for m in A_METHODS if m not in GUROBI_ONLY or s.solver == "gurobi"]
        if s.has(("A", I, 100, round(S, 4), seed), methods):
            continue
        inst = ins.class_a(I, seed, S)
        valid = usual_a.certified_caps(inst, "in")[:2]
        for pos, m in enumerate(order(methods, [I, int(round(100 * S)), seed]), 1):
            if m == "ours":
                s.job("A", m, "highs", I, 2 * I, 100, S, seed, limit, 1, pos, lambda: ours_a(inst, limit, 3))
            else:
                s.job("A", m, s.solver, I, 2 * I, 100, S, seed, limit, 4, pos, lambda: usual_form_a(inst, m, valid, s.solver, limit, 4))


def part_bs(s, runs=lists.LARGE_B, limit=600.0, limit_30=1800.0):
    for I, J, N, seed, S in runs:
        if not s.has(("BS", I, N, round(S, 4), seed), ["ours"]):
            t = limit_30 if I >= 30 else limit
            pr = ins.class_b(I, J, N, seed, S)
            s.job("BS", "ours", "highs", I, J, N, S, seed, t, 1, 1, lambda: ours_b(pr, t))


def part_as(s, runs=lists.LARGE_A, limit=300.0, enumerate_to=20):
    for I, seed, S in runs:
        methods = ["ours"] + (["enumeration"] if I <= enumerate_to else [])
        if s.has(("AS", I, 100, round(S, 4), seed), methods):
            continue
        inst = ins.class_a(I, seed, S)
        s.job("AS", "ours", "highs", I, 2 * I, 100, S, seed, limit, 1, 1, lambda: ours_a(inst, limit, 1))
        if I <= enumerate_to:
            s.job("AS", "enumeration", "", I, 2 * I, 100, S, seed, NAN, 1, 2, lambda: enumeration_a(inst))


# ------------------------------------------------------------------------------------------- controlled comparisons
CONTROL_LIMIT, CONTROL_TIMES = 300.0, (10.0, 60.0)  # time limit, and the times at which the lower bound is recorded
A_CONTROLS = {"ours": "interpolation", "ours simple": "simple"}
B_CONTROLS = {"ours": "full", "ours start": "start", "ours simple": "simple"}


def peak_memory():
    """largest memory that this process has used so far, in megabytes (nan if the system does not tell)"""
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t)
                    for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
                ]

            c = Counters()
            c.cb = ctypes.sizeof(Counters)
            kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            return c.PeakWorkingSetSize / 2.0**20 if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb) else NAN
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2.0**20 if sys.platform == "darwin" else 1024.0)
    except Exception:
        return NAN


def progress(trace, final):
    """the lower bound at the times CONTROL_TIMES (a run that had ended keeps its final bound), for the column note"""
    out = []
    for t in CONTROL_TIMES:
        seen = [b for sec, b in trace if sec <= t]
        ended = not trace or t >= trace[-1][0]
        out.append("lb%d=%.6f" % (t, final if ended else (seen[-1] if seen else -np.inf)))
    return " ".join(out)


def control_a(job, bound, limit):
    inst, trace = ins.class_a(*job), []
    r = method_a.solve(method_a.Prob(inst), time_limit=limit, bound=bound, trace=trace)
    y = np.round(r["y"])
    return dict(
        status=r["status"],
        seconds=r["seconds"],
        reported=r["obj"],
        bound=r["bound"],
        gap=gap(r["obj"], r["bound"]),
        nodes=r["nodes"],
        lps=r["lps"],
        root_gap=gap(r["obj"], r["root_bound"]),
        true_value=usual_a.true_value(inst, "in", y),
        y=ystr(y),
        note=progress(trace, r["bound"]),
    )


def control_b(job, relaxation, limit):
    pr, trace = ins.class_b(*job), []
    pr.cache = {}
    q = method_b.solve(pr, "highs", limit, relaxation=relaxation, trace=trace)
    obj = NAN if q["y"] is None else q["obj"]
    value, note = true_b(pr, q["y"])
    return dict(
        status=q["status"],
        seconds=q["seconds"],
        reported=obj,
        bound=q["bound"],
        gap=gap(obj, q["bound"]),
        nodes=q["nodes"],
        lps=q["lps"],
        lp_seconds=q["t_lp"],
        sep_seconds=q["t_sep"],
        root_gap=gap(obj, q["root"]),
        root_seconds=q["root_s"],
        peak_rows=q["peak"],
        generated=q["generated"],
        true_value=value,
        y=ystr(q["y"]),
        note=(progress(trace, q["bound"]) + " " + note).strip(),
    )


def measured(function, args):
    """one run in its own process, so that the memory is that of this run"""
    full_speed()
    row = globals()[function](*args)
    row["note"] = "%s mem=%.0f" % (row["note"], peak_memory())
    return row


def fresh(function, *args):
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(measured, (function, args))


def part_ka(s, limit=CONTROL_LIMIT):
    """Class A: BFBC-S, and the same tree with the simpler bound"""
    for I, seed, S in lists.TIMING_A + lists.EXTRA_A:
        if s.has(("KA", I, 100, round(S, 4), seed), list(A_CONTROLS)):
            continue
        for pos, m in enumerate(order(list(A_CONTROLS), [8, I, int(round(100 * S)), seed]), 1):
            s.job("KA", m, "highs", I, 2 * I, 100, S, seed, limit, 1, pos, lambda: fresh("control_a", (I, seed, S), A_CONTROLS[m], limit))


def part_kb(s, limit=CONTROL_LIMIT):
    """Class B: BFBC, the multiplied relaxation with its starting constraints only, and the bound of problem (24) alone"""
    for I, J, N, seed, S in lists.TIMING_B + lists.CONTROL_FORBIDDEN:
        if s.has(("KB", I, N, round(S, 4), seed), list(B_CONTROLS)):
            continue
        for pos, m in enumerate(order(list(B_CONTROLS), [9, I, N, int(round(100 * S)), seed]), 1):
            s.job("KB", m, "highs", I, J, N, S, seed, limit, 1, pos, lambda: fresh("control_b", (I, J, N, seed, S), B_CONTROLS[m], limit))


def part_g1(s, limit=600.0):
    """Class B: Gurobi with the proved bound and ONE thread, next to BFBC, on the instances with the seeds 1 and 2"""
    for I, J, N, seed, S in lists.SINGLE_THREAD:
        inst, methods = ("G1", I, N, round(S, 4), seed), ["ours", "valid 1 thread"]
        if s.has(inst, methods):
            continue
        pr = ins.class_b(I, J, N, seed, S)
        M = valid.by_rule(pr, valid.known_decision(pr)[0])[0]
        if not M < math.inf:
            continue
        for pos, m in enumerate(order(methods, [10, I, N, int(round(100 * S)), seed]), 1):
            if m == "ours":
                s.job("G1", m, "highs", I, J, N, S, seed, limit, 1, pos, lambda: ours_b(pr, limit))
            else:
                s.job("G1", m, s.solver, I, J, N, S, seed, limit, 1, pos, lambda: with_bound(usual_form_b(pr, M, False, s.solver, limit, 1), M))


PARTS = {"A": part_a, "B": part_b, "AS": part_as, "BS": part_bs, "BV": part_bv, "C": part_c, "CS": part_cs, "TH": part_th, "TO": part_to, "OR": part_or, "RC": part_rc}
PARTS.update({"BT": part_bt, "W": part_w, "AX": part_ax, "KA": part_ka, "KB": part_kb, "G1": part_g1})


def gurobi_ready():
    """None if Gurobi works without a size limit, otherwise the reason"""
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.addMVar(2500)
        m.optimize()
        return None
    except Exception as e:
        return repr(e)[:150]


def run(folder, parts):
    solver = "gurobi"
    if set(parts) & {"A", "B", "BV", "C", "CS", "TH", "TO", "RC", "OR", "W", "AX", "G1"}:
        why = gurobi_ready()
        if why:
            solver = "highs"
            print(
                "Gurobi cannot be used here: %s\nThe standard formulations are solved with HiGHS (one thread) instead, without indicator constraints."
                % why
            )
            print("The times of the baseline are then not comparable with the paper.")
    s = Session(folder, solver)
    for p in parts:
        print("\n=== Part %s ===" % p)
        PARTS[p](s)
    if s.slow:
        print("\n%d RUNS WERE SLOW. Please repeat the same command: it repeats only these runs." % s.slow)
    else:
        print("\nAll runs of this command had full speed.")


# ------------------------------------------------------------------------------------------- reading
def load(folder, part):
    path = os.path.join(folder, FILE)
    if not os.path.exists(path):
        raise SystemExit("There is no file %s yet. Run the experiment with --run first." % path)
    d = pd.read_csv(path)
    d = d[(d.part == part) & ~d.status.astype(str).str.startswith("error")].copy()
    if not len(d):
        raise SystemExit("%s has no runs of part %s yet. Run the experiment with --run first." % (path, part))
    d = d.astype({c: int for c in ("I", "J", "N", "seed")})
    key = ["I", "J", "N", "S", "seed"]
    d = d.join(d.groupby(key).true_value.min().rename("best"), on=key)  # best known cost of the instance
    d["optimal"] = d.status == "optimal"
    d["set_ok"] = (d.true_value - d.best) <= COST_TOL * d.best.abs()
    d["value_ok"] = (d.reported - d.best).abs() <= VALUE_TOL * d.best.abs()
    d["correct"] = d.optimal & d.set_ok & d.value_ok
    return d


def check_new(*parts):
    """times differ between machines; the costs must not: compares the best cost found for every instance with the recorded one"""
    from common import NEW, RECORDED

    for part in parts:
        try:
            new, old = load(NEW, part), load(RECORDED, part)
        except SystemExit:
            print("\nPart %s: nothing to compare yet." % part)
            continue
        key = ["I", "J", "N", "S", "seed"]
        m = new.groupby(key).best.first().to_frame("new").join(old.groupby(key).best.first().to_frame("old"), how="inner")
        same = (m.new - m.old).abs() <= 1e-5 * m.old.abs()
        print("\nPart %s: the best cost agrees with the recorded one on %d of %d instances. Times depend on the machine." % (part, same.sum(), len(m)))
        print("   VERDICT: %s" % ("REPRODUCED" if same.all() and len(m) else "%d INSTANCES DIFFER (a time limit may be the reason)" % (~same).sum()))
