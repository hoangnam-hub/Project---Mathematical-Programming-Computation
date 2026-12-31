"""The instance sets of all experiments, in one place.

Class A runs are tuples (I, seed, S) or (I, seed, S, p), always with J = 2 I sites.
Class B runs are tuples (I, J, N, seed, S) plus the ambiguity set (em, sl, su) where it is not the standard one.
Class C runs are tuples (Ih, Ig, K, seed, S): candidate lines, candidate nodes, largest number of failed lines."""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TIGHT = (0.1, 0.8, 1.2)  # the ambiguity set of Table 1
WIDE = (0.8, 0.1, 1.9)  # a wider set (Sections 4.2 and 4.3)

# ---- Table 2: 480 instances, fixed bound of 100
TABLE2 = [(I, seed, S) for I in range(5, 11) for S in (0.3, 0.6, 0.9, 1.0) for seed in range(1, 21)]
TABLE2_MIP_CHECK = [(5, 1, 0.9), (5, 1, 0.3), (6, 2, 0.6), (6, 3, 0.9)]  # also solved as mixed-integer programs

# ---- Figure 1: several bounds
FIGURE1 = [(I, seed, S) for I in (5, 6) for S in (0.3, 0.6, 0.9) for seed in range(1, 9)]
FIGURE1_BOUNDS = [10.0, 30.0, 100.0, 300.0, 1000.0]

# ---- bounds that are valid for Class A (Section 4.3)
VALID_BOUNDS = [(I, seed, S) for I, seeds in ((5, 6), (6, 4)) for S in (0.3, 0.6, 0.9) for seed in range(1, seeds + 1)]

# ---- agreement with enumeration (Section 4.5)
ENUMERATION_A = [
    (I, 100 + k, S, p)
    for I, n in ((5, 20), (8, 20), (10, 20), (12, 10))
    for S in (0.3, 0.6, 0.9)
    for p in (150.0, 225.0, 300.0)
    for k in range(1, n + 1)
]
ENUMERATION_B = [
    (I, J, N, seed, S, band) for band in (TIGHT, WIDE) for I, J, N in ((5, 5, 50), (6, 10, 100), (8, 10, 100)) for S in (0.3, 0.6) for seed in (1, 2)
]
ENUMERATION_STRONG = [
    (I, J, N, seed, S, TIGHT)
    for I, J, N in ((5, 5, 50), (6, 10, 100), (8, 10, 100), (8, 20, 100), (10, 20, 100))
    for S in (0.7, 0.8, 0.9, 1.0)
    for seed in (1, 2, 3)
]
ENUMERATION_NARROW = [
    (I, 10, N, seed, S, (e, 1 - 2 * e, 1 + 2 * e))
    for I, N in ((5, 40), (6, 60), (7, 100))
    for S in (0.3, 0.9)
    for e in (0.02, 0.05)
    for seed in range(1, 6)
]
with open(os.path.join(HERE, "open_nothing_forbidden.csv")) as _f:  # the 82 of 360 instances in which this decision is forbidden
    ENUMERATION_CUT = [(int(r["I"]), 20, 100, int(r["seed"]), float(r["S"]), TIGHT) for r in csv.DictReader(_f)]
ENUMERATION_CUT_SEARCHED = [(I, 20, 100, seed, S, TIGHT) for I in (6, 8, 10) for S in (0.3, 0.6) for seed in range(1, 61)]

# ---- Class C, network hardening (Sections 4.1 to 4.4): enumeration and the effect of a bound; timing runs of Table 5
HARDENING_SMALL = [(Ih, 4, 2, seed, S) for Ih in (6, 8, 10) for S in (0.5, 0.9) for seed in (1, 2, 3, 4, 5)]
HARDENING_BOUNDS = [0.05, 0.1, 0.2, 0.5, 1.0]  # bounds M on the multipliers, in the units of the standard formulation
THRESHOLD_S = [0.30, 0.35, 0.40, 0.42, 0.44, 0.45, 0.46, 0.4615, 0.4616, 0.465, 0.47, 0.48, 0.50, 0.52, 0.55, 0.60]
THRESHOLD = [(32, 8, 2, seed, S) for S in THRESHOLD_S for seed in (1, 2, 3, 4, 5)]  # Figure 2: the predicted threshold is 6/13
TIMING_C = [(32, 8, K, seed, S) for K in (2, 3) for S in (0.5, 0.9) for seed in (1, 2, 3)]

# ---- Tables 3 to 5 and Figure 2: timing runs
TIMING_A = [(8, seed, S) for seed in range(1, 11) for S in (0.3, 0.9)]
TIMING_B = [(I, 20, 100, seed, S) for seed in (1, 2, 3, 4, 5) for I in (8, 12, 15, 20) for S in (0.3, 0.6)]
# Class B on data of the OR-Library: number of the file, scenarios, seed of the scenarios, S, sale price (0: only costs count,
# as in the original problem)
BENCHMARK = [(41, 100, 1, 0.3, 0.0), (71, 100, 1, 0.3, 0.0), (41, 100, 1, 0.6, 0.0), (71, 100, 1, 0.6, 0.0), (81, 100, 1, 0.3, 0.0), (101, 100, 1, 0.3, 0.0)]
LARGE_A = [(I, seed, S) for I in (12, 15, 18, 20, 25, 30) for S in (0.3, 0.9) for seed in (1, 2, 3)]
LARGE_A += [(I, seed, S) for I in (40, 50) for S in (0.3, 0.9) for seed in (1, 2)]
EXTRA_A = [q for q in LARGE_A if q[0] in (12, 15)]
LARGE_B = [(15, 20, 100, 1, S) for S in (0.3, 0.6)]
LARGE_B += [(I, 20, N, seed, S) for I, N in ((20, 500), (20, 2000), (30, 500)) for S in (0.3, 0.6) for seed in (1, 2)]

# ---- the standard formulation without the constraints that exclude forbidden decisions (Section 2.3)
FORBIDDEN = [(I, 20, 100, 3, S) for I in (15, 20) for S in (0.3, 0.6)]
# The root gaps (Figure 2a) and the bounds proved in advance were computed for a part of the timing instances: the first five
# (Class A) and the first three (Class B) seeds
MEASURED_A = [k for k in TIMING_A if k[1] <= 5]
MEASURED_B = [k for k in TIMING_B if k[3] <= 3]
SINGLE_THREAD = [k for k in TIMING_B if k[3] <= 2]  # command controls: Gurobi with one thread

# ---- Class B with ambiguity sets of different width (Section 4.3); the seeds without a forbidden decision
WIDTHS = [0.1, 0.15, 0.2, 0.3, 0.4]
WIDTH = [(I, 20, 100, seed, S, e) for I in (12, 15) for S in (0.3, 0.6) for seed in (1, 2, 4) for e in WIDTHS]


def band(e):
    """tolerances of the mean and of the second moment for the width e; 0.1 gives the ambiguity set of Table 1"""
    return (e, round(1 - 2 * e, 10), round(1 + 2 * e, 10))


# ---- certificates (Section 4.5)
CERTIFICATES = [(15, 20, 100, 1, 0.3), (15, 20, 100, 1, 0.6), (20, 20, 100, 1, 0.3), (20, 20, 500, 1, 0.3)]
CERTIFICATES += [(20, 20, 500, 1, 0.6), (20, 20, 2000, 1, 0.6), (30, 20, 500, 1, 0.3)]
CERTIFICATES_SMALL = [
    (I, J, N, seed, S, band)
    for band in (TIGHT, WIDE)
    for I, J, N in ((4, 5, 50), (5, 5, 50), (6, 10, 100), (7, 8, 100))
    for S in (0.3, 0.6)
    for seed in (1, 2, 3)
]

# ---- limits (Section 4.5)
LIMITS_FORBIDDEN = [(15, 100, 0.8), (15, 100, 0.9), (15, 500, 0.9), (15, 500, 1.0), (20, 100, 0.9), (20, 500, 0.9), (20, 2000, 0.9), (20, 2000, 1.0)]
LIMITS_FORBIDDEN = [(I, 20, N, 1, S) for I, N, S in LIMITS_FORBIDDEN]
CONTROL_FORBIDDEN = list(LIMITS_FORBIDDEN)  # command controls: the eight difficult instances of Section 4.5
_KINDS = [("facility", 15, 10, 2), ("facility", 15, 10, 3), ("facility", 20, 15, 3), ("facility", 20, 20, 3)]
_KINDS += [("network", 10, 20, 2), ("network", 10, 20, 3), ("network", 15, 30, 3), ("network", 15, 30, 4)]
_KINDS += [("random", 10, 10, 3), ("random", 15, 15, 4), ("random", 20, 20, 5)]
LIMITS_BINARY = [k + (seed,) for k in _KINDS for seed in (1, 2)]

# ---- which experiments use which Class A and Class B instance files
USES_A = dict(table2=TABLE2, figure1=FIGURE1, valid_bounds=VALID_BOUNDS, enumeration=ENUMERATION_A, table4=TIMING_A, larger=LARGE_A)
USES_B = dict(
    enumeration=ENUMERATION_B + ENUMERATION_STRONG + ENUMERATION_NARROW + ENUMERATION_CUT_SEARCHED,
    table5=TIMING_B,
    width=[q[:5] for q in WIDTH],
    larger=LARGE_B,
    forbidden=FORBIDDEN,
    certificates=CERTIFICATES + CERTIFICATES_SMALL,
    limits=LIMITS_FORBIDDEN,
)
USES_C = dict(hardening=HARDENING_SMALL, network=TIMING_C, figure2=THRESHOLD, table3=THRESHOLD)


def use_sample():
    """keeps a small part of every long experiment (option --sample). The lists are changed in place, before any run starts."""

    def keep(runs, test):
        runs[:] = [r for r in runs if test(r)]

    keep(TABLE2, lambda r: r[0] <= 7 and r[1] <= 3)
    keep(FIGURE1, lambda r: r[0] == 5 and r[1] <= 3)
    keep(VALID_BOUNDS, lambda r: r[0] == 5 and r[1] <= 2)
    keep(ENUMERATION_A, lambda r: r[0] <= 8 and r[1] <= 102)
    keep(ENUMERATION_B, lambda r: r[0] <= 6 and r[3] == 1)
    keep(ENUMERATION_STRONG, lambda r: r[0] <= 6 and r[3] == 1)
    keep(ENUMERATION_NARROW, lambda r: r[0] == 5 and r[3] == 1)
    keep(ENUMERATION_CUT, lambda r: r[0] == 6)
    keep(ENUMERATION_CUT_SEARCHED, lambda r: r[0] == 6 and r[3] <= 5)
    keep(HARDENING_SMALL, lambda r: r[0] == 6 and r[3] <= 2)
    keep(THRESHOLD, lambda r: r[3] == 1 and r[4] in (0.40, 0.46, 0.4615, 0.4616, 0.48, 0.55))
    keep(TIMING_A, lambda r: r[1] <= 2)
    keep(TIMING_B, lambda r: r[0] == 8)
    keep(TIMING_C, lambda r: r[2] == 2 and r[3] == 1)
    keep(WIDTH, lambda r: r[0] == 12 and r[3] == 1 and r[4] == 0.3)
    keep(BENCHMARK, lambda r: r[0] == 71 and r[3] == 0.3)
    keep(MEASURED_A, lambda r: r[1] == 1)
    keep(MEASURED_B, lambda r: r[0] == 8)
    keep(LARGE_A, lambda r: r[0] <= 20 and r[1] == 1)
    keep(EXTRA_A, lambda r: False)  # only the instances with 8 facilities
    keep(LARGE_B, lambda r: r[0] == 15)
    keep(FORBIDDEN, lambda r: r[0] == 15)
    keep(CERTIFICATES, lambda r: r[0] == 15)
    keep(CERTIFICATES_SMALL, lambda r: r[0] <= 5 and r[3] == 1)
    keep(LIMITS_FORBIDDEN, lambda r: r[0] == 15 and r[2] == 100)
    keep(LIMITS_BINARY, lambda r: r[1] <= 10)
    keep(SINGLE_THREAD, lambda r: r[0] == 8)
    keep(CONTROL_FORBIDDEN, lambda r: False)
