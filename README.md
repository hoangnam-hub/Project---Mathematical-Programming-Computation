# ddro_exact

**Code, instances and results for the paper**

> Hoang Nam Nguyen: *The cost of big-M bounds in decision-dependent distributionally robust optimization
> and a bound-free branch-and-cut method.* Manuscript, 2026.

Decision-dependent distributionally robust problems are usually solved by a dual reformulation that needs an upper bound *M* on dual
multipliers. The paper does three things, and this repository lets you check each of them:

1. **Measure** what the bound costs. A bound that is too small changes the decision: M = 100 does so on 242 of 480 instances. A valid bound
   that is too large does so as well: with M = 10^4, Gurobi reports a suboptimal decision as optimal in 54 of 80 runs. And without a stated
   bound, Gurobi explores the complete enumeration tree on all 46 facility location instances with 8 or 12 facilities.
2. **Predict** both effects before the run. Theorem 1 gives the threshold from which on a valid bound weakens the relaxation, and the
   experiments confirm it to four digits. On 60 problems of one instance class, the root gap with a proved bound is below 20% if all
   decisions have a common distribution and above 400% otherwise. Proposition 2 gives a limit for the error that a large bound can cause through the tolerance of
   the solver. Its leading term depends only on the product of M and the tolerance; the other term, c tol, is at most 0.7% of the cost in our runs.
3. **Remove** the bound: a bound-free reformulation and two exact methods without any M. **BFBC** (bound-free branch-and-cut) is for one
   shared distribution, and its variant **BFBC-S** is for separate distributions.

**When to use which method?** With separate distributions, BFBC-S was faster than Gurobi on every instance: it solves all instances
with up to 40 facilities within two minutes, and Gurobi finishes none with 15 facilities within five minutes. (Up to about 15 facilities,
complete enumeration in compiled code is as fast; with 20 facilities it takes 42 to 45 seconds and BFBC-S 1 to 14.) With one shared distribution, prove a bound in
advance (`solvers/valid_bound_shared.py` does this) and use it in the standard formulation, or use BFBC. In our tests, BFBC was faster on
32 of 34 instances of Class B, and on 59 of 60 problems of this class with ambiguity sets of different width. The standard formulation was
faster on 17 of 18 instances of Class C and of the benchmark data of the OR-Library, where small bounds can be proved; BFBC did not finish
on the benchmark data within 30 minutes. If no bound can be proved, BFBC still works.

![Figure 2 of the paper](docs/figure2.png)

*Left: the root gap of the standard formulation grows in proportion to M, even from the smallest correct bound M\* on; the dashed lines
are our relaxations, which contain no M. Right: Theorem 1 predicts at which strength S of the decision effect this loss sets in
(dotted line, S = 6/13). The number of nodes of the solver changes at the same place.*

## 1. Check the main findings in five minutes (no commercial solver)

You need Python 3.12 or newer. Clone the repository, or press **Code** and **Download ZIP** and unzip the file.

    git clone https://github.com/hoangnam-hub/ddro_exact.git
    cd ddro_exact
    pip install -r requirements.txt
    python reproduce.py tour

The tour takes less than one minute and computes everything while you watch. This is its output, shortened:

    1. A bound that is too small gives a suboptimal plan with an optimality gap of zero (Figure 1a, Section 4.2)
       HiGHS, fixed bound M = 100:      gap 0, reported worst-case profit     2,353
       the same plan, evaluated again:                                      17,205
       best of all 32 plans (enumeration):                                  20,082
       BFBC-S, no bound:                                                    20,082
       [ok] the three numbers of Figure 1(a): 2,353 / 17,205 / 20,082
       [ok] BFBC-S returns the enumerated optimum
    2. A valid bound is expensive, and Theorem 1 predicts when (Figure 2, Section 4.3)
       Network hardening with 32 lines, valid bound M = 10^4. Theorem 1: the loss is limited for S <= 6/13 = 0.46153...,
       and grows without limit for larger S.
       S            root gap of the relaxation    nodes used by HiGHS
       0.4615                              25%                     35
       0.4616                             457%                    540
       0.5000                          320701%                    957
       [ok] the root gap changes its behaviour between S = 0.4615 and S = 0.4616
       [ok] so does the size of the search tree
    3. Without a bound the relaxation stays strong (Section 4.4)
       The last instance (S = 0.50), BFBC, no bound: root gap 0.00%, 1 node(s), 4.0 s
       Class A, 8 facilities, BFBC-S: 19 nodes, 0.07 s (Gurobi with M = 10^6 needs 2^9 - 1 = 511 nodes, Table 4)
       [ok] root gap below 1% where the standard relaxation has 320,701%
       [ok] the optimum of all 256 plans, in 19 nodes
    4. The optimum can be verified without any solver, in integer arithmetic (Section 4.5)
       certificate_I30_N500_S0.3_seed1.json: 30 facilities, 500 scenarios, proved relative gap 5.5e-12
       [ok] certificate accepted; 6 more in the folder certificates/
    ALL FINDINGS CONFIRMED (27 seconds)

`python reproduce.py version` prints the version number and checks the files of this archive against the list `CHECKSUMS.txt`.
`python reproduce.py check` (half a minute) compares both methods with complete enumeration on small instances of every kind and must
end with `ALL CHECKS PASSED`.

## 2. Reproduce every table and figure

Each item of the paper has one command.

    python reproduce.py table2                    print the result from the recorded data (seconds)
    python reproduce.py table2 --run              compute it again and compare with the recorded data
    python reproduce.py table2 --run --sample     the same for a small part of the instances (about a minute)

A repeated computation ends with `VERDICT: REPRODUCED`, or with a list of the rows that differ.

| Command | Paper | What it shows | Time with `--run` (\*) | Gurobi |
|---|---|---|---|---|
| `example` | Section 1, Figure 1(a) | the example of the introduction, with an open-source solver | 20 seconds |  |
| `table2` | Table 2 | a fixed bound of 100 on 480 instances | 2 minutes |  |
| `detection` | Section 4.2 | a second evaluation exposes 334 of 337 suboptimal results | 10 minutes |  |
| `table3` | Table 3 | limit for the error of a large M (Proposition 2), computed before the run, against the errors of three solvers | 10 minutes; 60 with HiGHS and SCIP |  |
| `table4` | Table 4, 8 facilities | Class A: BFBC-S against Gurobi | 20 minutes | yes |
| `table5` | Table 5, Class B | BFBC against Gurobi | 10 hours | yes |
| `proved_bound` | Table 5, "Proved" | Class B: Gurobi with the smallest bound that can be proved in advance | 70 minutes | yes |
| `network` | Table 5, Class C | BFBC against Gurobi | 4.5 hours | yes |
| `benchmark` | Section 4.4, benchmark data | BFBC against Gurobi on data of the OR-Library | 6 hours | yes |
| `extra` | Table 4 (12 and 15 facilities), Sections 4.3 and 4.4 | Class A with the revenue outside the worst case and with 12 and 15 facilities; Class B with sets of different width; time to compute a proved bound | 7 hours | yes |
| `scale_free` | Section 4.4, summary | root gaps with the proved bounds, which do not depend on the units; shares of the time of BFBC | 15 minutes |  |
| `larger` | Section 4.4, larger instances | our methods on larger instances | 75 minutes |  |
| `figure1` | Figure 1 | the example, and incorrect results against the bound M | 3 minutes |  |
| `figure2` | Figure 2 | loss of the linear relaxation against M, and the predicted threshold | 1 hour |  |
| `width` | Section 4.3 | Class B with ambiguity sets of different width: common members, proved bounds and root gaps | 10 minutes |  |
| `hardening` | Sections 4.2 and 4.5 | Class C: effect of a bound, and agreement with enumeration | 8 minutes |  |
| `forbidden` | Section 2.3 | the standard formulation may return a forbidden decision | 2 hours | yes |
| `solver_effects` | Sections 4.2 and 4.3 | Gurobi: errors for eight pairs of M and tolerance, the predicted threshold in its search, and its root bound after cuts | 30 minutes | yes |
| `valid_bounds` | Section 4.3 | bounds that can be proved in advance, against the largest multipliers | 3 minutes |  |
| `enumeration` | Section 4.5 | agreement of both methods with complete enumeration | 25 minutes |  |
| `theorems` | Section 4.5 | the theorems on 750 random problems and 300 random nodes, Proposition 2 on 300 problems | 1 minute |  |
| `certificates` | Section 4.5 | certificates in exact arithmetic | 6 minutes |  |
| `limits` | Section 4.5, Limits | several forbidden decisions; two-stage problems with binary uncertainty (not in the paper) | 25 minutes |  |
| `instances` | Section 4.1 | draws the instance files again and compares | 10 seconds |  |

(\*) Two processes on two cores; the runs that need Gurobi, and `larger`: one after the other on the laptop described below.

**Three levels of checking**

| Level | Time | Commands | Gurobi |
|---|---|---|---|
| Quick | 2 minutes | `python reproduce.py tour check` | no |
| All results that do not depend on the machine | about 3 hours | `python reproduce.py example table2 table3 detection figure1 figure2 width scale_free hardening valid_bounds theorems certificates enumeration limits --run` | no |
| All timing results | about 30 hours | `python reproduce.py table4 table5 proved_bound network benchmark larger solver_effects extra --run` | yes |

**What should agree.** Costs, decisions, root bounds, and counts of correct and incorrect results do not depend on the speed of the
machine and should agree. Times differ. Node counts of HiGHS and Gurobi can differ between versions; `requirements.txt` lists the versions
we used. Where a run has a time limit, a slower machine may solve fewer instances.

**Without Gurobi**, `table4`, `table5`, `network`, `proved_bound`, `benchmark` and `extra` use HiGHS for the standard formulation and leave out the
indicator constraints and the products without a bound. Costs can then be checked, but times are not comparable. All printed results are in the folder `expected_output/`, so that
they can be read without running anything. [docs/CLAIMS.md](docs/CLAIMS.md) lists **every number of the abstract and of the main
statements** with the command and the line of output that shows it.

An interrupted run of the timing experiments continues where it stopped when the same command is given again.

## 3. Solve your own model

`examples/own_model.py` is a complete small example (three decisions, four scenarios). The core is

```python
from generic_model import Model, solve

#  min  cost'y + max { sum p_n h_n(y) : p >= 0, sum p_n = 1, psi p <= beta0 + beta1 y },   h_n(y) = max of a + g'y over pieces[n]
model = Model(cost, psi, beta0, beta1, pieces)
result = solve(model)      # no bound on multipliers is asked for
print(result["status"], result["value"], result["decision"])
```

The network application of the paper (`solvers/class_c_model.py`, 130 lines) shows how to supply a function for h_n instead of a list
of pieces. The solver itself did not have to be changed for it.

## 4. What is in the repository

    reproduce.py            the command for every table and figure
    solvers/                the two methods, the standard formulations, bounds that can be proved in advance, the certificate checker
    experiments/            one short file per table or figure; lists.py states all instance sets
    instances/              490 instance files (JSON, all digits), so no random numbers are needed
    certificates/           certificates of optimality, checked by certificate_check.py in integer arithmetic, without a solver
    results/recorded/       the data behind the paper
    expected_output/        what every command prints
    examples/, tests/       own_model.py; tests for pytest
    docs/                   CLAIMS.md, FILES_AND_MODELS.md (instances, solver settings, notation, all source files)

The two methods are `solvers/class_b_solver.py` (**BFBC**, one shared distribution, Sections 2.4 and 3.1 to 3.3; Algorithm 1 of the
paper) and `solvers/class_a_solver.py` (**BFBC-S**, separate distributions, Section 3.4).

## 5. Installation details

- Python 3.12 or newer; tested with 3.13 on Linux and 3.14 on Windows 11. `pip install -r requirements.txt` installs NumPy, SciPy, pandas,
  Matplotlib and the open-source solver HiGHS.
- Two small C files are compiled automatically on first use, with `gcc` or `cc` on Linux and macOS and with the compiler of the
  Python package `ziglang`, which is in `requirements.txt`, on Windows.
- SCIP (`pip install pyscipopt`) is optional; only one line of `table3` uses it.
- Gurobi with a full (for example academic) licence is needed only for the rows marked "yes" above: `pip install gurobipy==13.0.2`.

## 6. Machine of the recorded results

All timing results (Tables 3 to 5, the comparisons of Section 4.4, and the runs of Gurobi for Section 4.3): one laptop with an Intel Core
i5-13450HX processor (16 logical cores) and 16 GB of memory, on mains power, Windows 11, Python 3.14.6, NumPy 2.4.6, SciPy 1.18.0,
HiGHS 1.16.1, Gurobi 13.0.2, C code compiled with zig 0.17.1. The 2,248 runs were made between 25 and 29 December 2026, one after the other.
The same fixed computation was timed before and after every run. It took 0.35 seconds in the median and between 0.31 and 0.47 seconds
over all runs; a run during which it took more than 1.5 times the shortest time is repeated automatically. The file
`results/recorded/timing.csv` contains date, time and this check for every run. The runs of the command `forbidden` were made earlier on
the same laptop.

All other results: a Linux computer with two cores, Python 3.13, HiGHS 1.16.1, SCIP 10.0.1 (pyscipopt 6.4.0). They are costs, decisions
and counts. Three of them contain runs with a time limit: the runs of HiGHS and SCIP in `table3` (60 seconds), the command `enumeration`
(fourth row, 150 seconds) and the eight instances of the paragraph "Limits" (300 seconds).

## Licence and citation

MIT License, see the file `LICENSE`. HiGHS (MIT License), NumPy, SciPy and Matplotlib (BSD-type licences) and Gurobi (commercial) are
not part of this package. Citation data are in `CITATION.cff`. Questions: hoangnam@hcmus.edu.vn
