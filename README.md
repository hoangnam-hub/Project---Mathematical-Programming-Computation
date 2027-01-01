# ddro_exact

**Code, instances and results for the paper**

> Hoang Nam Nguyen: *The cost of big-M bounds in decision-dependent distributionally robust optimization
> and a bound-free branch-and-cut method.* Manuscript, 2026.

This repository lets you check **every table, every figure and every number** of the paper. The quick check in Section 1 takes two minutes
and needs no commercial solver.

| You want to | Do this | Time |
|---|---|---|
| see that the main findings are true | `python reproduce.py tour` (Section 1) | 1 minute |
| see one table or figure of the paper | `python reproduce.py table2`, for example (Section 2) | seconds |
| compute a table or figure again | add `--run`, or `--run --sample` for a small part (Section 2) | minutes to hours |
| find where one number of the paper comes from | open [docs/CLAIMS.md](docs/CLAIMS.md) | |

## 1. Quick Start (Two Minutes, No Commercial Solver)

**Step 1.** Install Python 3.12 or newer.

**Step 2.** Get the code: press the green button **Code** on the GitHub page, then **Download ZIP**, and unzip the file.
(Or type `git clone https://github.com/hoangnam-hub/ddro_exact.git`.)

**Step 3.** Open a terminal in the unzipped folder, the one that contains `reproduce.py`, and type

    pip install -r requirements.txt
    python reproduce.py tour

If `python` is not found, type `python3` instead (Linux, macOS) or `py` (Windows).

**What you should see.** The tour takes less than one minute. It computes one example of every main finding while you watch, and its
last line must be `ALL FINDINGS CONFIRMED`. This is its output, shortened:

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
       The last instance (S = 0.50), BFBC, no bound: root gap 0.00%, 1 node(s), 4.7 s
       Class A, 8 facilities, BFBC-S: 19 nodes, 0.09 s (Gurobi with M = 10^6 needs 2^9 - 1 = 511 nodes, Table 4)
       [ok] root gap below 1% where the standard relaxation has 320,701%
       [ok] the optimum of all 256 plans, in 19 nodes
    4. The optimum can be verified without any solver, in integer arithmetic (Section 4.5)
       certificate_I30_N500_S0.3_seed1.json: 30 facilities, 500 scenarios, proved relative gap 5.5e-12
       [ok] certificate accepted; 6 more in the folder certificates/
    ALL FINDINGS CONFIRMED (30 seconds)

**Step 4 (optional).** Two more quick checks:

    python reproduce.py check       both methods against complete enumeration (half a minute); must end with ALL CHECKS PASSED
    python reproduce.py version     version number; checks that no file of this archive is missing or changed

## 2. Reproduce Every Table and Figure

Each item of the paper has one command, and each command has three forms. For Table 2, for example:

    python reproduce.py table2                    print the table from the recorded data (seconds)
    python reproduce.py table2 --run              compute it again and compare with the recorded data
    python reproduce.py table2 --run --sample     the same for a small part of the instances (about a minute)

- The first form prints the table with the numbers of the paper. The same text is in the folder `expected_output/`, so that it can
  also be read without running anything.
- A repeated computation ends with `VERDICT: REPRODUCED`, or with a list of the rows that differ.
- The commands `figure1` and `figure2` draw the figures again and write them as PDF files to `results/drawn/` (with `--run`: to
  `results/new/`). The figures of the paper are `results/recorded/figure1.pdf` and `results/recorded/figure2.pdf`.
- `python reproduce.py` without a command lists all commands.

The table follows the order of the paper.

| In the paper | Command | What it shows | Time with `--run` (\*) | Gurobi |
|---|---|---|---|---|
| Figure 1 | `figure1` | the example, and incorrect results against the bound M | 3 minutes |  |
| Section 1, Figure 1(a) | `example` | the example of the introduction, with an open-source solver | 20 seconds |  |
| Table 1, Section 4.1 | `instances` | draws the instance files again and compares | 10 seconds |  |
| Table 2 | `table2` | the whole table: a fixed bound of 100 on 480 instances; below it, the audit of these numbers (both bounds, all optimal dual solutions, tolerances and residuals) | 2 minutes |  |
| Section 4.2; Online Resource 1, Table S2 | `detection` | a second evaluation flags 334 of 337 suboptimal results, and 378 of the 773 results with an optimal decision | 10 minutes |  |
| Sections 4.2 and 4.5 | `hardening` | Class C: effect of a bound, and agreement with enumeration | 8 minutes |  |
| Sections 4.2 and 4.3 | `solver_effects` | Gurobi: errors for eight pairs of M and tolerance, the predicted threshold in its search, and its root bound after cuts | 30 minutes | yes |
| Table 3 | `table3` | the whole table: errors of Gurobi for eight pairs of M and tolerance, with the limit of Proposition 2; below it, HiGHS and SCIP. With `--run`, the limit is computed again; the runs of Gurobi are computed again by `solver_effects` | 10 minutes; 60 with HiGHS and SCIP |  |
| Figure 2 | `figure2` | loss of the linear relaxation against M, and the predicted threshold | 1 hour |  |
| Section 4.3; Online Resource 1, Table S1 | `slope` | the slope of Theorem 1, computed in advance by a linear program without M, against the measured fall of the relaxation | 1 minute |  |
| Section 4.3 | `width` | Class B with ambiguity sets of different width: common members, proved bounds and root gaps | 10 minutes |  |
| Section 4.3 | `valid_bounds` | bounds that can be proved in advance, against the largest multipliers | 3 minutes |  |
| Table 4 | `table4` | the whole table: Class A, BFBC-S against Gurobi | 20 minutes | yes |
| Table 4 (12 and 15 facilities), Sections 4.3 and 4.4 | `extra` | the runs behind the right part of Table 4; Class B with sets of different width; time to compute a proved bound | 7 hours | yes |
| Table 5 | `table5` | the whole table: BFBC against Gurobi on Classes B and C; below it, Class B with all bounds. With `--run`, Class B is computed again; the column "Proved" and the rows of Class C by the next two commands | 10 hours | yes |
| Table 5, column "Proved" | `proved_bound` | the runs behind this column: Gurobi with the smallest bound that can be proved in advance | 70 minutes | yes |
| Section 4.4; Online Resource 1 | `paired` | BFBC and Gurobi with the proved bound, instance by instance: who solved what, ratios of the times, gaps of the stopped runs, time with the bound | seconds (reads the timing runs) |  |
| Table 5, rows of Class C | `network` | the runs behind these rows, and all methods on 30 small instances | 4.5 hours | yes |
| Section 4.4, benchmark data | `benchmark` | BFBC against Gurobi on data of the OR-Library | 6 hours | yes |
| Sections 4.4 and 4.5; Online Resource 1, Tables S3 and S4 | `controls` | BFBC-S and BFBC against simpler bounds in the same tree; the eight difficult instances; Gurobi with one thread; the inequalities of Basciftci et al. | 6 hours | part G1 |
| Section 4.4, larger instances | `larger` | our methods on larger instances | 75 minutes |  |
| Section 4.4, summary | `scale_free` | root gaps with the proved bounds, which do not depend on the units; shares of the time of BFBC | 15 minutes |  |
| Section 4.5 | `enumeration` | agreement of both methods with complete enumeration | 25 minutes |  |
| Section 4.5 | `theorems` | the theorems on 750 random problems and 300 random nodes, Proposition 2 on 300 problems | 1 minute |  |
| Section 4.5 | `certificates` | certificates in exact arithmetic | 6 minutes |  |
| Section 4.5, Limits | `limits` | several forbidden decisions; two-stage problems with binary uncertainty (not in the paper) | 25 minutes |  |
| Section 2.3 | `forbidden` | the standard formulation may return a forbidden decision | 2 hours | yes |

(\*) Two processes on two cores; the runs that need Gurobi, and `larger`: one after the other on the laptop described in Section 8.

**Where every number comes from.** [docs/CLAIMS.md](docs/CLAIMS.md) lists every number of the abstract and of the main statements of
the paper, with the command and the line of output that shows it.

**Three levels of checking**

| Level | Time | Commands | Gurobi |
|---|---|---|---|
| Quick | 2 minutes | `python reproduce.py tour check` | no |
| All results that do not depend on the machine | about 3 hours | `python reproduce.py example table2 table3 detection figure1 figure2 width scale_free hardening valid_bounds theorems certificates enumeration limits --run` | no |
| All timing results | about 36 hours | `python reproduce.py table4 table5 proved_bound network benchmark larger solver_effects extra controls --run` | yes |

**What should agree.** Costs, decisions, root bounds, and counts of correct and incorrect results do not depend on the speed of the
machine and should agree. Times differ. Node counts of HiGHS and Gurobi can differ between versions; `requirements.txt` lists the versions
we used. Where a run has a time limit, a slower machine may solve fewer instances.

**Without Gurobi**, `table4`, `table5`, `network`, `proved_bound`, `benchmark` and `extra` use HiGHS for the standard formulation and leave out the
indicator constraints and the products without a bound. Costs can then be checked, but times are not comparable. All printed results are in the folder `expected_output/`, so that
they can be read without running anything.

## 3. What the Paper Shows

Decision-dependent distributionally robust problems are usually solved by a dual reformulation that needs an upper bound *M* on dual
multipliers. The paper does three things, and this repository lets you check each of them:

1. **Measure** what the bound costs. A bound that is too small changes the decision: M = 100 does so on 242 of 480 instances. A valid bound
   that is too large does so as well: with M = 10^4, Gurobi reports a suboptimal decision as optimal in 54 of 80 runs. And without a stated
   bound, Gurobi explores the complete enumeration tree on all 46 facility location instances with 8 or 12 facilities.
2. **Predict** both effects before the run. Theorem 1 gives the threshold from which on a valid bound weakens the relaxation, and the
   experiments confirm it to four digits. It also gives the slope of this loss by a linear program without M, which agrees with the
   measured slope to eight digits (command `slope`). On 60 problems of one instance class, the root gap with a proved bound is below 20% if all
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

## 4. Solve Your Own Model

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

## 5. What Is in the Repository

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

## 6. Installation Details

- Python 3.12 or newer; tested with 3.13 on Linux and 3.14 on Windows 11. At every change of the repository, GitHub runs the tour, the
  check and a sample of three results on Linux and on Windows (file `.github/workflows/check.yml`). macOS is not tested automatically. `pip install -r requirements.txt` installs NumPy, SciPy, pandas,
  Matplotlib and the open-source solver HiGHS.
- Two small C files are compiled automatically on first use, with `gcc` or `cc` on Linux and macOS and with the compiler of the
  Python package `ziglang`, which is in `requirements.txt`, on Windows.
- SCIP (`pip install pyscipopt`) is optional; only one line of `table3` uses it.
- Gurobi with a full (for example academic) licence is needed only for the rows marked "yes" above: `pip install gurobipy==13.0.2`.

## 7. What Is New

### Version 1.0.4

A maintenance release. No solver, no instance and no recorded result has changed.

- **`instances/index.csv`** lists every instance file with the experiments that use it. Six files of Class B now also carry the
  label `width`, which the lists of the experiments already had. Writing the index again (`python reproduce.py instances --run`)
  therefore no longer changes it, and `python reproduce.py version` still reports no changed file afterwards.
- `python reproduce.py instances` compares the index with the lists of the experiments, and `tests/test_all.py` has a test for it.

### Version 1.0.3

No recorded result of version 1.0.2 has changed; `table2_audit.csv` has three new columns. The changes are:

- **BFBC-S, tangent test** (`solvers/class_a_solver.py`): after the sufficient test of Lemma 4 (Online Resource 1), the program now
  applies the exact test, which compares the lowered variance with the smallest variance that a distribution on the integers with
  that mean can have. A node counts as a node without a tangent point only if no point of the node keeps both lowered targets
  attainable (safety margin 1e-6). On the instances of the paper, the first test already succeeds at every node, so results, nodes
  and bounds are the same as before (compared on 90 instances).
- **Assumption 2 is an input requirement.** The header of `solvers/class_a_solver.py` lists which violations the program detects.
  `Prob.certified` says whether it could certify before the search that every decision is allowed, and `solve()` returns this as
  `assumption2`. `python reproduce.py instances` shows that it is certified on all 614 instances of Class A with S < 1 that the
  paper uses. Without the certificate, a forbidden decision is detected only if the search evaluates it.
- **`table2`**: the audit counts allowed decisions and states the tolerances of its linear programs, the residual of the returned
  multipliers, and how much a slack of the size of the tolerance lowers the smallest bound. It is a numerical cross-check, not a
  certificate.
- **`controls`**: the simpler bound for BFBC-S differs from the bound of the paper in three respects at once, so the comparison
  shows the gain of the complete bound, not of the interpolation alone. The results are unchanged.
- `python reproduce.py check` has one more line, and `tests/test_all.py` one more test (the exact tangent test against a grid
  search on 1,500 random nodes, and the certificate against complete enumeration).

### Version 1.0.2

No recorded result of version 1.0.1 has changed. The changes are:

- **BFBC-S** (`solvers/class_a_solver.py`): a node at which no tangent point keeps both lowered targets attainable now keeps a valid
  bound and is split, as the paper states; before, the program stopped there. Inputs that the program recognizes as outside the domain
  of the method are rejected with a message that names the reason (version 1.0.3 says which ones). `python reproduce.py check` shows both on a small example, and `tests/test_all.py` compares 160 small
  problems with complete enumeration. On all instances of the paper, the results, nodes and bounds are the same as before.
- **`table2`** also prints an audit of its numbers: both bounds, the search interval of the reference, the smallest bound over all
  optimal dual solutions, and ties.
- **`detection`** and **`solver_effects`** count the flagged results among the optimal decisions as well, state their thresholds, and
  compare the three pairs with the same product instance by instance.
- New commands: **`slope`** (the slope of Theorem 1, predicted and measured), **`paired`** (BFBC and Gurobi instance by instance) and
  **`controls`** (simpler bounds in the same search tree, Gurobi with one thread, and the inequalities of Basciftci et al.).
- **`controls`** in short: with a simpler bound in the same search, BFBC-S needs 15 to 233 times as many nodes; without the multiplied
  constraints, BFBC is close to complete enumeration, which is faster with 8 facilities and solves no instance with 20; with one thread,
  Gurobi solves 14 of 16 instances, all more slowly than BFBC. Its 240 runs were made one at a time on the laptop of Section 8.
- **`limits`**: its eight runs on the difficult instances of Section 4.5 were made several at a time (two solved). The paper now reports
  the single runs of `controls` (four solved, with the same numbers of nodes on the two solved in both series).

## 8. Machine of the Recorded Results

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

## Licence and Citation

MIT License, see the file `LICENSE`. HiGHS (MIT License), NumPy, SciPy and Matplotlib (BSD-type licences) and Gurobi (commercial) are
not part of this package. Citation data are in `CITATION.cff`. Questions: hoangnam@hcmus.edu.vn
