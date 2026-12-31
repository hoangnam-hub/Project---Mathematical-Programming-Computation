# Where every main number comes from

Each command prints from the recorded data in seconds. With `--run` it computes the result again, with `--run --sample` a small part of it.
"M*" is the smallest bound for which the standard formulation is correct on an instance; it is known only after the instance is solved.

## Tables and figures

| Item of the paper | Command | Where to look |
|---|---|---|
| Figure 1 | `figure1` | the file `results/recorded/figure1.pdf`; the command draws it again into `results/drawn/`; the numbers of panel (a) are also printed by `example` |
| Table 1 (data of Classes A and B) | `instances` | first line: all 490 instance files are drawn again from their seeds |
| Table 2, all rows | `table2` | the table |
| Table 3, all rows | `table3` | first table, "Table 3 as it is printed in the paper" |
| Figure 2 | `figure2` | the file `results/recorded/figure2.pdf`; the command draws it again into `results/drawn/` |
| Table 4, all rows | `table4` | the table |
| Table 5, all rows | `table5` | first table, "Table 5 as it is printed in the paper" |

## Finding 1: bounds that are too small or too large change decisions, but this can be detected (Section 4.2)

| Statement in the paper | Command | Where to look |
|---|---|---|
| Example of the introduction: reported 2,353, true 17,205, optimal 20,082 | `example` | first, fourth and fifth line |
| Incorrect optimal value on all 480 instances, suboptimal set on 242; with the revenue outside the worst case on 14 | `table2` | row "All" |
| Median excess cost 3.6%, median error of the value 33% | `table2` | text below the table |
| The smallest bound that keeps an optimal dual solution lies between 146 and 1,173 | `table2` | row "All" |
| A second evaluation exposes 334 of 337 suboptimal results | `detection` | last line |
| Class C: smallest sufficient bounds 0.18 to 0.83; suboptimal decision on 22 (M = 0.2) and 6 (M = 0.5) of 30 | `hardening` | table |
| A valid but large bound: Gurobi with M = 10^4 reports a suboptimal decision as optimal in 54 of 80 runs | `solver_effects` | second table |
| A second evaluation exposes 315 of the 317 suboptimal results with a large bound (with the 334 of 337 above: 649 of 654, Section 1.3) | `solver_effects` | line "All pairs together" |
| The errors follow the product of M and the tolerance: 54 or 55 suboptimal decisions for three pairs with the product 0.1 | `solver_effects` | table "ordered by the product" |
| Leading term of the limit for the error of the value (Proposition 2), computed without the solver under test; no run of Gurobi, HiGHS or SCIP exceeds it | `table3` | table "Leading term of the limit"; "above the leading term: 0" |
| The other term, c tol: at most 0.7% of the optimal cost for the tolerance 1e-4, 0.07% for the smaller ones | `table3` | column "c tol" |
| The limit is sharp up to c tol for all pairs (Proposition 2 (iii), Lemma S1); Gurobi reaches the leading term on 32 of 80 instances (product 1), up to 0.001 percentage points | `table3` | line "The condition of Proposition 2 (iii)"; line "M=1e+05 tol=1e-05": "equal to it: 32" |
| The limit stays at 31.5% below the threshold and grows above it | `table3` | table "The same on both sides of the threshold" |
| With the bound proved in advance, or with IntegralityFocus = 1, no error | `solver_effects` | second table |
| M = 10^8 with Gurobi: 6 of 20 runs optimal | `table4` | row "M=10^8" |

## Finding 2: valid bounds are expensive, and theory predicts when (Section 4.3)

| Statement in the paper | Command | Where to look |
|---|---|---|
| Median root gap with M*: 3,540%, 11.5%, 54% (Classes A, B, C); ours 2.2%, 1.2%, 2.9% | `figure2` | first table, columns `gap_x1` and `ours` |
| Our relaxation is stronger on all 36 instances, even against M* | `figure2` | lines "our gap is smaller ... on" |
| The gap grows linearly in M | `figure2` | "linear growth in M": the ratio of increments is 10 |
| Without a bound the relaxation is unbounded on all 36 | `figure2` | "without a bound the relaxation is unbounded on" |
| Proved bounds are 44, 338 and 4 times as large as M* in the median; root gaps with them 214,400%, 7,030% and 274% | `figure2` | "proved bound / smallest correct bound"; first table, column `gap_proved` |
| Predicted threshold S = 6/13: root gap 33% at S = 0.4615, 568% at S = 0.4616 (M = 10^4) | `figure2` | second table |
| Nodes of HiGHS at these two values: 56 and 924 | `figure2` | third table |
| Gurobi's root gap after presolve and cuts, Class B: 0.6% with M*, 3,956% with the proved bound | `solver_effects` | last lines |
| Theorem 1 holds on 300 random nodes | `theorems` | last block |
| Proved bounds for Class B: 579 to 37,882; none on 6 of 40 instances | `proved_bound` | first line |
| Class C: proved bounds (Lemma S1) between 1.1 and 2.1 | `network`, `valid_bounds` | "bounds proved in advance"; last lines |
| With a proved bound, Gurobi solves the six instances of Class C with K = 2 at the root node | `network` | "at the root node with 529 scenarios" |
| 60 problems of Class B: root gap with a proved bound below 20% with a common distribution, above 400% without; bounds 638 and 209 | `width` | last two lines |
| Search effort on these problems (an observation, not a consequence of Theorem 1): Gurobi explores 45 nodes in the median with a common distribution and 773 without, BFBC 5 and 9 | `extra` | second block |

## Finding 3: the bound can be removed (Section 4.4)

| Statement in the paper | Command | Where to look |
|---|---|---|
| Class A: 17 to 41 nodes; Gurobi 511 = 2^9 - 1 with M = 10^6, with indicator constraints, and with the products as they are | `table4` | line "BFBC-S"; column "nodes" |
| Class A, 8 facilities: every correct version of Gurobi takes at least 20 times as long | `table4`, `extra` | line "Smallest ratio of times" (revenue inside the worst case, 21.2); third block (outside, 20.3) |
| Class A, 12 facilities: Gurobi 78 to 260 seconds, BFBC-S at most two | `extra` | third block |
| Class A, 15 facilities: BFBC-S solves six instances in 0.65 to 1.72 seconds; none of 48 runs of Gurobi finishes within 300 seconds | `extra` | third block |
| Class A: all 40 instances with 12 to 40 facilities in at most 105 seconds; with 20 facilities complete enumeration takes 42 to 45 seconds, BFBC-S 1 to 14 | `larger` | table; line "Complete enumeration" |
| Class B: median of 8 nodes, Gurobi 148 to 7,296 | `table5`, `proved_bound` | "median nodes" |
| Class B: the products without a bound give 511 and 8,191 nodes, the complete tree, on all 20 instances with 8 and 12 facilities | `table5` | "complete tree" |
| Class B: Gurobi with a bound proved in advance | `proved_bound` | first lines |
| Class C with 32 lines | `table5`, `network` | rows "C, K=2" and "C, K=3"; first table of `network` |
| Benchmark data of the OR-Library: Gurobi solves five of six instances within 1,800 seconds, BFBC none | `benchmark` | first table |
| Class B: BFBC faster than Gurobi with a proved bound on 32 of 34 instances; Class C and benchmark: slower on 17 of 18 | `benchmark` | last table |
| Class B with sets of different width: BFBC faster on 59 of 60 problems, median ratio 3.2 without and 2.3 with a common distribution | `extra` | second block |
| Mean times 15 and 40 seconds, or 43 seconds with the time to compute the bound; for the benchmark data the bound takes 36 to 218 seconds | `extra` | first block |
| Root gaps of the standard formulation with the proved bounds on these 52 instances | `scale_free` | table |
| Shares of the time of BFBC: 91% linear programs, 2% separation, 5% rule tests on Class B; the other classes in Online Resource 1 | `scale_free` | last lines |
| Larger instances: 12 to 50 facilities, up to 2,000 scenarios | `larger` | table |

## Reliability (Section 4.5)

| Statement in the paper | Command | Where to look |
|---|---|---|
| Agreement with enumeration on 907 of 910 instances; three not finished | `enumeration`, `hardening` | table |
| Seven certificates verified in integer arithmetic, relative gap at most 4.4e-7 | `certificates` | list |
| None of 366 altered certificates accepted with a false bound | `certificates` | last lines |
| Theorems 2 to 4 and Lemma 3 on 750 random problems, Proposition 2 on 1,300 decisions of 300 problems, and an example in which two pairs with the same product allow different errors | `theorems` | first blocks; last block |
