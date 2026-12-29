"""Class C (network hardening): a second application of the method for one shared distribution.

A distribution feeder is hit by a storm. Before the storm, lines can be hardened and distributed generators (DG) placed:
  y = (hardening of the candidate lines, DG at the candidate nodes), binary.
A scenario n is a set of at most K lines that fail together. Its cost h_n(y) is the priority-weighted load that is shed: the
lines that work split the feeder into islands, the island of the substation is fully served, and every other island serves
its loads in the order of their weights from the capacity of the DG placed in it.
The probabilities p of the scenarios are ambiguous. Only the failure probability of every line l is known to lie in
  [(1 - eps) q_l(y), (1 + eps) q_l(y)],   q_l(y) = q_l (1 - S y_l)  for a candidate line,  q_l(y) = q_l  otherwise,
so hardening a line lowers its failure probability by the factor 1 - S. The model follows the decision-dependent ambiguity
set of Li, Lei, Sun, Hu and Hou (IEEE Trans. Smart Grid 15, 2024), in which hardening shifts the bounds on the failure
probability of a line; the single period, the island model of load shedding and the prices of the investments (instead of
budgets) are simplifications made here.

  min_y  f'y + max { sum_n p_n h_n(y) : p in P(y) }
The conditions are stored as  R p <= u0 + U y, each divided by its base value q_l, as in class_b_model.

Hardening(data, S, eps, K)  .F(y) cost of a decision;  .h(y) scenario costs and their gradients;  .V(y) worst case
FEEDER_LINES, FEEDER_LOAD   the 33-node test feeder of Baran and Wu (1989): 32 branches, 5 tie lines, loads in kW"""

import itertools

import numpy as np
import scipy.sparse as sp

import class_b_model as bm

# the 33-node feeder of Baran and Wu (1989); node 1 is the substation; the last five lines are the tie lines
FEEDER_LINES = np.array(
    [(k, k + 1) for k in range(1, 18)]
    + [(2, 19), (19, 20), (20, 21), (21, 22), (3, 23), (23, 24), (24, 25), (6, 26)]
    + [(k, k + 1) for k in range(26, 33)]
    + [(8, 21), (9, 15), (12, 22), (18, 33), (25, 29)]
)
FEEDER_LOAD = np.array(
    [0, 100, 90, 120, 60, 60, 200, 200, 60, 60, 45, 60, 60, 120, 60, 60, 60, 90, 90, 90, 90, 90, 90, 420, 420]
    + [60, 60, 60, 120, 200, 150, 210, 60],
    float,
)


def _islands(nodes, lines, out):
    """node sets that are cut off from node 0 when the lines in `out` fail"""
    parent = list(range(nodes))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for k, (a, b) in enumerate(lines):
        if k not in out:
            parent[find(a)] = find(b)
    groups = {}
    for v in range(nodes):
        groups.setdefault(find(v), []).append(v)
    return [tuple(g) for r, g in groups.items() if r != find(0)]


class Hardening:
    def __init__(s, data, S, eps=0.3, K=2):
        lines = data["lines"].astype(int) - 1
        load, weight = data["load"], data["weight"]
        L, nodes = len(lines), len(load)
        s.hard = data["harden"].astype(int)
        s.dg = data["dg_node"].astype(int) - 1
        s.G = data["dg_capacity"]
        s.Ih, s.Ig = len(s.hard), len(s.dg)
        s.I = s.Ih + s.Ig
        s.f = np.r_[data["harden_cost"], data["dg_cost"]]
        q = s.q = data["failure_probability"]
        s.eps, s.K = eps, K
        # scenarios: all sets of at most K failed lines
        s.sets = [c for k in range(K + 1) for c in itertools.combinations(range(L), k)]
        s.N = len(s.sets)
        s.out = np.zeros((L, s.N))
        for n, c in enumerate(s.sets):
            s.out[list(c), n] = 1.0
        # islands: every scenario is a list of islands; equal islands of different scenarios are stored once
        ids, rows, cols = {}, [], []
        for n, c in enumerate(s.sets):
            for isl in _islands(nodes, lines, set(c)):
                rows.append(n)
                cols.append(ids.setdefault(isl, len(ids)))
        s.islands = list(ids)
        E = len(s.islands)
        s.member = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), (s.N, E))  # scenario x island
        width = max((len(i) for i in s.islands), default=0) + 1
        s.cum = np.full((E, width), 1e18)  # cumulative load in the order of the weights; a last entry of weight 0
        s.wgt = np.zeros((E, width))
        s.tail = np.zeros((E, width))  # cost of the loads that come later in the order
        s.inc = np.zeros((E, s.Ig))  # capacity of the candidate generators inside the island
        for e, isl in enumerate(s.islands):
            o = sorted(isl, key=lambda v: (-weight[v], v))
            d, w = load[o], weight[o]
            k = len(o)
            s.cum[e, :k] = np.cumsum(d)
            s.wgt[e, :k] = w
            s.tail[e, :k] = np.cumsum((w * d)[::-1])[::-1] - w * d
            for j, v in enumerate(s.dg):
                if v in isl:
                    s.inc[e, j] = s.G[j]
        s.pieces = s.wgt * s.cum + s.tail  # cost of island e with capacity c: max over k of pieces[e,k] - wgt[e,k] c
        s.pieces[:, -1] = 0.0
        s.pieces[s.wgt == 0] = 0.0
        # conditions R p <= u0 + U y
        Rm = s.out / q[:, None]
        s.R = np.vstack([Rm, -Rm])
        s.u0 = np.r_[np.full(L, 1 + eps), np.full(L, -(1 - eps))]
        s.U = np.zeros((2 * L, s.I))
        for k, l in enumerate(s.hard):
            s.U[l, k] = -(1 + eps) * S
            s.U[L + l, k] = (1 - eps) * S
        s.lam = np.abs(s.U)  # weights for branching, as in class_b_model
        s.cache = {}

    def h(s, y):
        """h_n(y) and a gradient of an active piece, shape (N),(N,I)"""
        cap = s.inc @ np.asarray(y, float)[s.Ih :]
        k = (s.cum > cap[:, None] + 1e-9).argmax(1)
        e = np.arange(len(k))
        slope = -s.wgt[e, k]
        cost = s.pieces[e, k] + slope * cap
        g = np.zeros((s.N, s.I))
        g[:, s.Ih :] = s.member @ (slope[:, None] * s.inc)
        return s.member @ cost, g

    V = bm.Shared.V
    F = bm.Shared.F
