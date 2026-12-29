"""Instance files: reading, and drawing from a random seed.

The files in instances/ are the reference: every experiment reads them. They were drawn by the functions draw_... below,
and "python reproduce.py instances" draws them again and compares. All numbers are stored so that they are read back
exactly. The strength S of the decision effect, the unit penalty p, the width of the ambiguity set and, for Class C, the
largest number K of lines that fail together are not part of a file:
they are parameters of an experiment (see experiments/lists.py)."""

import json
import os

import numpy as np

import binary_uncertainty as bu
import class_a_model as am
import class_b_model as bm
import class_c_model as cm

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "instances")


# ------------------------------------------------------------------------------------------- file names
def path_a(I, J, seed):
    return os.path.join("class_a", "A_I%02d_J%03d_seed%03d.json" % (I, J, seed))


def path_b(I, J, N, seed):
    return os.path.join("class_b", "B_I%02d_J%02d_N%04d_seed%03d.json" % (I, J, N, seed))


def path_c(Ih, Ig, seed):
    return os.path.join("class_c", "C_H%02d_G%02d_seed%03d.json" % (Ih, Ig, seed))


def path_benchmark(number, N, seed):
    return os.path.join("or_library", "OR_cap%d_N%04d_seed%d.json" % (number, N, seed))


def path_binary(kind, a, b, k, seed):
    return os.path.join("binary_uncertainty", "U_%s_%d_%d_%d_seed%d.json" % (kind, a, b, k, seed))


# ------------------------------------------------------------------------------------------- drawing
def draw_a(I, J, seed):
    g = np.random.default_rng(seed)
    return dict(
        facilities=g.uniform(0.0, 100.0, size=(I, 2)),
        sites=g.uniform(0.0, 100.0, size=(J, 2)),
        fixed_cost=g.uniform(5000.0, 10000.0, size=I),
        capacity=g.uniform(10.0, 20.0, size=I),
        base_demand=g.uniform(20.0, 40.0, size=J),
    )


def draw_b(I, J, N, seed):
    g = np.random.default_rng(seed)
    d = dict(facilities=g.uniform(0, 100, (I, 2)), sites=g.uniform(0, 100, (J, 2)))
    d["fixed_cost"] = g.uniform(5000, 10000, I) * J / (2 * I)
    d["capacity"] = g.uniform(10, 20, I)
    mb = d["base_demand"] = g.uniform(20, 40, J)
    d["scenarios"] = np.clip(np.round(np.abs(g.normal(1.2 * mb[:, None], mb[:, None], (J, N)))), 1, 100)
    return d


def read_or_library(number):
    """one file of the OR-Library: capacities, fixed costs, demands, and the cost of serving site j completely from facility i"""
    with open(os.path.join(ROOT, "or_library", "cap%d.txt" % number)) as f:
        v = np.array(f.read().split(), float)
    I, J = int(v[0]), int(v[1])
    first, rest = v[2 : 2 + 2 * I].reshape(I, 2), v[2 + 2 * I :].reshape(J, I + 1)
    return first[:, 0], first[:, 1], rest[:, 0], rest[:, 1:]


def draw_benchmark(number, N, seed):
    """Class B with the costs, capacities and demands of the OR-Library; demand and money in units of 100, so unit costs are unchanged.
    Half of the variance of the demand is common to all sites. Files with the same facilities get the same scenarios."""
    capacity, fixed, demand, cost = read_or_library(number)
    I, J = len(capacity), len(demand)
    g = np.random.default_rng([seed, I, N])
    common, local = g.normal(size=N), g.normal(size=(J, N))
    base = demand / 100.0
    factor = np.clip(np.abs(1.2 + np.sqrt(0.5) * common + np.sqrt(0.5) * local), 0.05, 4.0)
    return dict(
        unit_cost=cost / demand[:, None],
        fixed_cost=fixed / 100.0,
        capacity=capacity / 100.0,
        base_demand=base,
        scenarios=np.round(base[:, None] * factor, 4),
    )


def draw_c(Ih, Ig, seed):
    """network hardening on the radial 33-node feeder (tie lines open): Ih candidate lines, Ig candidate nodes for generators"""
    g = np.random.default_rng([seed, Ih, Ig])
    lines, load = cm.FEEDER_LINES[:32], cm.FEEDER_LOAD
    nodes = len(load)
    weight = g.uniform(1.0, 5.0, nodes)
    weight[g.choice(np.arange(1, nodes), 3, replace=False)] = 50.0  # three critical loads
    weight[0] = 0.0
    return dict(
        lines=lines,
        load=load,
        weight=weight,
        failure_probability=g.uniform(0.01, 0.05, len(lines)),
        harden=np.sort(g.choice(len(lines), Ih, replace=False)),
        harden_cost=g.uniform(20.0, 200.0, Ih),
        dg_node=np.sort(g.choice(np.arange(2, nodes + 1), Ig, replace=False)),
        dg_capacity=np.full(Ig, 300.0),
        dg_cost=g.uniform(20.0, 200.0, Ig),
    )


def draw_binary(kind, a, b, k, seed):
    """two-stage robust problems with binary uncertainty; M bounds every multiplier (the unit cost of unmet demand)"""
    g = np.random.default_rng(1000 * seed + a * 37 + b * 7 + k)
    if kind == "facility":
        P, M = bu.facility(g, a, b, k), 300.0
    elif kind == "network":
        P, M = bu.network(g, a, b, k), 200.0
    else:
        P, M = bu.random_problem(g, b, a, 2 * a, k), 20.0
    return dict(W=P.W.toarray(), h0=P.h0, H=P.H, d0=P.d0, D=P.D, A=P.A, beta=P.beta, M=np.array([M]))


# ------------------------------------------------------------------------------------------- files
def _pack(v):
    v = np.asarray(v, float)
    if v.ndim == 2 and v.size > 200 and np.count_nonzero(v) < 0.4 * v.size:  # sparse matrix: shape, rows, columns, values
        i, j = np.nonzero(v)
        return dict(shape=list(v.shape), row=i.tolist(), col=j.tolist(), val=_pack(v[i, j]))
    if (v == np.round(v)).all() and np.abs(v).max(initial=0) < 1e9:
        return v.astype(int).tolist()
    return v.tolist()


def _unpack(v):
    if isinstance(v, dict):
        m = np.zeros(v["shape"])
        m[v["row"], v["col"]] = v["val"]
        return m
    return np.array(v, float)


def text(data):
    """one line per item, numbers with all digits"""
    rows = ["%s: %s" % (json.dumps(k), json.dumps(_pack(v), separators=(",", ":"))) for k, v in data.items()]
    return "{\n" + ",\n".join(rows) + "\n}\n"


def read(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        raise SystemExit("Instance file not found: %s\nDraw it with experiments/instance_files.py." % full)
    with open(full) as f:
        return {k: _unpack(v) for k, v in json.load(f).items()}


# ------------------------------------------------------------------------------------------- instances for the solvers
def class_a(I, seed, S, p=225.0):
    """Class A with J = 2 I sites; S is the strength of the effect on the mean and on the variance"""
    return am.build_instance(read(path_a(I, 2 * I, seed)), S, S, p)


def class_b(I, J, N, seed, S, em=0.1, sl=0.8, su=1.2):
    return bm.Shared(read(path_b(I, J, N, seed)), S, em, sl, su)


def benchmark(number, N, seed, S, r):
    """Class B on data of the OR-Library; r is the sale price"""
    return bm.Shared(read(path_benchmark(number, N, seed)), S, r=r)


def class_c(Ih, Ig, K, seed, S, eps=0.3):
    """Class C: Ih candidate lines, Ig candidate nodes, scenarios with at most K failed lines; S is the effect of hardening"""
    return cm.Hardening(read(path_c(Ih, Ig, seed)), S, eps, K)


def binary(kind, a, b, k, seed):
    d = read(path_binary(kind, a, b, k, seed))
    return bu.Prob(d["W"], d["h0"], d["H"], d["d0"], d["D"], d["A"], d["beta"], kind), float(d["M"][0])
