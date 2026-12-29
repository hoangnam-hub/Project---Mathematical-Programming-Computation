"""The standard formulation of Class A with a fixed bound of 100 on every dual variable, evaluated exactly by enumeration of all
decisions.

For a decision y and a site j the worst case is  min over d in [lo,hi] and g of  d*mu + g*S + max_k (t_k - d*x_k - g*x_k^2),
where d is the difference of the two multipliers of the mean condition. Without bounds this is exact. Bounds of 100 mean
d in [-100, 100]. With the revenue taken out of the worst case, d is shifted by r = 150, so that the same bounds mean
d in [-250, -50] in the original form."""

import ctypes

import numpy as np

import class_a_model as kt
from compile_c import shared_library

P = ctypes.POINTER(ctypes.c_double)
L = shared_library("class_a_bounded_dual")
q = lambda a: a.ctypes.data_as(P)


def worst(x, T, mu, S, lo, hi):
    """worst case at given moments with the mean multiplier in [lo,hi]; returns value and both multipliers"""
    T = np.ascontiguousarray(T, float)
    n = mu.size
    K = len(x)
    V = np.empty(n)
    D = np.empty(n)
    G = np.empty(n)
    m = np.ascontiguousarray(mu.ravel())
    s = np.ascontiguousarray(S.ravel())
    L.run(
        ctypes.c_long(n),
        K,
        q(x),
        q(T.reshape(n, K)),
        q(m),
        q(s),
        ctypes.c_double(lo),
        ctypes.c_double(hi),
        q(V),
        q(D),
        q(G),
    )
    return V.reshape(mu.shape), D.reshape(mu.shape), G.reshape(mu.shape)


def tables(a, M=100.0):
    """for all allowed decisions Y: true cost, cost with bounds M (revenue inside, outside), and the multipliers"""
    I = a["nI"]
    Y = kt.all_binary(I)
    mu, S2, sg = kt.moments(a, Y)
    ok = kt.nonempty_mask(a, mu, S2).all(1)
    Y, mu, S2, sg = Y[ok], mu[ok], S2[ok], sg[ok]
    T = kt.service_cost(a, Y) - a["r"] * a["d"]
    f = Y @ a["f"]
    W, D, G = worst(a["d"], T, mu, S2, -1e5, 1e5)
    In = worst(a["d"], T, mu, S2, -M, M)[0]
    Out = worst(a["d"], T, mu, S2, -M - a["r"], M - a["r"])[0]
    return a, Y, mu, sg, f + W.sum(1), f + In.sum(1), f + Out.sum(1), D, G
