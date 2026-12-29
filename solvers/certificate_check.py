#!/usr/bin/env python3
"""certificate_check.py -- independent check of a solution of the shared-distribution facility location model.

Usage: python certificate_check.py CERTIFICATE.json [more files]

Needs only the Python standard library. It uses no optimisation solver, shares no code with the solver that wrote the
certificate, and does every step in exact integer arithmetic (the numbers in the file are taken exactly as stored).

THE MODEL. Decision y in {0,1}^I (open facilities). Scenario n has demand xi[j][n] at site j and an unknown probability pi_n.
  cost(y) = sum_i f_i y_i + max over pi of sum_n pi_n h_n(y),
  h_n(y)  = sum_j [ cheapest way to serve xi[j][n] from open facilities (cost c[j][i], at most C_i each, p per unserved unit) - r*xi[j][n] ],
  pi >= 0, sum pi = 1, and for every site j, with t_j(y) = 1 + sum_i lam[j][i] y_i:
     (1-em) mb_j t_j(y)      <=  sum_n pi_n xi[j][n]    <=  (1+em) mb_j t_j(y)
     sl * 2 mb_j^2 t_j(y)    <=  sum_n pi_n xi[j][n]^2  <=  su * 2 mb_j^2 t_j(y)

WHAT IS PROVED, using only elementary facts:
 Upper bound. For any multipliers L >= 0 and th = max_n (h_n(y*) - L.moments_n), weak duality gives cost(y*) <= U.
 Lower bound. The certificate lists boxes of decisions. The checker verifies that they cover all 2^I decisions. For each box it
   builds a distribution pi(y) that is affine in y and verifies that it is a feasible distribution for EVERY y in the box. The worst
   case is at least the cost under pi(y), and h_n(y) >= sum_j [lam*xi - sum_i C_i (lam-c_ji)^+ y_i] - r*xi for any price lam <= p.
   This gives a quadratic function of y, which is bounded below over the box term by term.
 The multipliers in the file are only hints. Wrong hints can make the proved bound weaker, never invalid."""

import json, sys, time
from fractions import Fraction

K = 100
ONE = 1 << K
B = 70
W1 = 1 << B  # data are integers times 2^-K, probabilities integers times 2^-B


class Reject(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Reject(msg)


def ex(x):
    q = Fraction(float.fromhex(x) if isinstance(x, str) else x) * ONE
    need(q.denominator == 1, "a data value has too many digits")
    return q.numerator


def hint(x, scale):
    return int(Fraction(x) * scale) if x > 0 else 0


def check(path, verbose=True):
    t0 = time.time()
    d = json.load(open(path))
    s = d["instance"]
    I, J, N = s["I"], s["J"], s["N"]
    f = [ex(v) for v in s["f"]]
    C = [ex(v) for v in s["C"]]
    c = [[ex(v) for v in q] for q in s["c"]]
    lam = [[ex(v) for v in q] for q in s["lam"]]
    mb = [ex(v) for v in s["mb"]]
    p, r, em, sl, su = (ex(s[k]) for k in ("p", "r", "em", "sl", "su"))
    xi = s["xi"]
    need(len(f) == len(C) == I and len(c) == len(lam) == len(mb) == len(xi) == J, "wrong dimensions")
    need(
        all(len(q) == I for q in c + lam)
        and all(len(q) == N and all(type(v) is int and v >= 0 for v in q) for q in xi),
        "wrong dimensions or demands",
    )
    need(
        min(C) >= 0 and min(min(q) for q in c) >= 0 and p > max(max(q) for q in c),
        "costs or capacities outside the model",
    )
    price = [c[j] + [p] for j in range(J)]  # admissible prices lam, all <= p
    drop = [[[C[i] * max(v - c[j][i], 0) for i in range(I)] for v in price[j]] for j in range(J)]  # scale 2K
    # ---- moment rows: sum_n pi_n*psi[k][n] <= b_k*(1+lam_j y); b in scale 4K, lam_j in scale K -> right-hand sides in scale 5K
    rows = []
    for j in range(J):
        x = xi[j]
        x2 = [v * v for v in x]
        m1 = mb[j] << K
        m2 = 2 * mb[j] * mb[j]
        rows += [
            (x, (ONE + em) * m1 << K, j),
            ([-v for v in x], -(ONE - em) * m1 << K, j),
            (x2, su * m2 << K, j),
            ([-v for v in x2], -sl * m2 << K, j),
        ]
    rhs = [(bk << K, [bk * v for v in lam[j]]) for _, bk, j in rows]
    S5 = 5 * K
    # ---------------------------------------------------------------- upper bound at y*
    y = d["y"]
    need(len(y) == I and all(v in (0, 1) for v in y), "y* is not a decision")
    h = []
    order = [sorted((i for i in range(I) if y[i]), key=lambda i: c[j][i]) for j in range(J)]
    for n in range(N):
        t = 0
        for j in range(J):  # an explicit feasible service plan
            left = xi[j][n] << K
            t -= r * left
            for i in order[j]:
                q = min(left, C[i])
                t += c[j][i] * q
                left -= q
            t += p * left
        h.append(t)  # scale 2K
    L = [hint(v, ONE) for v in d["L"]]
    need(len(L) == len(rows), "wrong number of multipliers")
    th = max(
        (h[n] << 4 * K) - sum((l * q[0][n] for l, q in zip(L, rows) if l)) * (1 << 5 * K) for n in range(N)
    )  # scale 6K
    U = (
        sum(f[i] for i in range(I) if y[i]) * (1 << 5 * K)
        + th
        + sum(l * (b0 + sum(bi[i] for i in range(I) if y[i])) for l, (b0, bi) in zip(L, rhs) if l)
    )  # scale 6K
    # ---------------------------------------------------------------- the boxes cover all decisions
    boxes = [(tuple(q["lo"]), tuple(q["hi"])) for q in d["boxes"]]
    for lo, hi in boxes:
        need(
            len(lo) == len(hi) == I and all(a in (0, 1) and b in (0, 1) and a <= b for a, b in zip(lo, hi)),
            "a box is malformed",
        )
    need(sum(2 ** sum(b - a for a, b in zip(*q)) for q in boxes) == 2**I, "the boxes do not cover all decisions")
    for a in range(len(boxes)):
        for b in range(a):
            need(
                any(boxes[a][1][i] < boxes[b][0][i] or boxes[b][1][i] < boxes[a][0][i] for i in range(I)),
                "two boxes overlap",
            )
    # ---------------------------------------------------------------- lower bound on every box
    cutc = {}

    def cut(q):
        """row q=(scenario, price index per site): h_n(y) >= a - sum_i g_i y_i ; scale 2K"""
        if q not in cutc:
            n, pr = q
            pr = [int(v, 36) for v in pr]
            need(len(pr) == J and 0 <= n < N and all(v <= I for v in pr), "a cut is malformed")
            g = [0] * I
            a = 0
            for j, v in enumerate(pr):
                a += (price[j][v] - r) * xi[j][n]
                dj = drop[j][v]
                for i in range(I):
                    g[i] += dj[i]
            cutc[q] = (a << K, g)
        return cutc[q]

    def reduce(rule, lo, hi):
        """rule: list (feature,cut,weight). feature 0: 1, i+1: y_i, I+i+1: 1-y_i. Fixed facilities turn features into 1 or 0"""
        o = {}
        for ft, q, w in rule:
            if w <= 0:
                continue
            if ft:
                i = (ft - 1) % I
                one = ft <= I
                if lo[i] == hi[i]:
                    if (lo[i] == 1) != one:
                        continue
                    ft = 0
            o[ft, q] = o.get((ft, q), 0) + w
        return o

    def normalise(o, lo, hi, spare):
        """make the total probability exactly 1 for every y in the box, changing the weights slightly"""
        free = [i for i in range(I) if lo[i] < hi[i]]

        def sums():
            a = {}
            for (ft, q), w in o.items():
                a[ft] = a.get(ft, 0) + w
            return a

        a = sums()
        tot = a.get(0, 0) + sum(max(a.get(i + 1, 0), a.get(I + i + 1, 0)) for i in free)
        need(tot > 0, "an empty rule")
        if tot > W1:
            for k in o:
                o[k] = o[k] * W1 // tot
            a = sums()
        for i in free:
            e = a.get(i + 1, 0) - a.get(I + i + 1, 0)
            if e:
                k = (i + 1 if e < 0 else I + i + 1, spare)
                o[k] = o.get(k, 0) + abs(e)
        a = sums()
        e = W1 - a.get(0, 0) - sum(a.get(i + 1, 0) for i in free)
        need(e >= 0, "rounding failed")
        o[0, spare] = o.get((0, spare), 0) + e
        a = sums()
        need(
            all(a.get(i + 1, 0) == a.get(I + i + 1, 0) for i in free)
            and a.get(0, 0) + sum(a.get(i + 1, 0) for i in free) == W1,
            "probabilities do not add up to 1",
        )
        return o, free

    def margins(o, free, lo):
        """smallest slack of every moment condition over the box, exactly; scale 5K+B"""
        by = {}
        for (ft, q), w in o.items():
            z = by.setdefault(ft, {})
            z[q[0]] = z.get(q[0], 0) + w
        out = []
        for (psi, _, _), (b0, bi) in zip(rows, rhs):
            m = {ft: sum(w * psi[n] for n, w in z.items()) for ft, z in by.items()}
            const = ((b0 + sum(bi[i] for i in range(I) if lo[i] == 1 and i not in free)) << B) - (
                (m.get(0, 0) + sum(m.get(I + i + 1, 0) for i in free)) << S5
            )
            out.append(
                const + sum(min(0, (bi[i] << B) - ((m.get(i + 1, 0) - m.get(I + i + 1, 0)) << S5)) for i in free)
            )
        return out

    CUT = [(q[0], q[1]) for q in d["cuts"]]
    inner = [(ft, CUT[q], hint(w, W1)) for ft, q, w in d["interior"]]
    proofs = [
        None if q is None else dict(rule=[(ft, CUT[k], hint(w, W1)) for ft, k, w in q["rule"]], mc=q["mc"])
        for q in d["proofs"]
    ]
    worst = None
    mixmax = 0
    scale = 2 * K + 2 * B
    for (lo, hi), bx in zip(boxes, d["boxes"]):
        pf = proofs[bx["proof"]]
        spare = inner[0][1]
        o, free = normalise(reduce(pf["rule"], lo, hi), lo, hi, spare)
        fs = set(free)
        mg = margins(o, fs, lo)
        mix = 0
        if min(mg) < 0:  # repair: mix with a distribution that satisfies all conditions strictly
            z, _ = normalise(reduce(inner, lo, hi), lo, hi, spare)
            mz = margins(z, fs, lo)
            for a, b in zip(mg, mz):
                if a < 0:
                    need(b > 0, "the repair distribution has no slack")
                    mix = max(mix, -(a * W1 // (b - a)))
            need(
                0 <= mix <= W1 and all((W1 - mix) * a + mix * b >= 0 for a, b in zip(mg, mz)),
                "a distribution violates a moment condition",
            )
            mixmax = max(mixmax, mix)
            o = {k: w * (W1 - mix) for k, w in o.items()}
            for k, w in z.items():
                o[k] = o.get(k, 0) + w * mix
        else:
            o = {k: w * W1 for k, w in o.items()}
        # quadratic function q0 + sum q1_i y_i + sum q2_ik y_i y_k  (scale 2K+2B), valid lower bound of cost(y) for y in the box
        q0 = 0
        q1 = [f[i] << (K + 2 * B) for i in range(I)]
        q2 = {}
        for (ft, q), w in o.items():
            a, g = cut(q)
            if ft == 0 or ft > I:
                q0 += w * a
                for i in range(I):
                    q1[i] -= w * g[i]
            if ft:
                i = (ft - 1) % I
                sg = w if ft <= I else -w
                q1[i] += sg * (a - g[i])
                for k in range(I):
                    if k != i and g[k]:
                        e = (i, k) if i < k else (k, i)
                        q2[e] = q2.get(e, 0) - sg * g[k]
        H = 1 << scale
        mc = {(a, b): v for a, b, *v in pf["mc"]}
        for (i, k), v in q2.items():
            if lo[i] == hi[i]:
                q1[k] += v * lo[i]
                continue
            if lo[k] == hi[k]:
                q1[i] += v * lo[k]
                continue
            l1, l2, l3 = (hint(z, H) for z in mc.get((i, k), (0.0, 0.0, 0.0)))
            # y_i*y_k <= y_i, <= y_k and >= y_i+y_k-1, multiplied by l1,l2,l3 >= 0
            q1[i] += l3 - l1
            q1[k] += l3 - l2
            q0 += min(0, v + l1 + l2 - l3) - l3
        lbx = q0 + sum(min(q1[i] * lo[i], q1[i] * hi[i]) for i in range(I))
        worst = lbx if worst is None else min(worst, lbx)
    LBf = Fraction(worst, 1 << scale)
    Uf = Fraction(U, 1 << 6 * K)
    gap = (Uf - LBf) / abs(Uf) if Uf else Uf - LBf
    if verbose:
        print(
            "%s\n  decision     %s\n  cost of the decision is at most   %.6f\n  cost of every decision is at least %.6f\n  proved relative gap  %.2e   (%d boxes, largest repair share %.1e, %.1f s)"
            % (
                path,
                "".join(map(str, y)),
                float(Uf),
                float(LBf),
                float(gap),
                len(boxes),
                mixmax / W1,
                time.time() - t0,
            )
        )
    return dict(
        upper=float(Uf),
        lower=float(LBf),
        gap=float(gap),
        boxes=len(boxes),
        repair=mixmax / W1,
        seconds=time.time() - t0,
    )


if __name__ == "__main__":
    bad = 0
    for q in sys.argv[1:]:
        try:
            check(q)
        except Reject as e:
            bad = 1
            print(q, "\n  REJECTED:", e)
    sys.exit(bad)
