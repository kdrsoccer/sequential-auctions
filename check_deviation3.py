#!/usr/bin/env python3
"""Best-response test for the three-auction equilibrium (Theorem 2), uniform values, K = 2.
This is the grid check described at the end of Section 4.4.

For a buyer of value v, computes the payoff of every first-auction bid on a grid when he
re-optimizes in every continuation game (two-auction games with any public bound, including
bounds below his value), and compares the best bid with beta_3(v).  Then repeats the test for
the highest type against rivals who use the solution of the same differential equation through
the midpoint of the band at v = 1, which should be rejected.

Usage: python3 check_deviation3.py [set]     set in {0,...,4}; no argument runs all five.
Exits with status 1 if the gain from the best deviation exceeds 5e-5 in any set, or if the
midpoint solution is not rejected in the first set.
"""
import sys, numpy as np
from horizon_solver import Game

SETS = [({3: 3, 2: 3, 1: 2}, 0.9), ({3: 6, 2: 2, 1: 4}, 0.8), ({3: 2, 2: 2, 1: 2}, 0.95),
        ({3: 1, 2: 5, 1: 1}, 1.0), ({3: 1, 2: 5, 1: 1}, 0.9)]
K, NM, NB, TOL = 2, 1500, 1201, 5e-5
bgrid = np.linspace(0, 1, NB)


def run(n, d, power=False):
    g = Game(n, d, N=81)
    g.Tf(2, K)                       # builds and stores the inverse bids of every two-auction game on g.w

    def V(t, v):                     # single-buyer value with t auctions left
        x = 0.0
        for r in range(1, t + 1):
            b = v - d * x; x = d * x + b ** (n[r] + 1) / (n[r] + 1)
        return x

    def cells(r, b0, w):
        """The rival's bid distribution: cell midpoints m, weights q, and the inverse bid on the cell edges."""
        lo = r.t[-1]
        edges = np.r_[0.0, np.linspace(lo, b0, NM)]
        phi = np.r_[0.0, r.sol(edges[1:])[0]] if len(r.t) > 1 else edges * w / b0
        phi = np.minimum(np.maximum.accumulate(phi), w); phi[-1] = w
        return 0.5 * (edges[1:] + edges[:-1]), np.diff(phi) / w, edges, phi

    def win_term(v, m, q, nt):
        A = lambda x: v * x ** nt - nt * x ** (nt + 1) / (nt + 1)          # int_0^x (v - z) dG(z)
        c0 = q * ((v - m) * m ** nt - A(m))
        idx = np.searchsorted(m, bgrid, side='left')
        return np.r_[0.0, np.cumsum(c0)][idx] + np.r_[0.0, np.cumsum(q)][idx] * A(bgrid)

    def stage(v, t, r, b0, w, W_rival_gone, Wnext):
        """Payoff of every bid on bgrid in the state (t, 2, w)."""
        nt = n[t]
        m, q, edges, phi = cells(r, b0, w)
        P = win_term(v, m, q, nt)
        c1 = q * m ** nt                                                   # the rival wins
        idx = np.searchsorted(m, bgrid, side='right')
        P += d * W_rival_gone * (c1.sum() - np.r_[0.0, np.cumsum(c1)][idx])
        z = np.linspace(0, 1, 4001)                                        # the fringe wins
        Qz = np.where(z <= b0, np.interp(z, edges, phi) / w, 1.0)
        om = np.where(z <= b0, np.interp(z, edges, phi), w)
        f = nt * z ** (nt - 1) * Qz * Wnext(om)
        cum = np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(z))]
        return P + d * (cum[-1] - np.interp(bgrid, z, cum))

    def last(v, om):                 # last auction, two buyers, public bound om
        n1 = n[1]; x = np.minimum(v, om)
        return (v ** (n1 + 1) - x ** (n1 + 1)) / (n1 + 1) + x ** (n1 + 2) / ((n1 + 2) * np.maximum(om, 1e-12))

    def W2f(v):
        W2 = np.array([stage(v, 2, *g.sol[(2, K)][i], w, V(1, v), lambda om: last(v, om)).max()
                       for i, w in enumerate(g.w)])
        return lambda om: np.interp(om, np.r_[0, g.w], np.r_[V(2, v), W2])

    print(f"(n3, n2, n1) = {tuple(n.values())}, delta = {d}")
    r3, b3 = g.solve(3, K, 1.0)
    worst = 0.0
    for v in (0.5, 0.8, 0.95, 1.0):
        P3 = stage(v, 3, r3, b3, 1.0, V(2, v), W2f(v))
        beq = float(g.beta(3, K, 1.0, v)) if v < 1 else b3
        Peq = np.interp(beq, bgrid, P3); gain = P3.max() - Peq; worst = max(worst, gain)
        print(f"  v = {v}: beta_3 = {beq:.4f}  best bid on the grid = {bgrid[P3.argmax()]:.4f}  "
              f"payoff = {Peq:.5f}  gain from the best deviation = {gain:.1e}")
    print(f"  largest gain: {worst:.1e}")
    gain_mid = None
    if power:
        mid = 0.5 * (float(g.L(3, K)(1.0)) + float(g.U(3, K)(1.0)))
        rm, bm = g.solve(3, K, 1.0, b0=mid)
        P3 = stage(1.0, 3, rm, bm, 1.0, V(2, 1.0), W2f(1.0))
        gain_mid = P3.max() - np.interp(mid, bgrid, P3)
        print(f"  midpoint solution (top bid {mid:.4f}): the highest type gains {gain_mid:.1e} by bidding {bgrid[P3.argmax()]:.4f}")
    return worst, gain_mid


if __name__ == "__main__":
    which = [int(sys.argv[1])] if len(sys.argv) > 1 else range(len(SETS))
    ok = True
    for i in which:
        worst, gain_mid = run(*SETS[i], power=(i == 0))
        ok &= worst <= TOL
        if gain_mid is not None: ok &= gain_mid > 10 * TOL
    print("OK" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)
