#!/usr/bin/env python3
"""The inverse bid across bounds (the bound lemma of Section 4.4), uniform values, K = 2.

For the two-auction continuation games with public bounds w < w' on a grid, computes the ratio
(phi(b, w') - phi(b, w)) / (w' - w) at every bid b that both games reach, where phi(., w) is the
inverse of the equilibrium bid of the game with bound w.  The paper reports its range over the
five parameter sets of check_deviation3.py.

Usage: python3 check_lip.py
Exits with status 1 if the ratio leaves [0, 1] by more than 1e-6 in any set.
"""
import sys, numpy as np
from horizon_solver import Game
from check_deviation3 import SETS

lo_all, hi_all = np.inf, -np.inf
for n, d in SETS:
    g = Game(n, d, N=81); g.Tf(2, 2); sols = g.sol[(2, 2)]
    lo, hi = np.inf, -np.inf
    for i in range(len(g.w) - 1):
        (r0, b0), (r1, b1) = sols[i], sols[i + 1]
        if len(r0.t) < 2 or len(r1.t) < 2: continue          # band numerically degenerate
        a, b = max(r0.t[-1], r1.t[-1]), min(b0, b1)
        if b <= a: continue
        bs = np.linspace(a, b, 400)
        q = (r1.sol(bs)[0] - r0.sol(bs)[0]) / (g.w[i + 1] - g.w[i])
        lo, hi = min(lo, q.min()), max(hi, q.max())
    print(f"(n3, n2, n1) = {tuple(n.values())}, delta = {d}: ratio between {lo:.1e} and {hi:.4f}")
    lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
print(f"over all sets: between {lo_all:.1e} and {hi_all:.4f}")
ok = lo_all >= -1e-6 and hi_all <= 1 + 1e-6
print("OK" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
