#!/usr/bin/env python3
"""Deviation test for the four-auction equilibrium (Theorem 3), uniform values, K = 2.
For a buyer of value v, computes the payoff of every first-auction bid on a grid when he
re-optimizes in every continuation state (three-auction and two-auction games with any
public bound, including bounds below his value), and compares the best bid with beta_4(v).
Usage: python3 check_deviation4.py [set]   set in {0,1,2}
"""
import sys, numpy as np
from horizon_solver import Game
SETS = [({4:3,3:3,2:3,1:2},0.9), ({4:2,3:6,2:2,1:4},0.8), ({4:1,3:1,2:5,1:1},1.0)]
n, d = SETS[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
g = Game(n, d, N=81); K = 2
for t in (2, 3): g.Tf(t, K)          # builds and stores the inverse bids for every bound on g.w
NM, NB = 1500, 1201
bgrid = np.linspace(0, 1, NB)

def V(t, v):                           # single-buyer value
    x = 0.0
    for r in range(1, t+1):
        b = v - d*x; x = d*x + b**(n[r]+1)/(n[r]+1)
    return x

def cells(r, b0, w):
    """Rival's bid distribution in Q-measure: midpoints m, weights q, and phi on a fine grid."""
    lo = r.t[-1]
    edges = np.r_[0.0, np.linspace(lo, b0, NM)]
    phi = np.r_[0.0, r.sol(edges[1:])[0]] if len(r.t) > 1 else edges*w/b0
    phi = np.minimum(np.maximum.accumulate(phi), w); phi[-1] = w
    return 0.5*(edges[1:]+edges[:-1]), np.diff(phi)/w, edges, phi

def win_term(v, m, q, nt):
    """sum_i q_i 1{m_i<b} [(v-m_i)G(m_i) + int_{m_i}^b (v-z)dG(z)] for every b on bgrid."""
    A = lambda x: v*x**nt - nt*x**(nt+1)/(nt+1)            # int_0^x (v-z)dG(z)
    c0 = q*((v-m)*m**nt - A(m))
    idx = np.searchsorted(m, bgrid, side='left')            # number of cells with m_i < b
    S0 = np.r_[0.0, np.cumsum(c0)][idx]; Sq = np.r_[0.0, np.cumsum(q)][idx]
    return S0 + Sq*A(bgrid)

def stage(v, t, r, b0, w, Wlow_rival_gone, Wnext):
    """Payoff of each bid b in state (t,2,w); Wnext(bound) = continuation payoff with the rival present."""
    nt = n[t]
    m, q, edges, phi = cells(r, b0, w)
    P = win_term(v, m, q, nt)
    # rival wins: m > max(b,z)
    c1 = q*m**nt
    idx = np.searchsorted(m, bgrid, side='right')
    P += d*Wlow_rival_gone*(c1.sum() - np.r_[0.0, np.cumsum(c1)][idx])
    # fringe wins with z > max(b, m): density g(z) * Q(z) * Wnext(omega(z))
    z = np.linspace(0, 1, 4001)
    Qz = np.where(z <= b0, np.interp(z, edges, phi)/w, 1.0)
    om = np.where(z <= b0, np.interp(z, edges, phi), w)
    f = nt*z**(nt-1)*Qz*Wnext(om)
    cum = np.r_[0.0, np.cumsum(0.5*(f[1:]+f[:-1])*np.diff(z))]
    P += d*(cum[-1] - np.interp(bgrid, z, cum))
    return P

def last(v, om):                       # t=1, k=2, bound om: (Phi_1(v) - Phi_1(min(v,om))) + rival-below part
    n1 = n[1]; x = np.minimum(v, om)
    return (v**(n1+1) - x**(n1+1))/(n1+1) + x**(n1+2)/((n1+2)*np.maximum(om, 1e-12))

print(f"n={list(n.values())} delta={d}")
worst = 0.0
for v in (0.5, 0.8, 0.95, 1.0):
    W2 = np.array([stage(v, 2, *g.sol[(2,K)][i], w, V(1, v), lambda om: last(v, om)).max() for i, w in enumerate(g.w)])
    W2f = lambda om: np.interp(om, np.r_[0, g.w], np.r_[V(2, v), W2])
    W3 = np.array([stage(v, 3, *g.sol[(3,K)][i], w, V(2, v), W2f).max() for i, w in enumerate(g.w)])
    W3f = lambda om: np.interp(om, np.r_[0, g.w], np.r_[V(3, v), W3])
    r4, b4 = g.solve(4, K, 1.0)
    P4 = stage(v, 4, r4, b4, 1.0, V(3, v), W3f)
    beq = float(g.beta(4, K, 1.0, v)) if v < 1 else b4
    Peq = np.interp(beq, bgrid, P4)
    gain = P4.max() - Peq; worst = max(worst, gain)
    extra = f"  [W2(1;1)={W2[-1]:.4f} vs T={float(g.Tf(2,K)(1.0)):.4f}; W3(1;1)={W3[-1]:.4f} vs T={float(g.Tf(3,K)(1.0)):.4f}]" if v == 1.0 else ""
    print(f"v={v}: beta_4={beq:.4f}  best bid on grid={bgrid[P4.argmax()]:.4f}  payoff={Peq:.5f}  gain from best deviation={gain:.1e}{extra}")
# power of the test: rivals use the solution of the same equation through the midpoint of the band at v=1
mid = 0.5*(float(g.L(4,K)(1.0)) + float(g.U(4,K)(1.0)))
r4, b4 = g.solve(4, K, 1.0, b0=mid)
v = 1.0
W2 = np.array([stage(v, 2, *g.sol[(2,K)][i], w, V(1, v), lambda om: last(v, om)).max() for i, w in enumerate(g.w)])
W2f = lambda om: np.interp(om, np.r_[0, g.w], np.r_[V(2, v), W2])
W3 = np.array([stage(v, 3, *g.sol[(3,K)][i], w, V(2, v), W2f).max() for i, w in enumerate(g.w)])
W3f = lambda om: np.interp(om, np.r_[0, g.w], np.r_[V(3, v), W3])
P4 = stage(v, 4, r4, b4, 1.0, V(3, v), W3f)
print(f"midpoint solution (top bid {mid:.4f}): top type gains {P4.max() - np.interp(mid, bgrid, P4):.1e} by bidding {bgrid[P4.argmax()]:.4f}")
print(f"largest gain: {worst:.1e}")
