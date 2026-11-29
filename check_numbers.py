#!/usr/bin/env python3
"""Recompute every number reported in
"Sequential Second-Price Auctions with Long-Lived Buyers and a Short-Lived Fringe".

Written independently of the code that produced the paper's tables.
Requires numpy and scipy.  Run:  python3 check_numbers.py
Takes a few minutes.  Prints computed vs. reported values and a PASS/FAIL per item.
The best-response grid check in Section 4.4 is NOT reproduced here.
"""
import warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
FAILS = []

def check(label, got, want, tol=5.1e-5):
    got = np.atleast_1d(np.asarray(got, float)); want = np.atleast_1d(np.asarray(want, float))
    ok = bool(np.all(np.abs(got - want) <= tol))
    if not ok: FAILS.append(label)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}\n        computed {np.round(got, 5)}\n        reported {want}")

# ---------- two-auction game: uniform values, K=2, n1=2, delta=0.9 ----------
d, K, n1 = 0.9, 2, 2
L = lambda v: v - d * v**(n1 + 1) / (K - 1 + n1)
U = lambda v: v - d * v**(n1 + 1) / (K + n1)
B_LO = 1e-3

def inverse_solution(w, n2):
    """Inverse bid v(b) for public bound w, from the terminal point (U(w), w) down.
    Second state accumulates int m^4 v'(m) dm, used for the top-type payoff T_2."""
    def rhs(b, s):
        v = s[0]
        dv = n2 * v * (U(v) - b) / ((K - 1) * b * (b - L(v)))
        return [dv, b**4 * dv]
    return solve_ivp(rhs, [U(w), B_LO], [w, 0.0], method="Radau",
                     rtol=1e-9, atol=1e-12, dense_output=True)

def bid(sol, v, w):
    return brentq(lambda b: sol.sol(b)[0] - v, B_LO, U(w), xtol=1e-13)

print("== Table 1 ==")
table1 = {0.30: [0.2919, 0.2929, 0.2934, 0.2937, 0.2939],
          0.60: [0.5352, 0.5423, 0.5466, 0.5496, 0.5514],
          0.90: [0.6813, 0.6981, 0.7135, 0.7269, 0.7360],
          0.99: [0.6989, 0.7451, 0.7560, 0.7636, 0.7717]}
sols = {n2: inverse_solution(1.0, n2) for n2 in (1, 3, 10)}
for v, want in table1.items():
    check(f"Table 1, v={v}", [L(v)] + [bid(sols[n], v, 1.0) for n in (1, 3, 10)] + [U(v)], want)
check("beta(1) = U(1)", U(1.0), 0.7750)

print("\n== Proposition 7 approximation (n2=3) ==")
lam0 = (K - 1) / (K - 1 + 3)
approx = lambda v: v - d * (lam0 * v**3 / 3 + (1 - lam0) * v**3 / 4)
check("low-type approximation at v=0.3, 0.6", [approx(0.3), approx(0.6)], [0.2934, 0.5474])

print("\n== Proposition 6: (U-beta)^2/(1-v) -> 2*kappa (n2=3) ==")
kappa = (K - 1) * U(1) * (U(1) - L(1)) / 3
for e in (1e-3, 1e-4, 1e-5):
    print(f"        1-v={e:g}: ratio {(U(1-e) - bid(sols[3], 1-e, 1.0))**2 / e:.5f}   limit {2*kappa:.5f}")

print("\n== Simulation, n2=3 (4,000,000 draws) ==")
rng = np.random.default_rng(20261129); N = 4_000_000
va, vb = rng.random(N), rng.random(N)
Z = rng.random((N, 3)).max(1); Y1 = rng.random((N, 2)).max(1)
v1, v2 = np.maximum(va, vb), np.minimum(va, vb)
bs = np.linspace(B_LO, U(1), 20001)
beta = interp1d(sols[3].sol(bs)[0], bs, bounds_error=False, fill_value=(0.0, U(1)))
eq = Z < beta(v1)                                   # equilibrium: top long-lived buyer wins
pl = Z <= v1 - d * (v1**3 - v2**3) / 3              # planner's cutoff
tr = Z < v1                                         # long-lived buyers bid their values
S = lambda win: np.where(win, v1 + d * np.maximum(v2, Y1), Z + d * np.maximum(v1, Y1)).mean()
Se, Sp, St = S(eq), S(pl), S(tr)
check("share of draws where allocations differ", (eq != pl).mean(), 0.040, tol=6e-4)
check("surplus shortfall vs planner (%)", 100 * (Sp - Se) / Sp, 0.11, tol=6e-3)
check("share of planner's gain achieved", (Se - St) / (Sp - St), 0.89, tol=6e-3)

# ---------- three auctions: (n3,n2,n1)=(3,3,2) ----------
print("\n== Table 2 and T_2 slopes ==")
n3 = 3
V2 = lambda v: d * v**3 / 3 + (v - d * v**3 / 3)**4 / 4

def T2(w):
    s = inverse_solution(w, 3)
    I = -s.y[1, -1]                                 # int_0^{U(w)} m^4 dv(m)
    Uw = U(w)
    return w * Uw**3 - 0.75 * Uw**4 - 0.25 * I / w + d * (1 - Uw**3) * w**3 / 4

grid = np.concatenate([np.linspace(0.02, 0.95, 94), np.linspace(0.955, 1.0, 10)])
Tg = np.array([T2(w) for w in grid])
Ts = CubicSpline(np.r_[0.0, grid], np.r_[0.0, Tg])
check("T_2 difference quotient near v=0.2 and v=1",
      [(Ts(0.21) - Ts(0.19)) / 0.02, (Ts(1.0) - Ts(0.995)) / 0.005], [0.03, 0.77], tol=6e-3)

L3 = lambda v: v - d * V2(v)
U3 = lambda v: v - d * float(Ts(min(v, 1.0)))
s3 = solve_ivp(lambda b, s: [n3 * s[0] * (U3(s[0]) - b) / (b * (b - L3(s[0])))],
               [U3(1.0), 0.05], [1.0], method="LSODA", rtol=1e-8, atol=1e-11, dense_output=True)
table3 = {0.30: [0.0099, 0.0076, 0.2911, 0.2926, 0.2932],
          0.60: [0.0853, 0.0667, 0.5232, 0.5348, 0.5400],
          0.90: [0.2726, 0.2195, 0.6547, 0.6822, 0.7025],
          1.00: [0.3600, 0.2919, 0.6760, 0.7373, 0.7373]}
for v, want in table3.items():
    b3 = U3(1.0) if v == 1.0 else brentq(lambda b: s3.sol(b)[0] - v, 0.05, U3(1.0), xtol=1e-13)
    check(f"Table 2, v={v}", [V2(v), float(Ts(v)), L3(v), b3, U3(v)], want)

# ---------- appendix: single-buyer benchmark ----------
print("\n== Appendix examples ==")
def path(ns, delta, v):
    """ns in chronological order; returns bids in chronological order and V_T."""
    V, bids = 0.0, []
    for n in ns[::-1]:
        b = v - delta * V; bids.append(b); V = delta * V + b**(n + 1) / (n + 1)
    return bids[::-1], V
b, V3 = path([10, 5, 2], 0.3, 0.9)
check("Example 1 bids and V_3", b + [V3], [0.8621, 0.8271, 0.9, 0.0557])
check("Table 3 stationary",   path([4] * 6, 0.95, 0.8)[0],            [0.6376, 0.6528, 0.6726, 0.6993, 0.7377, 0.8])
check("Table 3 intensifying", path([2, 3, 4, 6, 8, 10], 0.95, 0.8)[0], [0.6554, 0.7120, 0.7571, 0.7799, 0.7926, 0.8])
check("Table 3 spike",        path([4, 4, 4, 25, 4, 4], 0.95, 0.8)[0], [0.6555, 0.6762, 0.7044, 0.6993, 0.7377, 0.8])

print("\n" + ("ALL CHECKS PASSED" if not FAILS else f"FAILED: {FAILS}"))
