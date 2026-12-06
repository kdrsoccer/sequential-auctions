#!/usr/bin/env python3
"""Theorem "Two long-lived buyers, any horizon, winning bid only": numerical illustration with four auctions.

Uniform values, K = 2, (n4, n3, n2, n1) = (3, 3, 3, 2), delta = 0.9.

  1. T_2(w, pi) on a grid (the two-auction game of check_disclosure.py).
  2. The three-auction game in every state (w, pi): solve (16), compute T_3(w, pi) from the formula of
     part (ii), and check the properties in part (iii).  From the state (1, 0) the solution must reproduce
     the first bid of Section 5.
  3. The four-auction game from the state (1, 0), compared with the equilibrium in which the winner's
     type is also announced (Theorem 3, horizon_solver.py).
  4. Simulation of the four-auction equilibrium: every buyer follows the state-dependent strategies in all
     four auctions, with the public bound and the belief updated after each winning bid.  Simulated revenue
     is compared with the revenue identity, which holds only if every buyer is best-responding.

Requires numpy and scipy.  Run:  python3 check_horizon_k2.py     (about ten minutes on two cores)
"""
import warnings
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.optimize import brentq
import check_disclosure as cd
from horizon_solver import Game

warnings.filterwarnings("ignore")
d, n4, n3, n2, n1 = 0.9, 3, 3, 3, 2
_S = {}                                    # splines of T_2 and T_3, set in each worker


def _spline(wg, lg, Tg):
    return RectBivariateSpline(np.r_[0.0, wg], lg, np.vstack([np.zeros(len(lg)), Tg]), kx=3, ky=3)


def _init(key, wg, lg, Tg):
    cd.set_params(d, n3, n2, n1)
    _S[key] = _spline(wg, lg, Tg)


def s_of(S, v, b):
    """Probability that the rival is present which makes type v indifferent at bid b: S(v, 1 - s) = (v - b)/delta."""
    target = (v - b) / d
    f = lambda p: float(S(min(v, 1.0), p)[0, 0]) - target
    if f(1.0) <= 0: return 0.0
    if f(0.0) >= 0: return 1.0
    return 1.0 - brentq(f, 0.0, 1.0, xtol=1e-13)


def solve_level(S, n, w, pi, vmin=0.09):
    """Inverse bid of the game with one more auction than S describes, in state (w, pi), and its top-type payoff."""
    top = w - d * float(S(w, pi)[0, 0])
    if pi >= 1 - 1e-12:
        return None, d * float(S(w, 1.0)[0, 0]) + top**(n + 1) / (n + 1), top
    theta = lambda v: (1 - pi) * (v / w) / (pi + (1 - pi) * (v / w))

    def rhs(b, y):
        v = y[0]; s = s_of(S, v, b); th = theta(v)
        if s >= th: return [0.0]
        return [n * v / b * (1.0 / max(s, 1e-12) - 1.0 / th)]
    low = lambda b, y: y[0] - vmin
    low.terminal = True
    sol = solve_ivp(rhs, [top, 0.02 * top], [w], method="LSODA", rtol=1e-8, atol=1e-11, dense_output=True, events=low)
    be = sol.t[-1]; bs = np.linspace(be, top, 3001); ph = np.minimum(sol.sol(bs)[0], w)
    tail = (ph[0] / be) * be**(n + 2) / (n + 2)                        # inverse bid ~ linear below the solved range
    T = d * float(S(w, pi)[0, 0]) + pi * top**(n + 1) / (n + 1) + (1 - pi) / w * (np.trapezoid(bs**n * ph, bs) + tail)
    return (bs, ph), T, top


def _T2(a):
    return cd.solve_mix(*a)[1]


def _T3(a):
    return solve_level(_S["T2"], n3, *a)[1]


def _b3(a):
    """Three-auction strategy in state (w, pi): bids on a grid of values, inverse on a grid of bids, top bid,
    and the belief after a loss at each new bound."""
    w, pi, TG, UG, RG = a
    S2 = _S["T2"]
    (bs, ph), _, top = solve_level(S2, n3, w, pi)
    vb, bb = np.r_[0.0, ph], np.r_[0.0, bs]
    bid = lambda v: np.interp(v, vb, bb)
    P2 = np.array([1.0 - s_of(S2, r * w, float(bid(r * w))) for r in RG])
    return bid(w * (1 - TG**2)), np.interp(top * UG, bb, vb) / w, top, P2


def _b2(a):
    """Two-auction strategy in state (w, pi) on a grid of values."""
    w, pi, TG = a
    v = w * (1 - TG**2)
    if pi > 1 - 1e-9:
        return v - d * cd.c0(v)
    (bs, ph), _, u = cd.solve_mix(w, pi)
    return np.interp(v, np.r_[0.0, ph], np.r_[0.0, bs])


def simulate4(S2, S3, b4, p4, top4, wg, lg, T2g, seeds=4, N=1_500_000):
    TG, UG, RG = np.linspace(0, 1, 121), np.linspace(0, 1, 401), np.linspace(0.12, 1, 45)
    W3 = np.linspace(0.16, 1.0, 58)
    beta4 = lambda v: np.interp(v, np.r_[0.0, p4], np.r_[0.0, b4])
    omega4 = lambda z: np.where(z >= top4, 1.0, np.interp(z, np.r_[0.0, b4], np.r_[0.0, p4]))
    pi3 = np.array([0.0 if w >= 1 else 1.0 - s_of(S3, w, float(beta4(w))) for w in W3])     # belief after a loss at bound w
    with Pool(2, initializer=_init, initargs=("T2", wg, lg, T2g)) as p:
        out = p.map(_b3, [(w, pi, TG, UG, RG) for w, pi in zip(W3, pi3)])
        W2G, P2G = np.linspace(0.08, 1.0, 47), np.linspace(0, 1, 13)
        B2 = np.array(p.map(_b2, [(w, q, TG) for w in W2G for q in P2G])).reshape(len(W2G), len(P2G), len(TG))
    rgi = lambda grids, vals: RegularGridInterpolator(grids, vals, bounds_error=False, fill_value=None)
    B3 = rgi((W3, TG), np.array([o[0] for o in out])); PH3 = rgi((W3, UG), np.array([o[1] for o in out]))
    P2 = rgi((W3, RG), np.array([o[3] for o in out])); B2i = rgi((W2G, P2G, TG), B2)
    top3 = lambda w: np.interp(w, W3, [o[2] for o in out]); pi3f = lambda w: np.interp(w, W3, pi3)
    tt = lambda v, w: np.sqrt(1 - np.clip(v / w, 0, 1))
    cw = lambda w, G: np.clip(w, G[0], 1.0)

    def auction(bH, bL, vH, vL, Z):
        A = np.c_[bH, bL, Z]; o = np.argsort(A, 1); win = o[:, -1]; ar = np.arange(len(A))
        return win, np.maximum(A[ar, o[:, -2]], 0.0), A[ar, win], np.c_[vH, vL, Z][ar, win]

    c4, acc = 1 + d + d**2 + d**3, []
    for seed in range(seeds):
        rng = np.random.default_rng(400 + seed)
        V = np.sort(rng.random((N, 2)), 1); vl, vh = V[:, 0], V[:, 1]
        Z4, Z3, Z2, Z1 = (rng.random((N, n)) for n in (n4, n3, n2, n1))
        win, p_4, wb, x_4 = auction(beta4(vh), beta4(vl), vh, vl, Z4)
        hasH = win != 0; hasL = np.ones(N, bool)
        w = omega4(wb); pi = pi3f(cw(w, W3))
        b3 = lambda v: B3(np.c_[cw(w, W3), tt(v, w)])
        win, p_3, wb, x_3 = auction(np.where(hasH, b3(vh), -1.0), b3(vl), vh, vl, Z3)
        hasH &= win != 0; hasL &= win != 1
        t3 = top3(cw(w, W3)); low = wb < t3
        w2 = np.where(low, w * PH3(np.c_[cw(w, W3), np.clip(wb / t3, 0, 1)]), w)
        pi2 = np.where(low, P2(np.c_[cw(w, W3), np.clip(w2 / w, RG[0], 1.0)]), pi)
        b2 = lambda v: B2i(np.c_[cw(w2, W2G), np.clip(pi2, 0, 1), tt(v, w2)])
        win, p_2, wb, x_2 = auction(np.where(hasH, b2(vh), -1.0), np.where(hasL, b2(vl), -1.0), vh, vl, Z2)
        hasH &= win != 0; hasL &= win != 1
        _, p_1, _, x_1 = auction(np.where(hasH, vh, -1.0), np.where(hasL, vl, -1.0), vh, vl, Z1)
        R = p_4 + d * p_3 + d**2 * p_2 + d**3 * p_1; S = x_4 + d * x_3 + d**2 * x_2 + d**3 * x_1
        acc.append((R.mean(), S.mean(), R.var(), (2 * S).var()))
    a = np.array(acc); n = seeds * N
    print("\nfour-auction simulation, winning bid only:  Rev %.5f (s.e. %.5f)   2 Sur - c_4 %.5f (s.e. %.5f)   Sur %.5f"
          % (a[:, 0].mean(), np.sqrt(a[:, 2].mean() / n), 2 * a[:, 1].mean() - c4, np.sqrt(a[:, 3].mean() / n), a[:, 1].mean()))


if __name__ == "__main__":
    cd.set_params(d, n3, n2, n1)
    wg = np.concatenate([np.linspace(0.06, 0.9, 43), np.linspace(0.91, 1.0, 10)]); lg = np.linspace(0, 1, 21)
    with Pool(2, initializer=cd.set_params, initargs=(d, n3, n2, n1)) as p:
        T2g = np.array(p.map(_T2, [(w, l) for w in wg for l in lg])).reshape(len(wg), len(lg))
    S2 = _spline(wg, lg, T2g)
    print("T_2(1,0) = %.4f, T_2(1,1) = %.4f" % (T2g[-1, 0], T2g[-1, -1]))

    # three auctions from the initial state: must reproduce Section 5
    (bs, ph), T3_10, top3 = solve_level(S2, n3, 1.0, 0.0)
    print("three auctions from (1,0): first bid at v = 0.3, 0.6, 0.9, 1:",
          np.round([np.interp(v, ph, bs) for v in (0.3, 0.6, 0.9)] + [top3], 5), " (Section 5: 0.29264 0.53476 0.68230 0.7373)")

    # T_3 on a grid of states
    wg3 = np.concatenate([np.linspace(0.12, 0.9, 20), np.linspace(0.925, 1.0, 4)]); lg3 = np.linspace(0, 1, 11)
    with Pool(2, initializer=_init, initargs=("T2", wg, lg, T2g)) as p:
        T3g = np.array(p.map(_T3, [(w, l) for w in wg3 for l in lg3])).reshape(len(wg3), len(lg3))
    lam3 = lambda x: 1 - (1 - x**n3) * (1 - x**n2) * (1 - x**n1)
    slopes = np.diff(T3g, axis=0) / np.diff(wg3)[:, None]
    print("T_3 increasing in pi at every bound:", bool((np.diff(T3g, axis=1) > 0).all()),
          "| max over the grid of (slope in w) - lambda_3: %.3f (should be <= 0)" % (slopes - lam3(wg3[1:])[:, None]).max())
    V2 = lambda w: float(S2(w, 1.0)[0, 0]); V3 = lambda w: d * V2(w) + (w - d * V2(w))**(n3 + 1) / (n3 + 1)
    print("T_3(w,1) - V_3(w), max abs: %.1e" % max(abs(T3g[i, -1] - V3(w)) for i, w in enumerate(wg3)))
    print("T_3(1,0) = %.4f, T_3(1,1) = V_3(1) = %.4f" % (T3g[-1, 0], T3g[-1, -1]))
    lin = T3g[:, :1] * (1 - lg3) + T3g[:, -1:] * lg3
    print("max |T_3 - linear interpolation in pi| as a share of T_3(.,1) - T_3(.,0): %.4f" % (np.abs(T3g - lin) / (T3g[:, -1:] - T3g[:, :1])).max())

    # four auctions from the initial state
    S3 = _spline(wg3, lg3, T3g)
    (b4, p4), T4, top4 = solve_level(S3, n4, 1.0, 0.0, vmin=0.14)
    g = Game({4: n4, 3: n3, 2: n2, 1: n1}, d)
    print("\nfour auctions, first bid:   v     winning bid only    winner's type also announced")
    diffs = []
    for v in (0.3, 0.6, 0.9, 1.0):
        ours = top4 if v >= 1 else float(np.interp(v, p4, b4)); theirs = float(g.beta(4, 2, 1.0, v))
        print(f"                           {v:4}      {ours:.5f}             {theirs:.5f}")
    for v in np.linspace(0.2, 0.999, 300):
        diffs.append(abs(float(np.interp(v, p4, b4)) - float(g.beta(4, 2, 1.0, v))))
    print("max |difference| on [0.2, 1): %.2e" % max(diffs))
    L4 = lambda v: v - d * float(S3(v, 1.0)[0, 0]); U4 = lambda v: v - d * float(S3(v, 0.0)[0, 0])
    inside = all(L4(v) - 1e-6 <= np.interp(v, p4, b4) <= U4(v) + 1e-6 for v in np.linspace(0.2, 0.999, 300))
    print("solution inside the band [L_4, U_4] on [0.2, 1):", inside, "| strictly increasing:", bool((np.diff(p4) > 0).all()))
    simulate4(S2, S3, b4, p4, top4, wg, lg, T2g)
