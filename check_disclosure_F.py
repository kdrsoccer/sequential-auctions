#!/usr/bin/env python3
"""Section 5 with a non-uniform distribution: F(v) = (v + v^2)/2, density (1 + 2v)/2 on [0, 1].

K = 2, (n3, n2, n1) = (3, 3, 2), delta = 0.9.  Computes the top-type payoff T(w, pi) of the game with an
uncertain number of rivals, checks Lemma "Beliefs, bids and payoffs" on a grid, and compares the first bid of
the three-auction game under the two disclosure rules.  The rule with the winner's type announced is checked
against horizon_solver.py.

Requires numpy and scipy.  Run:  python3 check_disclosure_F.py     (about five minutes on two cores)
"""
import warnings
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from horizon_solver import Game

warnings.filterwarnings("ignore")
d, n3, n2, n1 = 0.9, 3, 3, 2
F = lambda v: (v + v * v) / 2
f = lambda v: (1 + 2 * v) / 2
_x = np.linspace(0, 1, 200001)
_Phi = cumulative_trapezoid(F(_x)**n1, _x, initial=0)
_I2 = cumulative_trapezoid(F(_x)**(n1 + 1), _x, initial=0)
_G2 = cumulative_trapezoid(F(_x)**n2, _x, initial=0)
Phi1 = lambda v: np.interp(v, _x, _Phi)                    # C_F^(1)
C2 = lambda v: np.interp(v, _x, _I2) / F(v)                # C_F^(2)
L = lambda v: v - d * Phi1(v)


def theta(v, w, pi):
    return (1 - pi) * F(v) / (pi * F(w) + (1 - pi) * F(v))


def Uhat(v, w, pi):
    th = theta(v, w, pi)
    return v - d * ((1 - th) * Phi1(v) + th * C2(v))


def solve_mix(w, pi, blo_frac=0.02):
    u = float(Uhat(w, w, pi))
    if pi > 1 - 1e-12:
        return None, d * float(Phi1(w)) + float(np.interp(u, _x, _G2)), u
    blo = blo_frac * u

    def rhs(b, s):
        v = s[0]
        return [F(v) / f(v) * n2 * f(b) / F(b) * max(Uhat(v, w, pi) - b, 0.0) / (theta(v, w, pi) * max(b - L(v), 1e-300))]
    sol = solve_ivp(rhs, [u, blo], [w], method="Radau", rtol=1e-9, atol=1e-12, dense_output=True)
    bs = np.linspace(blo, u, 4001); ph = sol.sol(bs)[0]
    m0 = np.linspace(0, blo, 400)                              # inverse bid ~ linear below blo
    integ = np.trapezoid(F(bs)**n2 * F(ph), bs) + np.trapezoid(F(m0)**n2 * F(m0 * ph[0] / blo), m0)
    T = d * (pi * float(Phi1(w)) + (1 - pi) * float(C2(w))) + pi * float(np.interp(u, _x, _G2)) + (1 - pi) / F(w) * integ
    return (bs, ph), T, u


def _T(a):
    return solve_mix(*a)[1]


if __name__ == "__main__":
    wg = np.concatenate([np.linspace(0.1, 0.9, 33), np.linspace(0.91, 1.0, 10)])
    lg = np.r_[np.linspace(0, 0.84, 13), 1.0]            # the band is very thin, and the solve slow, for beliefs just below one
    with Pool(2) as p:
        Tg = np.array(p.map(_T, [(w, l) for w in wg for l in lg])).reshape(len(wg), len(lg))
    lin = Tg[:, :1] * (1 - lg) + Tg[:, -1:] * lg
    print("T(1,0) = %.4f   T(1,1) = %.4f" % (Tg[-1, 0], Tg[-1, -1]))
    print("T increasing in pi on the whole grid:", bool((np.diff(Tg, axis=1) > 0).all()))
    print("max |T - linear interpolation in pi| as a share of T(.,1)-T(.,0): %.4f" % (np.abs(Tg - lin) / (Tg[:, -1:] - Tg[:, :1])).max())
    # Lemma (ii): lower bound on the increments, and (i): bids fall with the belief
    worst = np.inf
    for i, w in enumerate(wg):
        for j in range(len(lg) - 2):
            lb = (lg[j + 1] - lg[j]) * d * (1 - F(Uhat(w, w, lg[j]))**n2) * float(Phi1(w) - C2(w))
            worst = min(worst, (Tg[i, j + 1] - Tg[i, j]) / lb)
    print("min ratio of T increment to the lemma's lower bound (>= 1): %.3f" % worst)
    vs = np.linspace(0.1, 1, 91); prev = None; ok = True
    for pi in (0, 0.25, 0.5, 0.75, 0.85):
        (bs, ph), _, _ = solve_mix(1.0, pi); b = np.interp(vs, ph, bs)
        ok &= prev is None or bool((b < prev + 1e-9).all()); prev = b
    print("bids decreasing in pi at w = 1:", ok)

    Tsp = RectBivariateSpline(np.r_[0.0, wg], lg, np.vstack([np.zeros(len(lg)), Tg]), kx=3, ky=3)
    T = lambda w, l: float(Tsp(min(w, 1.0), l)[0, 0])
    L3 = lambda v: v - d * T(v, 1.0); U3 = lambda v: v - d * T(v, 0.0)

    def Lam(v, b):
        h = lambda l: v - d * T(v, l) - b
        if h(0.0) <= 0: return 0.0
        if h(1.0) >= 0: return 1.0
        return brentq(h, 0.0, 1.0, xtol=1e-14)
    top, blo = U3(1.0), 0.1
    pre = lambda b, v: F(v) / f(v) * n3 * f(b) / F(b)
    sBT = solve_ivp(lambda b, s: [pre(b, s[0]) * max(U3(s[0]) - b, 0) / max(b - L3(s[0]), 1e-300)], [top, blo], [1.0],
                    method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
    sB = solve_ivp(lambda b, s: [pre(b, s[0]) * (lambda l: l / (1 - l))(min(Lam(s[0], b), 1 - 1e-10))], [top, blo], [1.0],
                   method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
    bid = lambda sol, v: top if v >= 1 else brentq(lambda b: sol.sol(b)[0] - v, blo, top, xtol=1e-13)
    g = Game({3: n3, 2: n2, 1: n1}, d, F=F, f=f)
    print("\n   v     both announced   (horizon_solver)   winning bid only   belief pi")
    for v in (0.3, 0.6, 0.9, 0.99):
        print(f"  {v:4}     {bid(sBT, v):.5f}        {float(g.beta(3, 2, 1.0, v)):.5f}          {bid(sB, v):.5f}        {Lam(v, bid(sB, v)):.4f}")
    print("top bid %.4f;  max |difference between the two rules| on [0.15, 1): %.2e"
          % (top, max(abs(bid(sB, v) - bid(sBT, v)) for v in np.linspace(0.15, 0.999, 300))))
