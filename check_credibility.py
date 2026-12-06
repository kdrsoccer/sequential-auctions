#!/usr/bin/env python3
"""Appendix "Commitment and announcing nothing": recompute every number reported there.

Two long-lived buyers, uniform values, three auctions.

  1. Deviation check.  Buyers trust the announcement and play the continuation equilibrium of the
     announced state.  The seller, who has seen every bid, may send any message that no remaining
     buyer can refute.  Gain from the best such message, under both disclosure rules.
  2. No announcement.  Fixed point of the two differential equations of Proposition
     "Nothing announced", and best-response tests in both auctions (the buyer re-optimizes his
     second bid under the beliefs his first-auction deviation induces).  A second test simulates
     the game directly and uses none of the paper's formulas.
  3. Revenue and surplus under the three rules, with common random numbers.

Requires numpy and scipy, and check_disclosure.py in the same directory.
Run:  python3 check_credibility.py        (about five minutes on two cores)
"""
import contextlib
import io
import os
import sys
import warnings
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator, interp1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_disclosure as c  # noqa: E402

warnings.filterwarnings("ignore")
if not hasattr(np, "trapezoid"):            # numpy older than 2.0
    np.trapezoid = np.trapz
PARAMS = ((0.9, 3, 3, 2), (0.9, 1, 1, 1), (1.0, 2, 2, 2))      # (delta, n3, n2, n1)


def first_bids(params):
    """First bids under both disclosure rules, from check_disclosure.py (its printout is suppressed)."""
    c.set_params(*params)
    with Pool(2, initializer=c.set_params, initargs=params) as pool, contextlib.redirect_stdout(io.StringIO()):
        return c.first_bids(pool)


def tables(params, B3):
    """First bids, their inverses, and second-auction bids beta(v; w, pi) under both rules."""
    d = params[0]
    c.set_params(*params)
    (b3BT, omBT), (b3B, omB), piB = c._maps(B3)
    WG, TG = np.linspace(0.08, 1.0, 93), np.linspace(0, 1, 161)
    b_alone = lambda v: v - d * c.c0(v)                          # the single-buyer bid

    def table(pi_of_w):
        M = np.zeros((len(WG), len(TG)))
        for i, w in enumerate(WG):
            (bs, ph), _, u = c.solve_mix(w, pi_of_w(w))
            M[i] = interp1d(np.r_[0.0, ph], np.r_[0.0, bs], bounds_error=False, fill_value=(0.0, u))(w * (1 - TG**2))
        I = RegularGridInterpolator((WG, TG), M, bounds_error=False, fill_value=None)

        def f(v, w):
            w = np.broadcast_to(w, np.shape(v)).astype(float)
            s = np.clip(v / np.maximum(w, 1e-12), 0, 1)
            return np.where(w < WG[0], b_alone(v), I(np.c_[np.clip(w, WG[0], 1.0), np.sqrt(1 - s)]))
        return f
    return b3BT, omBT, b3B, omB, table(lambda w: 0.0), table(piB), b_alone


# ---------- 1. deviation check ----------
def deviation(params, T, N=300_000, seed=0):
    d, n3, n2, n1 = params
    b3BT, omBT, b3B, omB, b2BT, b2B, b_alone = T
    G = lambda n, x: x**n
    Ez = lambda n, a, b: n / (n + 1) * (b**(n + 1) - a**(n + 1))                         # int_a^b z dG_n
    Et2 = lambda n, x: (n * (n - 1) * ((1 - x**n) / n - (1 - x**(n + 1)) / (n + 1))) if n > 1 else 0 * x
    Pm = lambda n, x: n * x**(n - 1) * (1 - x)                                           # P(second < x < highest)
    r0 = (n1 - 1) / (n1 + 1)                                                             # last auction, fringe only
    r1 = lambda v: Ez(n1, 0, v) + v * Pm(n1, v) + Et2(n1, v)                             # one buyer left
    r2 = lambda va, vb: vb * G(n1, vb) + Ez(n1, vb, va) + va * Pm(n1, va) + Et2(n1, va)  # both left
    # expected revenue from the second auction on: one buyer left who bids b; two left who bid ba >= bb
    Rs = lambda b, v: Ez(n2, 0, b) + d * G(n2, b) * r0 + b * Pm(n2, b) + Et2(n2, b) + d * (1 - G(n2, b)) * r1(v)
    Rp = lambda ba, bb, va, vb: (bb * G(n2, bb) + Ez(n2, bb, ba) + d * G(n2, ba) * r1(vb) + ba * Pm(n2, ba)
                                 + Et2(n2, ba) + d * (1 - G(n2, ba)) * r2(va, vb))
    rng = np.random.default_rng(seed)
    V = np.sort(rng.random((N, 2)), 1)
    vb, va = V[:, 0], V[:, 1]
    Z3 = np.sort(rng.random((N, n3)), 1)
    y1 = Z3[:, -1]
    y2 = Z3[:, -2] if n3 > 1 else np.zeros(N)
    S = np.linspace(0, 1, 21)                                    # announced bound = lowest + s (1 - lowest)
    out = {}
    # winning bid and winner's type announced
    A = b3BT(va) > y1                                            # a long-lived buyer won the first auction
    p3 = np.where(A, np.maximum(b3BT(vb), y1), np.maximum(b3BT(va), y2))
    w = np.maximum(omBT(y1), va)
    hon = np.where(A, Rs(b_alone(vb), vb), Rp(b2BT(va, w), b2BT(vb, w), va, vb))
    RA = np.array([Rs(b2BT(vb, vb + s * (1 - vb)), vb) for s in S])          # say "fringe won", bound s
    RB = np.array([Rp(b2BT(va, va + s * (1 - va)), b2BT(vb, va + s * (1 - va)), va, vb) for s in S])
    RBt = Rp(b_alone(va), b_alone(vb), va, vb)                               # say "a long-lived buyer won"
    tot = (p3 + d * hon).mean()
    best = np.where(A, np.maximum(hon, RA.max(0)), np.maximum.reduce([hon, RBt, RB.max(0)]))
    typeA = Rs(b2BT(vb, va), vb)
    out["BT"] = (100 * d * (best - hon).mean() / tot, 100 * (typeA > hon)[A].mean(), 100 * (RB[0] > hon)[~A].mean())
    # winning bid only
    A = b3B(va) > y1
    p3 = np.where(A, np.maximum(b3B(vb), y1), np.maximum(b3B(va), y2))
    w = np.where(A, va, np.maximum(omB(y1), va))
    lo = np.where(A, vb, va)
    R = lambda wp: np.where(A, Rs(b2B(vb, wp), vb), Rp(b2B(va, wp), b2B(vb, wp), va, vb))
    hon = R(w)
    RR = np.array([R(lo + s * (1 - lo)) for s in S])
    tot = (p3 + d * hon).mean()
    out["B"] = (100 * d * np.maximum(RR.max(0) - hon, 0).mean() / tot, 100 * d * (RR[-1] - hon).mean() / tot,
                100 * (RR.argmax(0) == len(S) - 1).mean())
    return out


# ---------- 2. no announcement ----------
def noann(params, b3_start, iters=60):
    """Fixed point (b3, beta) of Proposition "Nothing announced", uniform values, K = 2."""
    d, n3, n2, n1 = params
    c0 = lambda v: v**(n1 + 1) / (n1 + 1)
    c1 = lambda v: v**(n1 + 1) / (n1 + 2)
    vg = np.linspace(0, 1, 2001)
    cc = n2 / (n2 + 1)
    b3g = np.asarray(b3_start(vg), float)
    for it in range(iters):
        G3b = b3g**n3
        q_g = 1 - G3b
        cum = cumulative_trapezoid(G3b, vg, initial=0)
        a_g = cum[-1] - cum
        qf = lambda v: np.interp(v, vg, q_g)
        af = lambda v: np.interp(v, vg, a_g)
        top2 = 1 - d * c1(1.0)
        blo = 0.02 * top2

        def rhs(b, s):
            v = min(max(s[0], 1e-9), 1.0)
            q, a = qf(v), af(v)
            num = (a + q * v) * (v - b) - d * (a * c0(v) + q * v * c1(v))
            return [n2 * max(num, 0.0) / (b * q * max(b - v + d * c0(v), 1e-300))]
        s2 = solve_ivp(rhs, [top2, blo], [1.0], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
        bg2 = np.linspace(blo, top2, 4001)
        be_g = np.interp(vg, np.r_[0.0, s2.sol(bg2)[0]], np.r_[0.0, bg2])
        Wabs = vg * be_g**n2 - cc * be_g**(n2 + 1) + (1 - be_g**n2) * d * c0(vg)
        idx = np.arange(0, 2001, 5)
        vs, bs = vg[idx], be_g[idx]
        Wb = np.zeros(len(vs))
        for i in range(1, len(vs)):
            v, bv, u, bu = vs[i], bs[i], vs[:i + 1], bs[:i + 1]
            W = ((v - bu) * bu**n2 + v * (bv**n2 - bu**n2) - cc * (bv**(n2 + 1) - bu**(n2 + 1))
                 + (1 - bv**n2) * d * (v**(n1 + 1) - u**(n1 + 1)) / (n1 + 1))
            Wb[i] = np.trapezoid(W, u) / v
        U3 = lambda v: v - d * np.interp(v, vs, Wb)
        L3 = lambda v: v - d * np.interp(v, vg, Wabs)
        top3, blo3 = float(U3(1.0)), 0.04
        s3 = solve_ivp(lambda b, s: [n3 * s[0] * max(U3(s[0]) - b, 0) / (b * max(b - L3(s[0]), 1e-300))],
                       [top3, blo3], [1.0], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
        bg3 = np.linspace(blo3, top3, 4001)
        new = np.interp(vg, np.r_[0.0, s3.sol(bg3)[0]], np.r_[0.0, bg3])
        err = np.abs(new - b3g).max()
        b3g = 0.5 * b3g + 0.5 * new
        if err < 1e-8:
            break
    return dict(vg=vg, b3=b3g, be=be_g, a=a_g, q=q_g, err=err, it=it + 1, params=params)


def best_response(E, vals=(0.3, 0.6, 0.9, 1.0)):
    """Largest relative gain from a deviation in the second auction and in the first."""
    d, n3, n2, n1 = E["params"]
    vg, b3g, be, a_g, q_g = E["vg"], E["b3"], E["be"], E["a"], E["q"]
    cc, c3 = n2 / (n2 + 1), n3 / (n3 + 1)
    c0 = lambda v: v**(n1 + 1) / (n1 + 1)

    def P2(v, B, m):                      # payoff from the second auction on (joint with losing), after first bid b3(m)
        im = int(round(m * 2000))
        a, h = a_g[im], np.where(vg > m, q_g, q_g[im])
        B = np.atleast_1d(B)[:, None]
        bu = be[None, :]
        k = np.maximum(v**(n1 + 1) - vg**(n1 + 1), 0)[None, :] / (n1 + 1)
        lo = (v - bu) * bu**n2 + v * (B**n2 - bu**n2) - cc * (B**(n2 + 1) - bu**(n2 + 1)) + (1 - B**n2) * d * k
        hi = bu**n2 * d * c0(v) + (1 - bu**n2) * d * k
        alone = v * B[:, 0]**n2 - cc * B[:, 0]**(n2 + 1) + (1 - B[:, 0]**n2) * d * c0(v)
        return a * alone + np.trapezoid(h * np.where(bu < B, lo, hi), vg, axis=1)
    g2 = g3 = -1.0
    B = np.linspace(0.0, be[-1] * 1.05, 801)
    for v in vals:
        iv = int(round(v * 2000))
        eq = P2(v, be[iv], v)[0]
        g2 = max(g2, (P2(v, B, v).max() - eq) / eq)
        tot = []
        for m in list(np.linspace(max(v - 0.3, 0.02), min(v + 0.3, 1.0), 61)) + [v]:
            im = int(round(m * 2000))
            u, b3u, bm = vg[:im + 1], b3g[:im + 1], b3g[im]
            win = np.trapezoid((v - b3u) * b3u**n3 + v * (bm**n3 - b3u**n3) - c3 * (bm**(n3 + 1) - b3u**(n3 + 1)), u)
            tot.append(win + d * P2(v, B, m).max())
        g3 = max(g3, (max(tot[:-1]) - tot[-1]) / tot[-1])
    return g2, g3


def plan_test(E, vals=(0.3, 0.6, 0.9), N=400_000, seed=7):
    """Simulation test that uses no formula of the paper.  With nothing announced, a buyer's plan is a
    pair (first bid, second bid if he lost).  Simulated payoff of every plan on two grids, one fine
    and centred on the equilibrium plan and one covering [0,1]^2, with common random numbers.
    Returns the largest gain over the equilibrium plan, in units of its paired standard error
    and relative to the equilibrium payoff."""
    d, n3, n2, n1 = E["params"]
    rng = np.random.default_rng(seed)
    u = rng.random(N)
    z3, z2, z1 = (rng.random(N)**(1.0 / n) for n in (n3, n2, n1))     # highest fringe value in each auction
    r3, r2 = np.interp(u, E["vg"], E["b3"]), np.interp(u, E["vg"], E["be"])
    m3 = np.maximum(r3, z3)

    def first(v, b):
        win3 = b > m3
        present = ~win3 & ~(r3 > z3)                 # the rival is still there after the first auction
        return win3, present

    def payoff(v, b, b2, pre=None):
        win3, present = pre if pre is not None else first(v, b)
        lost3 = ~win3
        comp2 = np.where(present, np.maximum(r2, z2), z2)
        win2 = lost3 & (b2 > comp2)
        present1 = present & ~(~win2 & (r2 > z2))
        comp1 = np.where(present1, np.maximum(u, z1), z1)
        win1 = lost3 & ~win2 & (v > comp1)
        return win3 * (v - m3) + d * win2 * (v - comp2) + d * d * win1 * (v - comp1)
    worst_t = worst_rel = -np.inf
    for v in vals:
        b_eq, b2_eq = float(np.interp(v, E["vg"], E["b3"])), float(np.interp(v, E["vg"], E["be"]))
        eq = payoff(v, b_eq, b2_eq)
        steps = np.arange(-10, 11) * 0.01
        grids = [(np.clip(b_eq + steps, 0, 1), np.clip(b2_eq + steps, 0, 1)),
                 (np.linspace(0, 1, 21), np.linspace(0, 1, 21))]
        for B, B2 in grids:
            for b in B:
                pre = first(v, b)
                for b2 in B2:
                    diff = payoff(v, b, b2, pre) - eq
                    se = diff.std() / np.sqrt(N)
                    if se > 0:
                        worst_t = max(worst_t, diff.mean() / se)
                        worst_rel = max(worst_rel, diff.mean() / eq.mean())
    return worst_t, worst_rel


# ---------- 3. outcomes under the three rules ----------
def simulate(params, T, E, N=1_000_000, seeds=4):
    d, n3, n2, n1 = params
    b3BT, omBT, b3B, omB, b2BT, b2B, b_alone = T
    b3N = lambda v: np.interp(v, E["vg"], E["b3"])
    b2N = lambda v: np.interp(v, E["vg"], E["be"])
    lev = {k: [] for k in ("BT", "B", "none")}
    dif = {k: [] for k in ("B", "none")}
    for sd in range(seeds):
        rng = np.random.default_rng(1000 + sd)
        V = np.sort(rng.random((N, 2)), 1)
        vb, va = V[:, 0], V[:, 1]
        Z = [np.sort(rng.random((N, n)), 1) for n in (n3, n2, n1)]
        top = lambda z: z[:, -1]
        sec = lambda z: z[:, -2] if z.shape[1] > 1 else np.zeros(N)
        res = {}
        for rule in lev:
            b3 = {"BT": b3BT, "B": b3B, "none": b3N}[rule]
            y1, y2 = top(Z[0]), sec(Z[0])
            A = b3(va) > y1
            rev = np.where(A, np.maximum(b3(vb), y1), np.maximum(b3(va), y2))
            sur = np.where(A, va, y1)
            if rule == "BT":
                w = np.maximum(omBT(y1), va)
                ba, bb = b2BT(va, w), np.where(A, b_alone(vb), b2BT(vb, w))
            elif rule == "B":
                w = np.where(A, va, np.maximum(omB(y1), va))
                ba, bb = b2B(va, w), b2B(vb, w)
            else:
                ba, bb = b2N(va), b2N(vb)
            hi, lo = np.where(A, bb, ba), np.where(A, 0.0, bb)
            z1, z2 = top(Z[1]), sec(Z[1])
            W2 = hi > z1
            rev = rev + d * np.where(W2, np.maximum(lo, z1), np.maximum(hi, z2))
            sur = sur + d * np.where(W2, np.where(A, vb, va), z1)
            r1 = np.where(A, np.where(W2, 0.0, vb), np.where(W2, vb, va))
            r2 = np.where(A | W2, 0.0, vb)
            last = np.sort(np.c_[r1, r2, top(Z[2]), sec(Z[2])], 1)
            res[rule] = (rev + d * d * last[:, -2], sur + d * d * last[:, -1])
            lev[rule].append((res[rule][0].mean(), res[rule][1].mean()))
        for rule in dif:
            dr, ds = res[rule][0] - res["BT"][0], res[rule][1] - res["BT"][1]
            dif[rule].append((dr.mean(), dr.std() / np.sqrt(N), ds.mean(), ds.std() / np.sqrt(N)))
    L = {k: np.mean(v, 0) for k, v in lev.items()}
    D = {k: (np.mean([x[0] for x in v]), np.sqrt(np.sum([x[1]**2 for x in v])) / seeds,
             np.mean([x[2] for x in v]), np.sqrt(np.sum([x[3]**2 for x in v])) / seeds) for k, v in dif.items()}
    return L, D


if __name__ == "__main__":
    for P in PARAMS:
        d, n3, n2, n1 = P
        print("\n" + "=" * 20, "(n3, n2, n1) = (%d, %d, %d), delta = %g" % (n3, n2, n1, d), "=" * 20)
        B3 = first_bids(P)
        T = tables(P, B3)
        dev = deviation(P, T)
        print("1. seller's best undetectable message, buyers trusting (percent of revenue)")
        print("   bid and type announced: gain %.3f;  'fringe won' beats the truth in %.1f%% of long-lived wins;"
              "  lowest bound beats the truth in %.1f%% of fringe wins" % dev["BT"])
        print("   winning bid only:       gain %.3f;  always announcing the top bid gains %.3f;"
              "  top bid is the best message in %.1f%% of histories" % dev["B"])
        E = noann(P, T[0])
        g2, g3 = best_response(E)
        print("2. no announcement: %d iterations, last change %.0e;  largest relative gain from a deviation:"
              " second auction %.1e, first auction %.1e" % (E["it"], E["err"], g2, g3))
        print("      v     first bid: none     both      bid only   | second bid, none")
        for v in (0.3, 0.6, 0.9):
            print("     %.1f      %.5f   %.5f   %.5f    |  %.5f" % (v, np.interp(v, E["vg"], E["b3"]), T[0](v), T[2](v),
                                                                    np.interp(v, E["vg"], E["be"])))
        t, rel = plan_test(E)
        print("   simulated payoff of 882 plans per buyer value: largest gain over the equilibrium plan is"
              " %.1f standard errors (%.1e of the payoff)" % (t, rel))
        L, D = simulate(P, T, E)
        print("3. outcomes (4 x 1,000,000 draws, common random numbers)")
        for k, name in (("BT", "bid and type"), ("B", "bid only"), ("none", "nothing")):
            print("   %-13s revenue %.5f   surplus %.5f" % (name, L[k][0], L[k][1]))
        for k, name in (("B", "bid only"), ("none", "nothing")):
            print("   %-13s minus bid and type: revenue %+.2e (se %.1e), surplus %+.2e (se %.1e);  revenue %+.4f%%"
                  % ((name,) + D[k] + (100 * D[k][0] / L["BT"][0],)))
