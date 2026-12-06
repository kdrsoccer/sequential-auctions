#!/usr/bin/env python3
"""Section 5 (announcing only the winning bid): recompute every number reported there.

Uniform values.  Leading example K = 2, (n3, n2, n1, delta) = (3, 3, 2, 0.9); two further parameter sets
with K = 2 as a robustness check, and the first bids for K = 3.

  1. Continuation game with an uncertain number of rivals (Proposition "Uncertain number of rivals"):
     top-type payoff T(w, pi) on a grid; checks pi = 0 and pi = 1 against Table 3.
  2. First bid of the three-auction game under both disclosure rules.
  3. Simulation of both three-auction games: surplus, revenue, and the revenue identity.
  4. Best-response tests: of the continuation game, and of the winning-bid-only equilibrium (payoff of
     every first bid on a grid, with the buyer re-optimizing in the continuation game, including when
     his value exceeds the bound).

Requires numpy and scipy.
Run:  python3 check_disclosure.py          leading example, about 10 minutes on two cores
      python3 check_disclosure.py all      all parameter sets, about 40 minutes
"""
import sys
import warnings
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator, interp1d
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
d, n3, n2, n1, K = 0.9, 3, 3, 2, 2


def set_params(d_, n3_, n2_, n1_, K_=2):
    global d, n3, n2, n1, K
    d, n3, n2, n1, K = d_, n3_, n2_, n1_, K_


CF = lambda k, v: v**(n1 + 1) / (k + n1)   # C_F^(k)(v), uniform values, k >= 1
c0 = lambda v: CF(1, v)                    # C_F^(1) = Phi_1: last-auction payoff, alone against the fringe
c1 = lambda v: CF(2, v)                    # C_F^(2): last-auction payoff of the top type, one rival remains


def _theta(v, w, pi):
    """Probability of K-1 rivals given that all rivals are below v."""
    return (1 - pi) * (v / w) / (pi + (1 - pi) * (v / w))


def Llo(v, w=1.0, pi=0.0):
    """Lower edge L-hat.  For K = 2 it is v - delta Phi_1(v) whatever the belief."""
    if K == 2:
        return v - d * CF(1, v)
    th = _theta(v, w, pi); sg = (K - 1) * th / (K - 2 + th)
    return v - d * ((1 - sg) * CF(K - 2, v) + sg * CF(K - 1, v))


def Uhi(v, w, pi):
    """Upper edge U-hat: v - delta[(1 - theta) C_F^(K-1) + theta C_F^(K)]."""
    th = _theta(v, w, pi)
    return v - d * ((1 - th) * CF(K - 1, v) + th * CF(K, v))


def solve_mix(w, pi, blo_frac=0.02):
    """Inverse bid on [blo, U(w)] and the top-type payoff T(w, pi) in the game with public bound w in which
    each buyer believes the number of long-lived buyers is K-1 with probability pi and K otherwise."""
    mu, u = 1 - pi, Uhi(w, w, pi)
    if K == 2 and mu < 1e-12:                # alone for sure: the single-buyer problem
        return None, d * c0(w) + u**(n2 + 1) / (n2 + 1), u
    blo = blo_frac * u

    def rhs(b, s):
        v = s[0]
        return [n2 * v * max(Uhi(v, w, pi) - b, 0.0) / ((K - 2 + _theta(v, w, pi)) * b * max(b - Llo(v, w, pi), 1e-300))]
    sol = solve_ivp(rhs, [u, blo], [w], method="Radau", rtol=1e-9, atol=1e-12, dense_output=True)
    bs = np.linspace(blo, u, 4001); ph = sol.sol(bs)[0]
    q = lambda k: (ph / w)**(k - 1)          # Q-hat_k: all k-1 rivals bid below m
    tail = lambda k: blo**(n2 + k) / ((n2 + k) * w**(k - 1))               # inverse bid ~ m below blo
    integ = pi * (np.trapezoid(bs**n2 * q(K - 1), bs) + tail(K - 1)) + mu * (np.trapezoid(bs**n2 * q(K), bs) + tail(K))
    T = d * (pi * CF(K - 1, w) + mu * CF(K, w)) + integ
    return (bs, ph), T, u


def _T(a):
    return solve_mix(*a)[1]


def first_bids(pool):
    wg = np.concatenate([np.linspace(0.06, 0.9, 43), np.linspace(0.91, 1.0, 10)])
    lg = np.linspace(0, 1, 21)
    Tg = np.array(pool.map(_T, [(w, l) for w in wg for l in lg])).reshape(len(wg), len(lg))
    lin = Tg[:, :1] * (1 - lg) + Tg[:, -1:] * lg
    print("T(1,0) = %.4f   T(1,1) = %.4f" % (Tg[-1, 0], Tg[-1, -1]))
    print("T increasing in pi on the whole grid:", bool((np.diff(Tg, axis=1) > 0).all()))
    print("max |T - linear interpolation in pi|: %.2e   as a share of T(.,1)-T(.,0): %.4f"
          % (np.abs(Tg - lin).max(), (np.abs(Tg - lin) / (Tg[:, -1:] - Tg[:, :1])).max()))
    Tsp = RectBivariateSpline(np.r_[0.0, wg], lg, np.vstack([np.zeros(len(lg)), Tg]), kx=3, ky=3)
    T = lambda w, l: float(Tsp(min(w, 1.0), l)[0, 0])
    L3 = lambda v: v - d * T(v, 1.0); U3 = lambda v: v - d * T(v, 0.0)

    def Lam(v, b):                            # belief pi solving b = v - delta T(v, pi)
        f = lambda l: v - d * T(v, l) - b
        if f(0.0) <= 0: return 0.0
        if f(1.0) >= 0: return 1.0
        return brentq(f, 0.0, 1.0, xtol=1e-14)
    top, blo = U3(1.0), 0.08
    # winning bid and winner's type announced (Theorem 2)
    sBT = solve_ivp(lambda b, s: [n3 * s[0] * max(U3(s[0]) - b, 0) / ((K - 1) * b * max(b - L3(s[0]), 1e-300))],
                    [top, blo], [1.0], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
    # winning bid only: dv/db = n3 v pi / ((K-1) b (1 - pi)),  pi = Lam(v, b)
    sB = solve_ivp(lambda b, s: [n3 * s[0] * min(Lam(s[0], b), 1 - 1e-10) / ((K - 1) * b * (1 - min(Lam(s[0], b), 1 - 1e-10)))],
                   [top, blo], [1.0], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True)
    bid = lambda sol, v: top if v >= 1 else brentq(lambda b: sol.sol(b)[0] - v, blo, top, xtol=1e-13)
    print("\n   v     both announced   winning bid only   belief pi")
    for v in (0.3, 0.6, 0.9, 0.99):
        print(f"  {v:4}     {bid(sBT, v):.5f}          {bid(sB, v):.5f}          {Lam(v, bid(sB, v)):.4f}")
    print("top bid %.4f;  max |difference| on [0.1, 1): %.2e"
          % (top, max(abs(bid(sB, v) - bid(sBT, v)) for v in np.linspace(0.1, 0.999, 400))))
    bg = np.linspace(blo, top, 4001); vB = sB.sol(bg)[0]
    return dict(bg=bg, vBT=sBT.sol(bg)[0], vB=vB, lamB=np.array([Lam(v, b) for v, b in zip(vB, bg)]), top=top)


def _maps(B3):
    top, bg = B3["top"], B3["bg"]

    def mk3(vs):                              # first bid and its inverse; linear through the origin below the solved range
        f = interp1d(np.r_[0.0, vs], np.r_[0.0, bg]); g = interp1d(np.r_[0.0, bg], np.r_[0.0, vs])
        return (lambda v: f(np.clip(v, 0, 1))), (lambda z: np.where(z >= top, 1.0, g(np.clip(z, 0, top))))
    lamB = interp1d(np.r_[0.0, B3["vB"]], np.r_[B3["lamB"][0], B3["lamB"]])
    return mk3(B3["vBT"]), mk3(B3["vB"]), (lambda w: 0.0 if w >= 1 else float(lamB(w)))


def simulate(B3, seeds=6, N=2_000_000):
    (b3BT, omBT), (b3B, omB), piB = _maps(B3)
    WG, TG = np.linspace(0.08, 1.0, 93), np.linspace(0, 1, 161)            # t = sqrt(1 - v/w)

    def table(pi_of_w):                       # second-auction bids beta(v; w, pi(w))
        M = np.zeros((len(WG), len(TG)))
        for i, w in enumerate(WG):
            (bs, ph), _, u = solve_mix(w, pi_of_w(w))
            M[i] = interp1d(np.r_[0.0, ph], np.r_[0.0, bs], bounds_error=False, fill_value=(0.0, u))(w * (1 - TG**2))
        I = RegularGridInterpolator((WG, TG), M, bounds_error=False, fill_value=None)

        def bidfn(v, w):
            s = np.clip(v / np.maximum(w, 1e-12), 0, 1)
            return np.where(w < WG[0], v - d * c0(v), I(np.c_[np.clip(w, WG[0], 1.0), np.sqrt(1 - s)]))
        return bidfn
    b2BT = table(lambda w: 0.0)
    b2B = table(piB)

    def run(rule, rng):
        V = rng.random((N, 2))
        Z3, Z2, Z1 = (np.sort(rng.random((N, n)), 1) for n in (n3, n2, n1))
        sec = lambda Z: Z[:, -2] if Z.shape[1] > 1 else np.zeros(N)        # second-highest fringe value
        b3 = (b3BT if rule == "BT" else b3B)(V)
        ar = np.arange(N); hi = b3.argmax(1)
        bh, bl, vh, vl = b3[ar, hi], b3[ar, 1 - hi], V[ar, hi], V[ar, 1 - hi]
        llwin = bh > Z3[:, -1]                                           # a long-lived buyer wins the first auction
        p3 = np.where(llwin, np.maximum(bl, Z3[:, -1]), np.maximum(bh, sec(Z3)))
        x3 = np.where(llwin, vh, Z3[:, -1])
        if rule == "BT":                                                 # bound from the fringe's winning bid; a lone survivor knows it
            w = omBT(Z3[:, -1])
            bh2, bl2 = b2BT(vh, w), np.where(llwin, vl - d * c0(vl), b2BT(vl, w))
        else:                                                            # bound from the winning bid, whoever made it
            w = omB(np.where(llwin, bh, Z3[:, -1]))
            bh2, bl2 = b2B(vh, w), b2B(vl, w)
        bh2 = np.where(llwin, -1.0, bh2)
        A = np.c_[bh2, bl2, Z2]; o = np.argsort(A, 1); win2 = o[:, -1]
        p2 = np.maximum(np.take_along_axis(A, o[:, -2:-1], 1)[:, 0], 0.0)
        x2 = np.c_[vh, vl, Z2][ar, win2]
        rem = np.sort(np.c_[np.where(llwin | (win2 == 0), -1.0, vh), np.where(win2 == 1, -1.0, vl), Z1], 1)
        return p3 + d * p2 + d * d * np.maximum(rem[:, -2], 0.0), x3 + d * x2 + d * d * rem[:, -1]
    c3, acc = 1 + d + d * d, {"BT": [], "B": []}
    for seed in range(seeds):
        for rule in ("BT", "B"):
            R, S = run(rule, np.random.default_rng(100 + seed))          # common random numbers across rules
            acc[rule].append((R.mean(), S.mean(), R.var(), (2 * S).var()))
    print()
    for rule, name in (("BT", "both announced  "), ("B", "winning bid only")):
        a = np.array(acc[rule]); n = seeds * N
        print(f"{name}: Rev {a[:, 0].mean():.5f} (s.e. {np.sqrt(a[:, 2].mean() / n):.5f})   "
              f"2 Sur - c_3 {2 * a[:, 1].mean() - c3:.5f} (s.e. {np.sqrt(a[:, 3].mean() / n):.5f})   Sur {a[:, 1].mean():.5f}")
    for j, nm in ((1, "Sur"), (0, "Rev")):
        dd = np.array(acc["B"])[:, j] - np.array(acc["BT"])[:, j]
        print(f"{nm}(winning bid only) - {nm}(both): mean {dd.mean():+.2e}  (s.e. across seeds {dd.std(ddof=1) / np.sqrt(seeds):.1e})")


def _curve(w, pi, v, nb=1001, nodes=300):
    """Payoff of each bid on a grid for a buyer with value v (which may exceed w) in the continuation game
    with bound w and belief pi.  The rival, if present, has a value uniform on [0, w] and bids beta-hat."""
    mu = 1 - pi
    b = np.linspace(0, 1, nb)[:, None]
    G = lambda z: z**n2
    A = lambda x, z: x * z**n2 - n2 * z**(n2 + 1) / (n2 + 1)              # int_0^z (x - t) dG_2(t)
    alone = A(v, b[:, 0]) + d * (1 - G(b[:, 0])) * c0(v)
    if mu <= 1e-12:
        return b[:, 0], alone
    (bs, ph), _, u = solve_mix(w, pi)
    s, wt = np.polynomial.legendre.leggauss(nodes); s = (s + 1) / 2; wt = wt / 2
    y = w * (1 - s**2); wy = wt * 2 * s                                   # y uniform on [0, w]; nodes cluster at the top
    by = np.interp(y, np.r_[0.0, ph], np.r_[0.0, bs])[None, :]
    cF = np.maximum(c0(v) - c0(y), 0.0)[None, :]                          # last auction, rival y still present
    win = (v - by) * G(by) + A(v, b) - A(v, by) + d * (1 - G(b)) * cF      # outbid the rival
    lose = d * (G(by) * c0(v) + (1 - G(by)) * cF)                         # rival outbids him: rival or fringe wins
    return b[:, 0], pi * alone + mu * (np.where(b > by, win, lose) * wy).sum(1)


def _What(a):
    """Best-response payoff in the continuation game, for each value in vals."""
    w, pi, vals = a
    return [_curve(w, pi, v)[1].max() for v in vals]


def mix_test():
    """Proposition "Uncertain number of rivals": gain from the best other bid in the continuation game."""
    print("\nbest-response test, continuation game:   (w, pi)     value   gain from best other bid")
    for w, pi in ((1.0, 0.3), (0.7, 0.6)):
        (bs, ph), T, u = solve_mix(w, pi)
        for v in (0.3 * w, 0.6 * w, 0.9 * w, w):
            b, P = _curve(w, pi, v, nb=4001, nodes=2400)
            eq = np.interp(u if v >= w else np.interp(v, ph, bs), b, P)
            extra = "   top-type payoff %.5f vs formula %.5f" % (eq, T) if v >= w else ""
            print(f"                                         ({w}, {pi})    {v:.2f}     {P.max() - eq:.1e}{extra}")


def deviation_test(B3, pool, vals=(0.5, 0.8, 0.95, 1.0)):
    """Payoff of every first-auction bid on a grid against the winning-bid-only equilibrium."""
    (_, _), (b3B, omB), piB = _maps(B3)
    top = B3["top"]
    wg = 1 - 0.9 * np.linspace(1, 0, 121)**2                              # bounds, clustered near 1 where pi(w) is steep
    W = np.array(pool.map(_What, [(w, piB(w), vals) for w in wg]))        # W[i, j] = What(vals[j]; wg[i])
    m = np.linspace(0, 1, 20001)
    om = omB(m); Q = np.where(m <= top, om, 1.0) * m**n3                  # highest opposing bid: H(omega(m)) G_3(m)
    dQ = np.diff(Q); mm = (m[1:] + m[:-1]) / 2; omm = omB(mm)
    print("\nbest-response test, winning bid only:   value   equilibrium payoff   gain from best other bid")
    worst = 0.0
    for j, v in enumerate(vals):
        Wv = np.interp(omm, wg, W[:, j])                                  # constant below the grid; negligible mass there
        win = np.r_[0.0, np.cumsum((v - mm) * dQ)]
        cont = np.r_[0.0, np.cumsum(Wv * dQ)]
        Pi = win + d * (cont[-1] - cont)                                  # payoff of bidding m[i]
        eq = np.interp(float(b3B(v)), m, Pi)
        worst = max(worst, Pi.max() - eq)
        print(f"                                         {v:4}      {eq:.5f}            {Pi.max() - eq:.1e}   (best bid {m[Pi.argmax()]:.4f}, equilibrium bid {float(b3B(v)):.4f})")
    print("largest gain: %.1e" % worst)


def main(params, seeds):
    set_params(*params)
    print("\n" + "=" * 20, "K = %d, (n3, n2, n1) = (%d, %d, %d), delta = %g" % (K, n3, n2, n1, d), "=" * 20)
    with Pool(2, initializer=set_params, initargs=params) as pool:
        B3 = first_bids(pool)
        if K == 2:                           # the tests and the simulation are written for two long-lived buyers
            mix_test()
            deviation_test(B3, pool)
    if K == 2:
        simulate(B3, seeds=seeds)


if __name__ == "__main__":
    main((0.9, 3, 3, 2), 6)
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        main((0.9, 1, 1, 1), 6)
        main((1.0, 2, 2, 2), 6)
        main((0.9, 3, 3, 2, 3), 0)          # three long-lived buyers: first bids under both rules
