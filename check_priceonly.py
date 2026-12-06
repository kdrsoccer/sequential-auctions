"""Price-only disclosure, K = 2 (Lemma: the continuation game).

Scans the largest gain a non-setter can get from bidding above the setter's bid B_S in the
candidate continuation equilibrium, with the first-auction strategy of Theorem 3 as a stand-in,
and prints the closed-form counterexample with one fringe bidder in the first auction.
Runs in about a minute.
"""
import numpy as np
import check_disclosure as c
from horizon_solver import Game


def scan(d=0.9, n3=3, n2=3, n1=2, bounds=(0.4, 0.6, 0.8, 0.9, 0.95, 0.99)):
    c.set_params(d, n3, n2, n1)
    g = Game({3: n3, 2: n2, 1: n1}, d)
    b3 = lambda v: float(g.beta(3, 2, 1.0, v))
    A = lambda x, z: x * z**n2 - n2 * z**(n2 + 1) / (n2 + 1)     # int_0^z (x - m) dG_2(m)
    print("    w    tau    pi_S   pi_N    B_S    top N bid   best gain above B_S")
    worst = -1.0
    for w in bounds:
        p = b3(w)
        dp = (b3(min(w + 1e-4, 1.0)) - b3(w - 1e-4)) / (min(w + 1e-4, 1.0) - (w - 1e-4))
        e_lf = (1 - w) * n3 * p**(n3 - 1)
        e_fl = n3 * (1 - p) * p**(n3 - 1) / dp
        e_ff = n3 * (n3 - 1) * (1 - p) * p**(n3 - 2) * w
        tau = e_fl / (e_lf + e_fl + e_ff)
        piN = e_lf / (e_lf + e_ff)
        piS = (1 - w) * p / ((1 - w) * p + n3 * (1 - p) * w)
        BS = w - d * (piS * c.c0(w) + (1 - piS) * c.c1(w))
        (bs, ph), _, u = c.solve_mix(w, piN)
        best = -1.0
        for v in np.linspace(0.5 * w, w, 26):
            bgrid, P = c._curve(w, piN, v, nb=2001, nodes=600)
            eqb = np.interp(v, np.r_[0, ph], np.r_[0, bs])
            Peq = np.interp(eqb, bgrid, P)
            left = (v - BS - d * c.c0(v)) * BS**n2 + A(v, bgrid) - A(v, BS)
            gain = np.where(bgrid > BS, tau * left - (1 - tau) * (Peq - P), -1.0)
            best = max(best, gain.max())
        worst = max(worst, best)
        lhs = A(w, w) - A(w, BS)                                   # condition (C), left side
        rhs = d * (1 - piS) * BS**n2 * (c.c0(w) - c.c1(w))         # condition (C), right side
        condC = f"(C) {'holds' if lhs <= rhs else 'fails'}: {lhs:.5f} vs {rhs:.5f}"
        print(f"  {w:5.2f}  {tau:.3f}  {piS:.3f}  {piN:.3f}  {BS:.4f}   {u:.4f}      {best:+.2e}   {condC}")
    return worst


def counterexample():
    # uniform, delta = 1, (n2, n1) = (3, 2), w = v = 1, b = 1, pi_S = 0: B_S = 1 - C_F^(2)(1) = 3/4
    BS = 0.75
    cost = BS**3 * (1 / 3 - (1 - BS))                 # G_2(B_S) (Phi_1(1) - (1 - B_S))
    gain = (1 - 0.75) - (BS**3 - 0.75 * BS**4)        # int_{B_S}^1 (1 - m) 3 m^2 dm
    print(f"counterexample (n3 = 1): -{cost:.5f} + {gain:.5f} = {gain - cost:+.5f}")
    return gain - cost


if __name__ == "__main__":
    x = counterexample()
    wst = scan()
    print("OK" if (x > 0 and wst < 0) else "CHECK FAILED")
