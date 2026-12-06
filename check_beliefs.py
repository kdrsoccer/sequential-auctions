"""Independent checks of the results on beliefs (Lemmas 10, 11, 16, 17, 18 and Proposition 23).

Solves the two-auction game with an arbitrary belief over the number of rivals, and the
three-auction state for K = 3, directly from the equations in the paper (uniform values,
delta = 0.9, n = (3,3,2)); it does not import the other scripts.  About one minute.  A solution is used only if two integrators agree on it.
"""
import numpy as np
from scipy.integrate import solve_ivp
d, n2, n1 = 0.9, 3, 2
def setp(dd, a, b):
    global d, n2, n1; d, n2, n1 = dd, a, b
C = lambda k, v: v**(n1 + 1) / (n1 + k)                 # C_F^{(k)}(v), uniform
def tilt(nu, r):
    N = np.arange(len(nu)); t = nu * r**N; return t / t.sum()
def AD(nu_t, v, b):
    N = np.arange(len(nu_t)); x = v - b
    pN = np.where(N > 0, d * C(np.maximum(N, 1), v) - x, 0.0); pN1 = d * C(N + 1, v) - x
    return (N * nu_t * pN).sum(), -(nu_t * pN1).sum()
def Uhat(nu, w, v):
    t = tilt(nu, v / w); N = np.arange(len(nu)); return v - d * (t * C(N + 1, v)).sum()
def Lhat(nu, w, v):
    t = tilt(nu, v / w); N = np.arange(len(nu)); sb = N * t; sb = sb / sb.sum()
    return v - d * (sb[1:] * C(N[1:], v)).sum()
def solve(nu, w, bmin=2e-3, method="LSODA"):
    """Inverse bid on [bmin, top].  Raises RuntimeError if the solver breaks down, which happens when a rival
    is almost surely absent and the band is very narrow: the result is then not a solution of the equation."""
    nu = np.asarray(nu, float); top = Uhat(nu, w, w)
    cnt = [0]
    def rhs(b, y):
        cnt[0] += 1
        if cnt[0] > 40000: raise RuntimeError("stiff")
        v = min(max(y[0], 1e-12), w); A, D = AD(tilt(nu, v / w), v, b)
        return [v * (n2 / b) * max(D, 0.0) / max(A, 1e-300)]
    s = solve_ivp(rhs, [top, bmin], [w], method=method, rtol=1e-10, atol=1e-13, dense_output=True)
    if not s.success: raise RuntimeError("stiff")
    bs = np.r_[np.linspace(bmin, top, 4001)]; ph = s.sol(bs)[0]
    # the result must be a solution: finite, increasing in the bid, below the bound, and inside the band
    if not (np.isfinite(ph).all() and ph.min() > 0 and ph.max() <= w * (1 + 1e-9) and np.all(np.diff(ph) >= -1e-10)):
        raise RuntimeError("stiff")
    for b, v in zip(bs[40:-40:80], ph[40:-40:80]):
        A, D = AD(tilt(nu, v / w), v, b)
        if not (A > 0 and D > 0): raise RuntimeError("stiff")
    return bs, ph, top
def solve_checked(nu, w, bmin, tol=2e-8):
    """Solve with two different integrators and accept the result only if they agree."""
    a, b = solve(nu, w, bmin, "LSODA"), solve(nu, w, bmin, "Radau")
    if np.abs(a[1] - b[1]).max() > tol: raise RuntimeError("solvers disagree")
    return a
def T2(nu, w, sol=None):
    nu = np.asarray(nu, float); N = np.arange(len(nu))
    bs, ph, top = sol if sol is not None else solve(nu, w)
    integ = bs**n2 * ((nu[None, :] * (ph[:, None] / w)**N[None, :]).sum(1))
    val = np.trapezoid(integ, bs) + integ[0] * bs[0] / (n2 + 1)      # tail below bmin
    return d * (nu * C(N + 1, w)).sum() + val
def regular(K, rng):
    from math import lgamma
    lu = np.cumsum(np.r_[0, rng.normal(0, 1.5) + np.cumsum(-rng.exponential(1.0, K - 1))])
    nu = np.exp(lu - np.array([lgamma(k + 1) for k in range(K)])); return nu / nu.sum()
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
K3 = 3
def shift(nu):
    N = np.arange(len(nu)); s = np.r_[(N * nu)[1:], 0.0]; return s / s.sum()
def state(w, pi):
    nu = np.array([0.0, pi, 1 - pi])
    vs = np.r_[np.linspace(0.16, w, 15)]; lams = np.linspace(0, 1, 9)
    T = np.zeros((len(vs), len(lams)))
    for i, v in enumerate(vs):
        nt = tilt(nu, v / w); sh = shift(nt)
        for j, l in enumerate(lams):
            bel = l * sh + (1 - l) * nt; T[i, j] = np.nan
            for fr in (0.02, 0.06, 0.15, 0.3):                      # widen the cut-off if the low end is too stiff
                try:
                    val = T2(bel, v, solve(bel, v, bmin=fr * v))
                except RuntimeError: continue
                if np.isfinite(val): T[i, j] = val; break
    assert np.all(np.diff(T, axis=1) > 0), "T2 not increasing in lambda"
    Ti = RegularGridInterpolator((vs, lams), T, method="cubic")
    def lamstar(v, b):
        c = (v - b) / d; f = lambda l: float(Ti([[v, l]])[0]) - c
        if f(0.0) >= 0: return 0.0
        if f(1.0) <= 0: return 1.0
        return brentq(f, 0.0, 1.0, xtol=1e-12)
    top = w - d * T[-1, 0]
    def rhs(b, y):
        v = min(max(y[0], vs[0]), w); l = min(lamstar(v, b), 1 - 1e-9)
        Nbar = (np.arange(K3) * tilt(nu, v / w)).sum()
        return [v * (3 / b) * l / ((1 - l) * Nbar)]
    blo = 0.20
    s = solve_ivp(rhs, [top, blo], [w], method="LSODA", rtol=1e-8, atol=1e-10, dense_output=True)
    bs = np.linspace(blo, top, 1500); ph = s.sol(bs)[0]
    N = np.arange(K3); integ = bs**3 * ((nu[None, :] * (ph[:, None] / w)**N[None, :]).sum(1))
    pay = d * T[-1, 0] + np.trapezoid(integ, bs) + integ[0] * bs[0] / (3 + 1)
    return bs, ph, top, pay, T[-1, 0]


def lam(n, v): return v**n
def lam2(v): return 1 - (1 - lam(n2, v)) * (1 - lam(n1, v))

def test_two_auctions(seed=5, trials=60):
    rng = np.random.default_rng(seed)
    n = fails = b16 = b16T = b17 = b17r = b11 = b10 = 0
    for _ in range(trials):
        K = int(rng.integers(3, 6)); w = rng.uniform(0.5, 1.0); mu = regular(K, rng)
        h = np.exp(-np.cumsum(np.r_[0, rng.exponential(0.5, K - 1)])); nu = mu * h; nu /= nu.sum()
        if (np.arange(K) * nu).sum() < 0.3: continue          # the solver is unreliable when a rival is almost surely absent
        w2 = min(1.0, w + 0.03); N = np.arange(K)
        try:
            sn, sm, s2 = solve_checked(nu, w, 0.05), solve_checked(mu, w, 0.05), solve_checked(mu, w2, 0.05)
            s11 = solve_checked(tilt(mu, w2 / w), w2, 0.05); sl = solve_checked(0.5 * shift(mu) + 0.5 * mu, w, 0.05)
        except RuntimeError:
            fails += 1; continue
        if not all(np.isfinite(s[1]).all() for s in (sn, sm, s2, s11, sl)): fails += 1; continue
        n += 1
        bc = np.linspace(0.08, min(sn[2], sm[2]) * 0.9995, 300)
        b16 += np.any(np.interp(bc, sn[0], sn[1]) < np.interp(bc, sm[0], sm[1]) - 1e-8)            # Lemma 16, bids
        Tn, Tm = T2(nu, w, sn), T2(mu, w, sm)
        b16T += Tn - Tm < d * (1 - sm[2]**n2) * ((nu - mu) * C(N + 1, w)).sum() - 1e-6            # Lemma 16, payoff
        b17 += (T2(mu, w2, s2) - Tm) / (w2 - w) > lam2(w2) + 1e-6                                 # Lemma 17, slope
        bc = np.linspace(0.08, sm[2] * 0.9995, 300)
        b17r += np.any(np.interp(bc, s2[0], s2[1]) / w2 > np.interp(bc, sm[0], sm[1]) / w + 1e-8)  # Lemma 17, ratio
        b11 += (T2(tilt(mu, w2 / w), w2, s11) - Tm) / (w2 - w) > lam2(w2) + 1e-6                   # Lemma 11, slope
        sh = shift(mu)
        b10 += T2(0.5 * sh + 0.5 * mu, w, sl) - Tm < 0.5 * d * (1 - sm[2]**n2) * ((sh - mu) * C(N + 1, w)).sum() - 1e-6   # Lemma 10(ii)
    print(f"two auctions, {n} random ordered pairs of regular beliefs ({fails} skipped as too stiff):")
    print(f"  Lemma 16 bid order {b16}, payoff bound {b16T}; Lemma 17 slope {b17}, ratio {b17r}; Lemma 11 slope {b11}; Lemma 10(ii) {b10}  (violations)")
    return n > 15 and b16 + b16T + b17 + b17r + b11 + b10 == 0

def test_three_auctions():
    res = {k: state(*k) for k in ((0.9, 0.0), (0.9, 0.3), (0.9, 0.6), (0.87, 0.0), (1.0, 0.0))}
    ok = True
    for a, b in (((0.9, 0.0), (0.9, 0.3)), ((0.9, 0.3), (0.9, 0.6))):
        A, B = res[a], res[b]; bc = np.linspace(0.22, B[2] * 0.999, 300)
        order = bool(np.all(np.interp(bc, B[0], B[1]) >= np.interp(bc, A[0], A[1]) - 1e-6))
        lb = d * (1 - A[2]**3) * (B[4] - A[4])
        print(f"  Prop 23, K=3, w=0.9, pi {a[1]} -> {b[1]}: bids lower everywhere {order}; payoff gain {B[3]-A[3]:.5f} >= bound {lb:.5f}")
        ok &= order and B[3] - A[3] >= lb - 1e-5
    A, B = res[(0.87, 0.0)], res[(0.9, 0.0)]
    l3 = lam(3, 0.9) + lam2(0.9) * (1 - lam(3, 0.9)); q = (B[3] - A[3]) / 0.03
    bc = np.linspace(0.22, A[2] * 0.999, 300)
    ratio = bool(np.all(np.interp(bc, B[0], B[1]) / 0.9 <= np.interp(bc, A[0], A[1]) / 0.87 + 1e-6))
    print(f"  Lemma 18, pi=0: slope in the bound {q:.4f} <= lambda_3 {l3:.4f}; looser bound lowers the rival-bid distribution {ratio}")
    p1 = res[(1.0, 0.0)][3]
    print(f"  state (3,1,0): top payoff {p1:.5f} (winner's type announced: 0.27771), implied four-auction top bid {1-d*p1:.5f} (0.75006)")
    return ok and q <= l3 and ratio and abs(p1 - 0.27771) < 5e-4

if __name__ == "__main__":
    import time; t0 = time.time()
    a = test_two_auctions(); b = test_three_auctions()
    print("OK" if a and b else "CHECK FAILED", f"({time.time()-t0:.0f}s)")
