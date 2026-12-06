"""Beliefs ordered by likelihood ratio (appendix lemma on ordered beliefs).

Random test of (1) the kernel inequality kappa_NM(rho) >= 0 and the identity behind it, and
(2) the conclusion: for nu <=_lr mu (no regularity imposed), a moment sequence
m_k = int rho^(k-1) d gamma, and x in both bands, A(nu)/D(nu) >= A(mu)/D(mu).
Runs in a few seconds.
"""
import numpy as np
rng = np.random.default_rng(3)
viol = tot = 0
worst_id = 0.0
for _ in range(60000):
    K = rng.integers(2, 8); N = np.arange(K)
    nu = rng.random(K) ** 3; nu /= nu.sum()
    h = np.exp(np.cumsum(np.r_[0, rng.exponential(0.6, K - 1)]))      # increasing ratio
    mu = nu * h; mu /= mu.sum()
    r = rng.random(3); wt = rng.random(3)
    m = lambda k: (wt[:, None] * r[:, None] ** (np.asarray(k, float)[None, :] - 1.0)).sum(0)
    mN = np.where(N > 0, m(np.maximum(N, 1)), 0.0); mN1 = m(N + 1)
    # identity: Psi_l = sum_{N<M} nu_N nu_M (l(M)-l(N)) kappa_NM, checked at one rho with l = log h
    rho = r[0]; l = np.log(h)
    Z = (nu * rho**N).sum(); Zp = (N * nu * rho**np.maximum(N - 1, 0)).sum(); Nb = (N * nu).sum()
    psi = Zp * (nu * l).sum() + Z * (nu * l * N).sum() - (nu * l * N * rho**np.maximum(N - 1, 0)).sum() - Nb * (nu * l * rho**N).sum()
    kap = lambda a, b: (a * rho**(a - 1.0) if a > 0 else 0.0) + b * rho**a - b * rho**(b - 1.0) - a * rho**b
    s = sum(nu[a] * nu[b] * (l[b] - l[a]) * kap(a, b) for a in range(K) for b in range(a + 1, K))
    worst_id = max(worst_id, abs(psi - s))
    assert all(kap(a, b) >= -1e-14 for a in range(K) for b in range(a + 1, K))
    AD = lambda q, x: ((N * q * (mN - x)).sum(), -(q * (mN1 - x)).sum())
    lo = (nu * mN1).sum(); hi = (N * mu * mN).sum() / (N * mu).sum()   # common band for x
    if hi <= lo: continue
    x = rng.uniform(lo, hi)
    (A0, D0), (A1, D1) = AD(nu, x), AD(mu, x)
    if min(A0, D0, A1, D1) <= 0: continue
    tot += 1
    viol += A0 / D0 < A1 / D1 - 1e-10
print(f"identity error {worst_id:.1e}; pairs in both bands {tot}; violations {viol}")
print("OK" if viol == 0 and worst_id < 1e-10 and tot > 1000 else "CHECK FAILED")
