#!/usr/bin/env python3
"""Revenue section: recompute every number reported there.

  1. Revenue identity (Proposition "Revenue identity"): simulated mean of p_2 + delta p_1
     against 2 S - (1 + delta), uniform values.
  2. Table "Revenue": myopic, equilibrium and efficient-mechanism revenue.
  3. One long-lived buyer: closed form delta (6 delta - 5) / 120 for n_2 = n_1 = 1,
     and the exact revenue formula against simulation.
  4. Price paths (Proposition "Price path with one long-lived buyer"): E[p_2 - p_1] with a
     stationary fringe, including a distribution for which expected prices rise.

  5. Table "size": misallocation, surplus loss and revenue loss on a grid of parameters.

Requires numpy and scipy.  Run:  python3 check_revenue.py     (about six minutes)
"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import interp1d

CHUNK, NCHUNK = 2_000_000, 10          # 20 million draws per parameter set


def equilibrium_bid(K, n2, n1, d):
    """First-auction equilibrium bid, uniform values (Proposition 1 for K = 1, Theorem 1 for K >= 2)."""
    if K == 1:
        return lambda v: v - d * v**(n1 + 1) / (n1 + 1)
    L = lambda v: v - d * v**(n1 + 1) / (K - 1 + n1)
    U = lambda v: v - d * v**(n1 + 1) / (K + n1)
    lo = 1e-3
    rhs = lambda b, s: [n2 * s[0] * (U(s[0]) - b) / ((K - 1) * b * (b - L(s[0])))]
    sol = solve_ivp(rhs, [U(1.0), lo], [1.0], method="Radau", rtol=1e-10, atol=1e-13, dense_output=True)
    bs = np.linspace(lo, U(1.0), 40001)
    vs = sol.sol(bs)[0]
    f = interp1d(vs, bs, bounds_error=False, fill_value=(0.0, U(1.0)))
    return lambda v: np.where(v < vs[0], v, f(v))


def play(V, Z2, Z1, bids, d):
    """Run both auctions given first-auction bids of the long-lived buyers.
    Returns discounted revenue and discounted surplus, draw by draw."""
    N, K = V.shape
    allb = np.concatenate([bids, Z2], axis=1)
    order = np.argsort(allb, axis=1)
    win = order[:, -1]
    p2 = np.take_along_axis(allb, order[:, -2:-1], 1)[:, 0]
    x2 = np.concatenate([V, Z2], axis=1)[np.arange(N), win]
    Vr = V.copy()
    ll = win < K
    Vr[np.arange(N)[ll], win[ll]] = -1.0               # a long-lived winner leaves
    last = np.sort(np.concatenate([Vr, Z1], axis=1), axis=1)
    x1, p1 = last[:, -1], np.maximum(last[:, -2], 0.0)
    return p2 + d * p1, x2 + d * x1


def planner_surplus(V, Z2, Z1, d, n1):
    """Planner's allocation of Proposition 8(i)."""
    Vs = np.sort(V, axis=1)
    v1 = Vs[:, -1]
    v2 = Vs[:, -2] if V.shape[1] > 1 else np.zeros(len(V))
    Z, Y1 = Z2.max(1), Z1.max(1)
    Phi = lambda x: x**(n1 + 1) / (n1 + 1)
    give = Z <= v1 - d * (Phi(v1) - Phi(v2))
    return np.where(give, v1 + d * np.maximum(v2, Y1), Z + d * np.maximum(v1, Y1))


def run(K, n2, n1, d, seed=20261201):
    rng = np.random.default_rng(seed)
    beta = equilibrium_bid(K, n2, n1, d)
    acc = np.zeros(6)                                   # R_eq, S_eq, R_my, S_pl - S_eq, R_eq^2, (2S_eq)^2
    for _ in range(NCHUNK):
        V, Z2, Z1 = rng.random((CHUNK, K)), rng.random((CHUNK, n2)), rng.random((CHUNK, n1))
        Re, Se = play(V, Z2, Z1, beta(V), d)
        Rm, _ = play(V, Z2, Z1, V, d)
        Sp = planner_surplus(V, Z2, Z1, d, n1)
        acc += [Re.mean(), Se.mean(), Rm.mean(), (Sp - Se).mean(), (Re**2).mean(), (4 * Se**2).mean()]
    Re, Se, Rm, gap, Re2, Se2 = acc / NCHUNK
    N = CHUNK * NCHUNK
    return dict(R_eq=Re, R_id=2 * Se - (1 + d), R_my=Rm, R_eff=Re + 2 * gap, gap=2 * gap,
                se_R=np.sqrt((Re2 - Re**2) / N), se_id=np.sqrt((Se2 - 4 * Se**2) / N))


# ---------- one long-lived buyer: exact formulas ----------
h = lambda n, x: x**n - n * x**(n + 1) / (n + 1)        # price contribution of a bid x against n fringe bidders
r0 = lambda n: (n - 1) / (n + 1)                        # expected second-highest of n fringe values


def exact_K1(n2, n1, d, forward=True):
    b = (lambda v: v - d * v**(n1 + 1) / (n1 + 1)) if forward else (lambda v: v)
    f = lambda v: h(n2, b(v)) + d * (1 - b(v)**n2) * h(n1, v)
    return r0(n2) + d * r0(n1) + quad(f, 0, 1, epsabs=1e-13)[0]


# ---------- price paths ----------
def price_drop_K1(F, n, d=1.0, m=400001):
    """E[p_2 - p_1] for K = 1 and n fringe bidders in each auction: E_v[h(b) - (1 - G(b)) h(v)], b = v - d Phi(v)."""
    x = np.linspace(0, 1, m); dx = x[1] - x[0]; Fx = F(x)
    G = Fx**n; Phi = np.cumsum(G) * dx; hh = np.cumsum(n * Fx**(n - 1) * (1 - Fx)) * dx
    b = x - d * Phi
    return np.sum((np.interp(b, x, hh) - (1 - np.interp(b, x, G)) * hh) * np.gradient(Fx, dx)) * dx


def bimodal(x):
    """30% of the mass just above zero, 70% just above one half, and a thin uniform layer everywhere.
    The two lumps are smoothsteps, so the density is continuous and at least 0.02 on [0, 1]."""
    S = lambda t: (lambda u: 3 * u**2 - 2 * u**3)(np.clip(t, 0, 1))
    return 0.02 * x + 0.98 * (0.3 * S(x / 0.01) + 0.7 * S((x - 0.5) / 0.02))


def price_drop_K1_sim(F, n, N=20_000_000, seed=3):
    """The same quantity by simulation, drawing values by inverting F on a grid (delta = 1)."""
    rng = np.random.default_rng(seed); x = np.linspace(0, 1, 400001); Fx = F(x)
    draw = lambda size: np.interp(rng.random(size), Fx, x)
    Phi = np.cumsum(Fx**n) * (x[1] - x[0])
    v = draw(N); Z = np.sort(draw((N, n)), 1); Y = np.sort(draw((N, n)), 1)
    b = v - np.interp(v, x, Phi); win = b > Z[:, -1]
    p2 = np.where(win, Z[:, -1], np.maximum(b, Z[:, -2]))
    p1 = np.where(win, Y[:, -2], np.sort(np.c_[v, Y], 1)[:, -2])
    return (p2 - p1).mean(), (p2 - p1).std() / np.sqrt(N)


def price_drop_sim(K, n, d=1.0, N=8_000_000, seed=5):
    """E[p_2 - p_1] in the two-auction equilibrium with K long-lived buyers and n fringe bidders per auction, uniform values."""
    rng = np.random.default_rng(seed); beta = equilibrium_bid(K, n, n, d); out = []
    for _ in range(4):
        m = N // 4; V, Z2, Z1 = rng.random((m, K)), rng.random((m, n)), rng.random((m, n))
        allb = np.concatenate([beta(V), Z2], 1); o = np.argsort(allb, 1); win = o[:, -1]
        p2 = np.take_along_axis(allb, o[:, -2:-1], 1)[:, 0]
        Vr = V.copy(); ll = win < K; Vr[np.arange(m)[ll], win[ll]] = -1.0
        p1 = np.maximum(np.sort(np.concatenate([Vr, Z1], 1), 1)[:, -2], 0.0)
        out.append(((p2 - p1).mean(), (p2 - p1).var()))
    out = np.array(out)
    return out[:, 0].mean(), np.sqrt(out[:, 1].mean() / N)


def price_paths():
    print("\n== Price paths, stationary fringe, delta = 1: E[p_2 - p_1] ==")
    uni = lambda x: x
    print("  K=1, uniform:  " + "  ".join(f"n={n}: {price_drop_K1(uni, n):+.4f}" for n in (1, 2, 3, 5, 10)))
    print("  K=1, n=1, uniform, closed form int_0^b y dF averaged over v: 1/15 =", round(1 / 15, 4))
    print("  K=1, bimodal:  " + "  ".join(f"n={n}: {price_drop_K1(bimodal, n):+.4f}" for n in (1, 2, 3, 5, 10)))
    m, se = price_drop_K1_sim(bimodal, 3)
    print(f"  K=1, bimodal, n=3, by simulation: {m:+.4f} (s.e. {se:.4f})")
    for K, n in ((2, 1), (2, 3), (3, 2)):
        m, se = price_drop_sim(K, n)
        print(f"  K={K}, n={n}, uniform, by simulation: {m:+.4f} (s.e. {se:.4f})")


def size_grid(N=2_000_000, chunks=2, seed=20261204):
    """Table "size": misallocated first objects, surplus loss and revenue loss (percent), uniform values."""
    print("\nSize of the inefficiency (percent): misallocated, surplus loss, revenue loss, (s.e. of surplus loss)")
    se_max = 0.0
    for d in (0.9, 1.0):
        for K in (2, 3, 5):
            for n2, n1 in ((1, 1), (3, 2), (1, 3), (5, 1)):
                rng = np.random.default_rng(seed); beta = equilibrium_bid(K, n2, n1, d); a = np.zeros(5)
                Phi = lambda x: x**(n1 + 1) / (n1 + 1)
                for _ in range(chunks):
                    V, Z2, Z1 = rng.random((N, K)), rng.random((N, n2)), rng.random((N, n1))
                    Re, Se = play(V, Z2, Z1, beta(V), d); Sp = planner_surplus(V, Z2, Z1, d, n1)
                    Vs = np.sort(V, 1); v1, v2, Z = Vs[:, -1], Vs[:, -2], Z2.max(1)
                    mis = (Z <= v1 - d * (Phi(v1) - Phi(v2))) != (Z < beta(v1))
                    a += [Re.mean(), Sp.mean(), (Sp - Se).mean(), mis.mean(), ((Sp - Se)**2).mean()]
                Re, Sp, g, mis, g2 = a / chunks
                se = 100 * np.sqrt(max(g2 - g * g, 0.0) / (N * chunks)) / Sp; se_max = max(se_max, se)
                print("  delta=%.1f K=%d (n2,n1)=(%d,%d):  %5.1f  %.2f  %.2f  (%.4f)" % (d, K, n2, n1, 100 * mis, 100 * g / Sp, 100 * 2 * g / (Re + 2 * g), se))
    print("  largest standard error of the surplus loss (percent): %.4f" % se_max)


if __name__ == "__main__":
    print("== One long-lived buyer: forward-looking minus myopic revenue ==")
    for d in (0.5, 5 / 6, 0.9, 1.0):
        diff = exact_K1(1, 1, d) - exact_K1(1, 1, d, forward=False)
        print(f"  n2=n1=1, delta={d:.4f}: quadrature {diff:+.6f}   closed form {d * (6 * d - 5) / 120:+.6f}")
    for (n2, n1, d) in [(3, 2, 0.9), (3, 2, 0.5), (1, 3, 0.9), (3, 1, 0.5)]:
        fw, my = exact_K1(n2, n1, d), exact_K1(n2, n1, d, forward=False)
        print(f"  (n2,n1,delta)=({n2},{n1},{d}): forward {fw:.4f}  myopic {my:.4f}  difference {fw - my:+.4f}")

    print("\n== Table: revenue, uniform values (20 million draws each) ==")
    print("  K n2 n1 delta |  R_my    R_eq    R_eff  | 100*(R_eff-R_eq)/R_eff | identity 2S-(1+delta)  (s.e. R_eq, s.e. identity)")
    for (K, n2, n1, d) in [(1, 3, 2, 0.9), (2, 3, 2, 0.9), (2, 1, 1, 0.9), (2, 5, 1, 0.9), (3, 3, 2, 0.9)]:
        r = run(K, n2, n1, d)
        extra = f"  exact R_eq {exact_K1(n2, n1, d):.4f}, exact R_my {exact_K1(n2, n1, d, forward=False):.4f}" if K == 1 else ""
        print(f"  {K} {n2:2d} {n1:2d} {d:5} | {r['R_my']:.4f}  {r['R_eq']:.4f}  {r['R_eff']:.4f} | {100 * r['gap'] / r['R_eff']:6.3f} |"
              f" {r['R_id']:.4f}  ({r['se_R']:.5f}, {r['se_id']:.5f}){extra}")
    price_paths()
    size_grid()
