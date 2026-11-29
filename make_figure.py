#!/usr/bin/env python3
"""Generate fig_band.pdf (Figure 1): equilibrium first-auction bids and the band [L, U].
Uniform values, K=2, n1=2, delta=0.9, n2 in {1, 3, 10}.  Requires numpy, scipy, matplotlib."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

d, K, n1 = 0.9, 2, 2
L = lambda v: v - d * v**(n1 + 1) / (K - 1 + n1)
U = lambda v: v - d * v**(n1 + 1) / (K + n1)

fig, ax = plt.subplots(figsize=(5.6, 3.5))
v = np.linspace(0.5, 1.0, 400)
ax.fill_between(v, L(v), U(v), color="0.85", label="band $[L,U]$")
for n2, ls in ((1, ":"), (3, "-"), (10, "--")):
    sol = solve_ivp(lambda b, s: [n2 * s[0] * (U(s[0]) - b) / ((K - 1) * b * (b - L(s[0])))],
                    [U(1.0), 0.40], [1.0], method="Radau", rtol=1e-9, atol=1e-12, dense_output=True)
    b = np.linspace(0.40, U(1.0), 4000)
    vv = sol.sol(b)[0]
    keep = vv >= 0.5
    ax.plot(vv[keep], b[keep], color="k", ls=ls, lw=1.0, label=rf"$\beta$, $n_2={n2}$")
ax.set_xlim(0.5, 1.0); ax.set_ylim(0.45, 0.80)
ax.set_xlabel("value $v$"); ax.set_ylabel("first-auction bid")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig("fig_band.pdf")
