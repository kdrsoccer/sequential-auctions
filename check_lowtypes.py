"""Low types in the game with an uncertain number of rivals (Appendix, Lemma on low types).

For K = 3, uniform values and the leading example, prints the position of the bid within
the band, (bid - lower edge) / (upper edge - lower edge), its minimum, and its value at a
low type against n_2 / (n_2 + K - 2 + theta).  Runs in a few seconds.
"""
import numpy as np
import check_disclosure as c

d, n3, n2, n1, K = 0.9, 3, 3, 2, 3
c.set_params(d, n3, n2, n1, K_=K)
C = lambda k, v: v**(n1 + 1) / (n1 + k)
ok = True
for w, pi in ((0.9, 0.0), (0.9, 0.2), (0.9, 0.6), (0.5, 0.05), (1.0, 0.0), (1.0, 0.2)):
    (bs, ph), _, u = c.solve_mix(w, pi)
    v, b = np.asarray(ph), np.asarray(bs)
    th = (1 - pi) * v / (pi * w + (1 - pi) * v)
    sg = (K - 1) * th / (K - 2 + th)
    L = v - d * ((1 - sg) * C(K - 2, v) + sg * C(K - 1, v))
    U = v - d * ((1 - th) * C(K - 1, v) + th * C(K, v))
    frac = (b - L) / (U - L)
    keep = (v > 2e-2) & (v < 0.999 * w)
    vv, ff, pp = v[keep], frac[keep], (n2 / (n2 + K - 2 + th))[keep]
    j = np.argmin(vv)
    ok &= ff.min() > 0.4 and abs(ff[j] - pp[j]) < 2e-3
    print(f"w={w} pi={pi}: min fraction {ff.min():.3f}; at v={vv[j]:.3f}: {ff[j]:.3f} (limit formula {pp[j]:.3f})")
print("OK" if ok else "CHECK FAILED")
