from horizon_solver import *
import numpy as np
def lam(g, t, x):  # slope bound 1 - prod_{r<=t}(1-G_r(x))
    p = 1.0
    for r in range(1, t+1): p *= 1 - g.F(x)**g.n[r]
    return 1 - p
def report(g, tmax, kmax, tag):
    w = g.w; ok = True
    for t in range(1, tmax+1):
        for k in range(1, kmax+1):
            Tk = g.Tf(t,k)(w)
            if k > 1:
                gap = (g.Tf(t,k-1)(w) - Tk)
                # lower bound from the proof: delta*(T^{t-1}_{k-1}-T^{t-1}_k)*(1-G_t(U_k))
                lb = g.d*(g.Tf(t-1,k-1)(w)-g.Tf(t-1,k)(w))*(1-g.F(g.U(t,k)(w))**g.n[t]) if t>1 else 0*w
                ok &= gap.min() > 0 and (gap - lb).min() > -1e-7
            dq = np.diff(Tk)/np.diff(w)
            bound = np.array([lam(g,t,x) for x in w[1:]])
            ok &= (dq - bound).max() < 1e-6
            print(f"{tag} t={t} k={k}: T(1)={Tk[-1]:.4f} min gap T_(k-1)-T_k={'-' if k==1 else f'{gap.min():.2e}'} "
                  f"max slope={dq.max():.3f} max(slope-bound)={(dq-bound).max():.2e} min slope={dq.min():.3f}")
    print(tag, "ALL OK" if ok else "FAIL")
import sys
for n, d in [[({4:3,3:3,2:3,1:2},0.9)], [({4:2,3:6,2:2,1:4},0.8)], [({4:1,3:1,2:5,1:1},1.0)]][int(sys.argv[1])]:
    g = Game(n, d, N=81)
    report(g, 3, 4, f"uniform n={list(n.values())} d={d}")
    # 4-auction first bids
    for K in (2,3):
        print("  beta_4 K=%d:"%K, [round(float(g.beta(4,K,1.0,v)),4) for v in (0.3,0.6,0.9,1.0)], " U4(1)=%.4f L4(1)=%.4f"%(g.U(4,K)(1.0), g.L(4,K)(1.0)))
