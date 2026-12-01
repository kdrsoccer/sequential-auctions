# Non-log-concave F with a fat band: log-F contraction vs the value-space bound of Lemma 3(ii)
from horizon_solver import *
from scipy.integrate import cumulative_trapezoid
x = np.linspace(0,1,40001)
dens = 0.05 + 6.0/(1+np.exp(-(x-0.6)/0.01))
cdf = cumulative_trapezoid(dens, x, initial=0); Z = cdf[-1]
F = lambda v: np.interp(v, x, cdf/Z); f = lambda v: np.interp(v, x, dens/Z)
r = F(x[1:])/f(x[1:]); print("F/f nondecreasing?", bool((np.diff(r) >= -1e-12).all()))
for k, n in [(2,{2:1,1:1}), (3,{2:2,1:1})]:
    g = Game(n, 1.0, F=F, f=f, N=41, wmin=0.2)
    for w, w2 in [(0.55,0.6),(0.58,0.62),(0.6,0.61),(0.6,0.65),(0.62,0.7),(0.7,0.9),(0.4,0.6),(0.9,1.0)]:
        r1,b1 = g.solve(2,k,w); r2,b2 = g.solve(2,k,w2)
        bs = np.linspace(max(r1.t[-1], r2.t[-1]), b1, 6000)
        p1, p2 = r1.sol(bs)[0], r2.sol(bs)[0]
        d = np.log(F(p2)) - np.log(F(p1))
        dl = d/(np.log(F(w2)) - np.log(F(w)))
        print(f"k={k} w={w} w'={w2}: logF ratio in [{dl.min():.4f},{dl.max():.4f}]  value ratio max={((p2-p1)/(w2-w)).max():.3f}  monotone in b: {np.diff(d).min() > -1e-8}")
