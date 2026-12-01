import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import PchipInterpolator

class Game:
    """n: dict t->n_t ; F,f callables on [0,1]; delta."""
    def __init__(s, n, delta, F=lambda v: v, f=lambda v: np.ones_like(v)+0*v, N=241, wmin=0.03):
        s.n, s.d, s.F, s.f = n, delta, F, f
        s.w = np.linspace(wmin, 1.0, N)
        s.T = {}      # (t,k) -> interpolant of top-type payoff
        s.sol = {}    # (t,k) -> list of dense inverse solutions phi(b; w_i)
    def Tf(s, t, k):
        if t == 0: return lambda v: 0.0*np.asarray(v, float)
        if (t, k) not in s.T: s.build(t, k)
        return s.T[(t, k)]
    def U(s, t, k): return lambda v: v - s.d*s.Tf(t-1, k)(v)
    def L(s, t, k): return lambda v: v - s.d*s.Tf(t-1, k-1)(v)
    def interp(s, vals):
        p = PchipInterpolator(np.r_[0, s.w], np.r_[0, vals])
        return lambda v: p(np.clip(v, 0, 1))
    def solve(s, t, k, w, bmin=None, b0=None):
        U, L, n, F, f = s.U(t, k), s.L(t, k), s.n[t], s.F, s.f
        def rhs(b, y):
            v = y[0]
            num = F(v)*n*f(b)*max(U(v)-b, 0.0)
            den = (k-1)*f(v)*F(b)*max(b-L(v), 1e-300)
            return [num/den, F(b)**n * F(v)**(k-1)]
        b0 = float(U(w)) if b0 is None else b0; bmin = bmin or 0.02*b0
        def thin(b, y): return (U(y[0])-L(y[0])) - 1e-5*b   # band numerically degenerate: stop
        thin.terminal = True
        if thin(b0, [w]) <= 0:   # band degenerate at the top already: beta ~ U, skip the ODE
            class R: pass
            r = R(); r.t = np.array([b0]); r.y = np.array([[w],[0.0]])
            r.tail = quad(lambda m: F(m)**n * F(m*w/b0)**(k-1), 0, b0)[0]
            return r, b0
        r = solve_ivp(rhs, [b0, bmin], [w, 0.0], method='LSODA', rtol=1e-10, atol=1e-13, dense_output=True, events=thin)
        # tail below the stopping bid: beta(v) ~ v*(b_end/v_end) there (band width negligible)
        be, ve = r.t[-1], r.y[0, -1]
        r.tail = quad(lambda m: F(m)**n * F(m*ve/be)**(k-1), 0, be)[0]
        return r, b0
    def build(s, t, k):
        vals = np.zeros_like(s.w)
        if k == 1 or t == 1:
            for i, w in enumerate(s.w):
                if t == 1:
                    vals[i] = quad(lambda z: s.F(z)**(s.n[1]+k-1), 0, w)[0]/s.F(w)**(k-1)
                else:
                    b = float(s.U(t, 1)(w))
                    vals[i] = s.d*s.Tf(t-1, 1)(w) + quad(lambda z: s.F(z)**s.n[t], 0, b)[0]
        else:
            sols = []
            for i, w in enumerate(s.w):
                r, b0 = s.solve(t, k, w)
                # accumulator integrates downward: I(bmin) = -int_{bmin}^{b0}; tail below bmin negligible
                vals[i] = s.d*s.Tf(t-1, k)(w) + (-r.y[1, -1] + r.tail)/s.F(w)**(k-1)
                sols.append((r, b0))
            s.sol[(t, k)] = sols
        s.T[(t, k)] = s.interp(vals)
        s.T[(t, k)].vals = vals
    def beta(s, t, k, w, v):
        """bid of type v in (t,k,w): invert phi."""
        r, b0 = s.solve(t, k, w)
        bs = np.linspace(r.t[-1], b0, 20001); vs = r.sol(bs)[0]
        return np.interp(v, vs, bs)
