from horizon_solver import *
g = Game({3:3,2:3,1:2}, 0.9)
T2, V2 = g.Tf(2,2), g.Tf(2,1)
print("v, V2, T2, L3, beta3, U3  (paper Table 2)")
for v in [0.3,0.6,0.9,1.0]:
    print(v, round(float(V2(v)),4), round(float(T2(v)),4), round(float(g.L(3,2)(v)),4), round(float(g.beta(3,2,1.0,v)),4), round(float(g.U(3,2)(v)),4))
