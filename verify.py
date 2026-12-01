"""Checks for the cyclic identity and Eq. (7.8) coefficient.
Requires Python 3, NumPy and SciPy. Analytic proof is in main.tex.
"""
import math
import numpy as np
from scipy.special import gammaln, beta

cases = 0
for p in [2, 3, 4, 5, 8, 12]:
    for a in [.1, .25, .5, 1., 2., 4.]:
        B = math.exp(p*gammaln(a+1)-gammaln(p*a+1))
        C = math.exp((p-1)*gammaln(a+1)+gammaln(2*a+1)
                     -gammaln((p+1)*a+1)-math.log(2))
        Calt = (math.exp((p-1)*gammaln(a+1)-gammaln((p-1)*a))
                *0.5*beta((p-1)*a,2*a+1))
        k = C*B**(-1-1/p)*math.gamma(2+1/p)
        ksrc = math.exp(gammaln(1/p)+gammaln(2*a)
                        +(1+1/p)*gammaln(p*a)-(1-1/p)*math.log(p*a)
                        -2*gammaln(a)-gammaln((p+1)*a))
        assert math.isclose(C,Calt,rel_tol=2e-13)
        assert math.isclose(k,ksrc,rel_tol=2e-13)
        cases += 1
print("CONSTANT/BETA CHECK",cases)
rng = np.random.default_rng(20261201)
count = 0
for p in range(2,9):
    for n in [2*p+1,2*p+3,4*p+1]:
        for _ in range(100):
            x = [2**int(v) for v in rng.permutation(n)]
            T = [sum(x[(i-j)%n] for j in range(p)) for i in range(n)]
            direct = sum(all(T[i]<T[(i-j)%n] for j in range(1,n-p+1))
                         for i in range(n))
            by_rank = sorted(range(n),key=lambda i:T[i])
            rank = 1+sum(all((j-i)%n in range(1,p) for j in by_rank[:r])
                         for r,i in enumerate(by_rank[1:p],1))
            linear = 0
            for i in range(n):
                rot = [x[(i-n+1+j)%n] for j in range(n)]
                s = [sum(rot[j:j+p]) for j in range(n-p+1)]
                linear += s[-1] < min(s[:-1])
            assert direct==rank==linear
            count += 1
print("CYCLIC/RANK CHECK",count)
