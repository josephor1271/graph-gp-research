"""Known-teacher certificate, Task B independent review, C256."""
import numpy as np

n, rank = 256, 15
theta = 12/n
a = np.cosh(theta)-1
lam = 1-np.cos(2*np.pi*np.arange(n)/n)
low = np.minimum(np.arange(n), n-np.arange(n)) <= 7
b = lam[8]
eta, noise = .1, .1
eps = np.sqrt(eta)/(1+np.sqrt(1+eta))
def degree(cutoff):
    return int(np.ceil(np.arccosh(1/eps)/np.arccosh((2*a+2+cutoff)/(2-cutoff))))-1
m = degree(b)
arg = (2+b-2*lam)/(2-b)
residual = np.polynomial.chebyshev.chebval(arg, [0]*(m+1)+[1])/np.cosh((m+1)*np.arccosh((2*a+2+b)/(2-b)))
target = 1/(a+lam)
local = (1-residual)*target
hybrid = local.copy()
hybrid[low] = target[low]
error = np.max(abs(hybrid/target-1))
bound = (2*error/(1-error**2))**2
col = np.fft.ifft(target**2).real
corr = col/col[0]
last = np.flatnonzero((corr**2/(1+noise-corr**2)>eta)[:n//2+1])[-1]
assert (sum(low), degree(0), m, last) == (rank, 54, 12, 50)
assert np.isclose(error,.14362,atol=.00001) and np.isclose(bound,.08602,atol=.00001)
print(f"rank {rank}, b {b:.9f}, necessary pure {int(np.ceil(last/2))}, sufficient pure {degree(0)}, hybrid degree {m}, error {error:.8f}, risk bound {bound:.8f}")
