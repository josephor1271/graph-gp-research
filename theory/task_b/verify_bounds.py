"""Independent checks of the degree sandwich, precision solve, and coverage counterexample."""
import numpy as np
from scipy import linalg, sparse, special
from scipy.sparse.linalg import spsolve

NU, ETA = .1, .1


def cycle(n):
    eye = np.eye(n)
    return eye - (np.roll(eye, 1, axis=1)+np.roll(eye, -1, axis=1))/2


def check_cycle():
    print("n ell necessary_m sufficient_m singleton_min_m precision_mean_error")
    for n in (32, 64, 128, 256):
        ell = n/12
        a = 2*np.sinh(.5/ell)**2
        theta = np.arccosh(1+a)
        lap = cycle(n)
        shifted = lap + a*np.eye(n)
        green = linalg.solve(shifted, np.eye(n), assume_a="pos")
        gram = green @ green
        normalizer = gram[0, 0]
        k = gram/normalizer
        h = np.minimum(np.arange(n), n-np.arange(n))
        np.testing.assert_array_less(np.exp(-theta*h)-1e-11, k[:, 0])
        necessary = max(0, int(np.ceil((np.log((1+ETA)/((1+NU)*ETA))/(2*theta)-1)/2)))
        eps = np.sqrt(ETA)/(np.sqrt(1+ETA)+1)
        sufficient = int(np.ceil(np.arccosh(1/eps)/theta))-1
        # One observation at 0; evaluate the actual relative loss of the explicit approximant.
        lam = 1-np.cos(2*np.pi*np.arange(n)/n)
        oracle = k[:, 0]/(1+NU)
        floor = 1 - k[:, 0]**2/(1+NU)
        for m in range(sufficient+1):
            residual = np.cos((m+1)*np.arccos(np.clip(1-lam, -1, 1)))/np.cosh((m+1)*theta)
            eigen = ((1-residual)/(a+lam))**2/normalizer
            column = np.fft.ifft(eigen).real
            risk = (1+NU)*(column/(column[0]+NU)-oracle)**2
            if np.max((risk/floor)[1:]) <= ETA:
                break
        assert necessary <= m <= sufficient and np.max((risk/floor)[1:]) <= ETA
        # Multivertex posterior mean via sparse precision and dense covariance formulations.
        train = np.arange(0, n, 7)
        y = np.cos(np.arange(len(train)))
        diag = np.zeros(n)
        diag[train] = 1/NU
        rhs = np.zeros(n)
        rhs[train] = y/NU
        g = sparse.csr_matrix(shifted)
        precision_mean = spsolve((normalizer*(g@g)+sparse.diags(diag)).tocsc(), rhs)
        covariance_mean = k[:, train] @ linalg.solve(k[np.ix_(train, train)] +
                                                    NU*np.eye(len(train)), y, assume_a="pos")
        error = np.max(abs(precision_mean-covariance_mean))
        assert error < 1e-9
        print(n, f"{ell:.3f}", necessary, sufficient, m, f"{error:.3g}")


def check_tree():
    adj = np.zeros((6, 6))
    for i, j in [(0,1), (0,2), (1,3), (2,4), (2,5)]:
        adj[i, j] = adj[j, i] = 1
    d = adj.sum(axis=1)
    lap = np.eye(6)-adj/np.sqrt(np.outer(d, d))
    reach = (lap@lap)[3:, 0]
    obs = np.sqrt(d/d.sum())
    equilibrium = np.outer(obs, obs)
    for t, k in [("8", linalg.expm(-8*lap)), ("inf", equilibrium)]:
        influence = k[3:, 0]/np.sqrt(k[0, 0]+NU)
        residual = influence - reach*(influence@reach)/(reach@reach)
        print("tree heat", t, "summed leaf projection floor", residual@residual)
        if t == "inf":
            np.testing.assert_allclose(residual@residual, 2/255)


def check_boundary():
    n = 128
    lap = cycle(n)
    k = linalg.inv(.1*np.eye(n)+lap)
    k /= k[0, 0]
    for gap in (8, 32, 62):
        inside = np.arange(1, gap+1)
        outside = np.setdiff1d(np.arange(n), inside)
        def information(s):
            cross = k[np.ix_(s, inside)]
            return np.sum(cross*linalg.solve(k[np.ix_(s, s)], cross, assume_a="pos"), axis=0)
        edge_info = information([0, gap+1])
        np.testing.assert_allclose(information(outside), edge_info, atol=1e-12)
        print("M1 gap", gap, "mean information (noiseless)", edge_info.mean())


def check_relative_bound():
    # Whitened truth I; an extremal 2x2 compression attains the claimed constant.
    lo, hi = .4, 2.5
    t = 2*lo*hi/(lo+hi)
    b = np.sqrt((t-lo)*(hi-t))
    example = np.array([[lo+hi-t, b], [b, t]])
    np.testing.assert_allclose(np.linalg.eigvalsh(example), [lo, hi])
    np.testing.assert_allclose((b/t)**2, (hi-lo)**2/(4*lo*hi))


def check_heat_length():
    for t in (4, 16, 64):
        n = 4*t + 32
        h = int(np.sqrt(t))
        lam = 1 - np.cos(2*np.pi*np.arange(n)/n)
        column = np.fft.ifft(np.exp(-t*lam)).real
        corr = column[h]/column[0]
        # Independent two-sided Poisson walk on the infinite line, periodized.
        images = n*np.arange(-2, 3)
        periodized = special.ive(abs(h+images), t).sum()/special.ive(abs(images), t).sum()
        np.testing.assert_allclose(corr, periodized)
        print("heat t,h", t, h, "normalized covariance", corr)


def check_fractional_matern():
    # Average the heat coefficients under the gamma mixture, independently of the true spectrum.
    alpha, a, m = 1.5, .5, 4
    nodes, weights = special.roots_genlaguerre(48, alpha/2-1)
    coeff = special.ive(np.arange(m+1)[:, None], nodes[None, :]/a) @ weights / special.gamma(alpha/2)
    coeff[1:] *= 2
    lam = np.linspace(0, 2, 301)
    true = (a/(a+lam))**(alpha/2)
    q = np.polynomial.chebyshev.chebval(1-lam, coeff)
    tail = 1-coeff.sum()
    np.testing.assert_allclose(np.max(abs(true-q)), tail, atol=1e-12)
    print("fractional Matern alpha=1.5, degree 4 absolute root tail", tail)


if __name__ == "__main__":
    check_cycle()
    check_relative_bound()
    check_tree()
    check_boundary()
    check_heat_length()
    check_fractional_matern()

