"""Algebra check for exact block Fisher information and support coverage on cycles."""
import json
import numpy as np


def balanced(total, count):
    q, r = divmod(total, count)
    return np.r_[np.full(r, q + 1), np.full(count-r, q)]


def fisher_for_gaps(degree, gaps, n_repeats):
    gaps = np.tile(np.asarray(gaps), n_repeats)
    n = gaps.sum()
    obs = np.r_[0, np.cumsum(gaps[:-1])]
    dist = np.abs(obs[:, None] - obs)
    dist = np.minimum(dist, n - dist)
    radius = 2 * degree
    coverage = np.minimum(abs(np.arange(n)[:, None]-obs),
                          n-abs(np.arange(n)[:, None]-obs)).min(axis=1)
    t = 2 * np.pi * np.arange(n) / n
    basis = np.stack([np.cos(j*(np.pi-t)) - (-1)**j
                      for j in range(1,degree+1)])
    beta = 2/(1+np.exp(-1.0))
    a = np.zeros(degree)
    a[:2] = [-beta/2 + beta**2/4,beta**2/16]
    root = 1 + a@basis
    signal = np.logaddexp(0,1)**2
    noise = np.log(2) + 1e-4
    spectrum = signal * root**2
    derivs = np.vstack((2*signal*root*basis, spectrum, np.full(n,noise)))
    noisy_lags = np.fft.ifft(spectrum + noise).real
    deriv_lags = np.fft.ifft(derivs, axis=1).real
    # Verify the structural envelope, then omit its forced-zero entries
    # to avoid spurious dense couplings from FFT rounding.
    all_lags = np.minimum(np.arange(n), n - np.arange(n))
    assert np.max(abs(noisy_lags[all_lags > radius])) < 1e-12
    ignored = dist > radius
    B = noisy_lags[dist]
    B[ignored] = 0
    dB = deriv_lags[:, dist]
    dB[:, ignored] = 0
    inv_chol = np.linalg.inv(np.linalg.cholesky(B))
    W = (inv_chol @ dB @ inv_chol.T).reshape(len(dB),-1)
    vals = np.linalg.eigvalsh(W @ W.T / 2)
    rank = int((vals > vals.max()*1e-12).sum())
    return dict(n=int(n),m=len(obs),covered=float(np.mean(coverage <= radius)),
                active=float(np.mean(coverage <= degree)),
                rank=rank,min_eig=float(vals[0]),max_eig=float(vals[-1]))


for d in (2,4):
    D = 2*d
    diverse_gaps = np.column_stack((np.arange(1,D+1),np.full(D,2*D+1))).ravel()
    total = diverse_gaps.sum()
    lag = (D+2)//2
    equal_gaps = np.column_stack((np.full(D,lag),balanced(total-lag*D,D))).ravel()
    cases = dict(singleton=balanced(total,2*D),equal_lag=equal_gaps,diverse=diverse_gaps)
    for label, gaps in cases.items():
        out = fisher_for_gaps(d,gaps,8)
        assert out["covered"] == 1
        assert out["rank"] == dict(singleton=1,equal_lag=2,diverse=d+2)[label]
        print(json.dumps(dict(degree=d,mask=label,**out)))
