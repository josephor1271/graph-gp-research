"""Sparse Gaussian marginal likelihood for integer-power graph Matérn priors."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def prior_factor(L, h):
    shifted = L + sp.eye(L.shape[0], format="csc") * np.exp(h)
    return shifted, splu(shifted, permc_spec="MMD_AT_PLUS_A")


def covariance(factor, power, scale, rhs):
    for _ in range(power):
        rhs = factor.solve(rhs)
    return scale * rhs


def posterior(L, train, y, params, power, mean_only=False, fill=None):
    """Use det(K_oo+vI)=v^m det(P)/det(Q); complete the quadratic at its mode."""
    s, h, v = params
    scale, noise = np.exp(s), np.exp(v)
    shifted = L + sp.eye(L.shape[0], format="csc") * np.exp(h)
    Q = (shifted if power == 1 else shifted @ shifted) / scale
    mask = np.zeros(L.shape[0])
    mask[train] = 1 / noise
    system = (Q + sp.diags(mask)).tocsc()
    factor = splu(system, permc_spec="MMD_AT_PLUS_A")
    rhs = np.zeros_like(mask)
    rhs[train] = y / noise
    mean = factor.solve(rhs)
    if mean_only:
        return mean
    base = splu(shifted, permc_spec="MMD_AT_PLUS_A")
    if fill is not None:
        fill.update(prior_nnz=shifted.nnz, prior_factor_nnz=base.L.nnz+base.U.nnz,
                    posterior_nnz=system.nnz, posterior_factor_nnz=factor.L.nnz+factor.U.nnz)
    prior_logdet = power * np.log(np.abs(base.U.diagonal())).sum() - len(mask) * s
    logdet = np.log(np.abs(factor.U.diagonal())).sum() - prior_logdet + len(train) * v
    quadratic = np.sum((y - mean[train])**2) / noise + mean @ (Q @ mean)
    nll = .5 * (np.log(2 * np.pi) + (logdet + quadratic) / len(train))
    return nll, mean, base


def gradient(objective, x):
    delta = 1e-5 * np.eye(len(x))
    return np.array([(objective(x + d) - objective(x - d)) / 2e-5 for d in delta])
