"""Independent cycle necessity and road projection/attainability checks from the review."""

import numpy as np
from scipy import sparse, linalg, optimize
from scipy.sparse.csgraph import shortest_path
from pathlib import Path

for n in (32, 64, 128, 256):
    theta = 12 / n
    hs = np.arange(n // 2 + 1)

    def line(h):
        h = np.abs(h)
        return (1 + h * np.tanh(theta)) * np.exp(-theta * h)

    cor = sum(line(hs + n * j) for j in range(-8, 9))
    cor /= cor[0]
    bad = hs[(cor**2 / (1.1 - cor**2)) > 0.1]
    print(
        "cycle",
        n,
        "last informative distance",
        max(bad),
        "necessary degree",
        (max(bad) + 1) // 2,
    )
L = sparse.load_npz(
    Path(__file__).resolve().parents[2]
    / "results/operator_pilot/final/n36_r12/laplacian_36.npz"
).toarray()
L = (L + L.T) / 2
n = len(L)
order = np.lexsort(
    (
        np.arange(n),
        shortest_path((L != 0).astype(float), directed=False, unweighted=True)[14],
    )
)
U, S = order[:-9], order[-9:]
G = linalg.inv(L + 0.04 * np.eye(n))
K = G @ G
K /= np.mean(K.diagonal())
B = K[np.ix_(S, S)] + 0.1 * np.eye(len(S))
C = linalg.cholesky(B, lower=True)
W = linalg.solve(B, K[np.ix_(S, U)]).T
M = W @ C
s2 = K.diagonal()[U].mean() - (M * M).sum() / len(U)
for m in [1, 2, 3, 4, 5, 6, 7, 8]:
    polys = [np.linalg.matrix_power(np.eye(n) - L, j) for j in range(2 * m + 1)]
    basis = linalg.orth(
        np.concatenate([z[np.ix_(U, S)] for z in polys], axis=1), rcond=1e-11
    )
    floor = np.linalg.norm(M - basis @ (basis.T @ M)) ** 2 / len(U)

    def loss(coeff):
        F = sum(a * z for a, z in zip(coeff, polys))
        X = F[S]
        A = linalg.solve(X @ X.T + 0.1 * np.eye(len(S)), X @ F[U].T).T
        return ((A - W) @ C).ravel()

    fit = optimize.least_squares(
        loss, np.ones(m + 1), ftol=1e-11, xtol=1e-11, gtol=1e-11
    )
    print(
        "road",
        m,
        basis.shape[1],
        floor,
        2 * fit.cost / len(U),
        s2,
        fit.x if m in (5,) else "",
    )
