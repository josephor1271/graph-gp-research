"""Check the four ring predictors with an independently enumerated walk law."""

from fractions import Fraction as Q
import numpy as np

rng = np.random.default_rng(462783)
S = [0, 1, 6, 11]
U = np.array([j for j in range(16) if j not in S])
I = np.eye(16)
L = I - (np.roll(I, 1, 1) + np.roll(I, -1, 1)) / 2
p = [Q(1, 2), Q(1, 4), Q(1, 4)]
z = np.array([[1, 0], [-3, 0], [1, 4]], object)
for coupled in [False, True]:
    total = Q(0)
    for j, x in enumerate(z):
        for k, q in enumerate(z[:, ::-1]):
            prob = (int(j == k) if coupled else p[k]) * p[j]
            total += prob * Q(2 * int(x @ q) ** 2, int(1 + x @ x) ** 2)
    print("two-vertex coupled", coupled, total)
roots = (
    np.array(
        [[1, -1 / (1 + np.exp(-1)), (2 / (1 + np.exp(-1))) ** 2 / 8], [1, -2.15, 0.9]]
    )
    * np.array([np.logaddexp(0, 1), 1.5])[:, None]
)


def paths(i):
    atoms = [(0.5, I[i], 0 * I[i], 0 * I[i])]
    for j in np.flatnonzero(L[i]):
        load = 6 * L[i, j]
        atoms.append((1 / 12, I[i], load * I[j], 0 * I[i]))
        for k in np.flatnonzero(L[j]):
            atoms.append((1 / 36, I[i], load * I[j], 6 * load * L[j, k] * I[k]))
    return np.array([r[0] for r in atoms]), np.array([r[1:] for r in atoms])


p, t = paths(0)
N = 8192
for W in [100, 256, 1024]:
    maps = {}
    changes = [[] for _ in range(4)]
    fixed = [[] for _ in range(4)]
    for batch in range(N // 128):
        counts = rng.multinomial(W, p, size=(128, 16))
        candidates = []
        for r, (a, b, c) in enumerate(roots):
            F = a * I + b * L + c * (L @ L)
            atoms = np.array(
                [np.einsum("ajk,j->ak", paths(i)[1], (a, b, c)) for i in range(16)]
            )
            Z = np.einsum("bna,nak->bnk", counts, atoms) / W
            C = np.array(
                [
                    (p[:, None] * (row - F[i])).T @ (row - F[i])
                    for i, row in enumerate(atoms)
                ]
            )
            X = F[S]
            z = Z[:, S]
            for nu in (0.05, np.log(2) + 0.0001):
                B = X @ X.T + nu * np.eye(4)
                Bs = z @ z.transpose(0, 2, 1) + nu * np.eye(4)
                Bm = B + np.diag(C[S].trace(axis1=1, axis2=2)) / W
                chol = np.linalg.cholesky(B)
                A = np.linalg.solve(B, X @ F[U].T).T
                Am = np.linalg.solve(Bm, X @ F[U].T).T
                Az = np.linalg.solve(Bs, z @ Z[:, U].transpose(0, 2, 1)).transpose(
                    0, 2, 1
                )
                Ah = np.linalg.solve(Bs, z @ F[U].T).transpose(0, 2, 1)

                # Direct expected squared error via the independent latent vector u and observation noise.
                def err(P):
                    return np.sum((P @ X - F[U]) ** 2, axis=-1).mean(axis=-1) + nu * (
                        P**2
                    ).sum(axis=-1).mean(axis=-1)

                baseline = err(A)
                weights = np.linalg.solve(Bs, z).transpose(0, 2, 1) @ chol
                v = (weights * (np.mean(C[U], axis=0) @ weights)).sum(axis=(-2, -1)) / W
                gap = err(Az) - err(Ah) - v
                row = np.stack(
                    [
                        np.broadcast_to(vv, (128,))
                        for vv in (
                            baseline,
                            err(Am) - baseline,
                            err(Ah) - baseline,
                            v,
                            err(Az) - baseline,
                            gap,
                        )
                    ],
                    axis=1,
                )
                maps.setdefault((r, nu), []).append(row)
                candidates.append(([B, Bm, Bs, Bs], [A, Am, Az, Ah]))
        if W == 100:
            Btrue = candidates[2][0][0]
            y = rng.normal(size=(128, 4)) @ np.linalg.cholesky(Btrue).T
            target = y @ candidates[2][1][0].T
            for arm in range(4):
                loss = []
                score = []
                for blocks, arms in candidates:
                    B = blocks[arm]
                    A = arms[arm]
                    chol = np.linalg.cholesky(B)
                    v = np.linalg.solve(chol, y[..., None])
                    score.append(
                        2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
                        + (v * v).sum(axis=(-2, -1))
                    )
                    loss.append(
                        (((A @ y[..., None])[..., 0] - target) ** 2).mean(axis=-1)
                    )
                best = np.argmin(score, axis=0)
                sub = np.array(loss)[best, np.arange(128)]
                fixed[arm].extend(loss[2])
                changes[arm].extend(sub - loss[2])
    for key, rows in maps.items():
        val = np.concatenate(rows)
        print(
            W,
            key,
            "means",
            val.mean(0).round(7),
            "SE",
            (val.std(axis=0, ddof=1) / np.sqrt(N)).round(7),
            flush=True,
        )
    if W == 100:
        for j, vs in enumerate(changes):
            print(
                "refit",
                j,
                np.mean(fixed[j]),
                np.mean(vs),
                np.std(vs, ddof=1) / np.sqrt(N),
            )
