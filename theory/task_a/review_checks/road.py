"""Replay saved road endpoints and integrate independent test walks at fixed training features."""

import json, subprocess
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from scipy.linalg import solve

repo = Path(__file__).resolve().parents[3]
base = repo / "results/operator_pilot/final/n1000_r12"
a = load_npz(base / "laplacian_1000.npz").tocsr()
a.sort_indices()
d = np.diff(a.indptr)
sq = (a @ a).toarray()
n = len(d)
eye = np.eye(n)
L = a.toarray()
H = 2 * d[:, None] * L**2
ids = np.load(base / "data_1000.npz")
tr, te = ids["train"], ids["test"]
raw = np.load(base / "regimes.npz")["observations"]
records = [
    json.loads(line)
    for line in subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "show",
            "8a89675:evidence/operator-pilot/measurements.jsonl",
        ],
        text=True,
    ).splitlines()
]
fits = [r["fits"] for r in records if "fits" in r]


def score(F, Q, noise, y, shift=0):
    z = F[tr]
    w = z.T @ solve(
        z @ z.T + np.diag(np.broadcast_to(shift, (len(tr),)) + noise),
        y[tr],
        assume_a="pos",
    )
    return w, Q[te] @ w


for W in [100, 1024]:
    m1 = np.zeros_like(L)
    m2 = np.zeros_like(L)
    # Replay every draw, including the unused transition following the final deposit.
    for i in range(n):
        rng = np.random.default_rng(217101 + i + i // 250)
        for _ in range(W):
            v = i
            load = 1
            for t in range(3):
                if t == 1:
                    m1[i, v] += load
                if t == 2:
                    m2[i, v] += load
                if rng.random() < 0.5:
                    break
                slot = a.indptr[v] + rng.integers(d[v])
                load *= 2 * d[v] * a.data[slot]
                v = a.indices[slot]
    for regime, obs in zip("HM", raw):
        y = (obs - obs[tr].mean()) / obs[tr].std()
        scale = obs[tr].std()
        for fit in fits:
            if fit["regime"] != regime or not (
                fit["method"] == "Cheb" or (fit["method"] == "Walk" and fit["W"] == W)
            ):
                continue
            p = fit["final"]
            a2 = p["covar_module.base_kernel.a2"]
            sig = np.logaddexp(0, p["covar_module.raw_outputscale"])
            b = sig * (p["covar_module.base_kernel.a1"] - 4 * a2)
            c = sig * 2 * a2
            X = sig * eye + b * L + c * sq
            Z = sig * eye + (b * m1 + c * m2) / W
            # Expected squared norm of the random, nonconstant part of a single walk.
            second = H @ (
                b * b * np.ones(n) + 2 * b * c * np.diag(L) + c * c * H.sum(1)
            )
            shift = (second - ((b * L + c * sq) ** 2).sum(1)) / W
            nu = fit["noise"]
            _, exact = score(X, X, nu, y)
            _, shifted = score(X, X, nu, y, shift[tr])
            w, full = score(Z, Z, nu, y)
            hybrid = X[te] @ w
            Aw = L @ w
            va = (
                H @ (b * b * w * w + 2 * b * c * w * Aw + c * c * (H @ (w * w)))
                - (b * Aw + c * (L @ Aw)) ** 2
            ) / W
            mse = lambda est: scale**2 * np.mean((est - y[te]) ** 2)
            scores = np.sqrt(
                [
                    mse(exact),
                    mse(shifted),
                    mse(hybrid),
                    mse(hybrid) + scale**2 * va[te].mean(),
                    mse(full),
                ]
            )
            print(
                regime,
                W,
                fit["method"],
                "exact mean hybrid sqrt-E-fresh-MSE full",
                np.round(scores, 9),
                "test var",
                scale**2 * va[te].mean(),
                flush=True,
            )
            assert (
                abs(scores[0 if fit["method"] == "Cheb" else -1] - fit["exact_rmse"])
                < 1e-10
            )
            if fit["method"] == "Walk":
                rng = np.random.default_rng(281123 + W)
                simulated = np.zeros(1024)
                evaluated = []
                for i in te:
                    probs = [0.5]
                    vals = [sig * w[i]]
                    for slot in range(a.indptr[i], a.indptr[i + 1]):
                        j = a.indices[slot]
                        s = 2 * d[i] * a.data[slot]
                        mid = sig * w[i] + b * s * w[j]
                        probs.append(0.25 / d[i])
                        vals.append(mid)
                        for other in range(a.indptr[j], a.indptr[j + 1]):
                            k = a.indices[other]
                            t = 2 * d[j] * a.data[other]
                            probs.append(0.25 / d[i] / d[j])
                            vals.append(mid + c * s * t * w[k])
                    probs = np.array(probs)
                    vals = np.array(vals)
                    smp = rng.multinomial(W, probs, size=1024) @ vals / W
                    simulated += (scale * (smp - y[i])) ** 2 / len(te)
                    evaluated.append(
                        (probs @ vals, probs @ ((vals - probs @ vals) ** 2) / W)
                    )
                np.testing.assert_allclose(
                    np.array(evaluated)[:, 0], hybrid, atol=1e-12
                )
                np.testing.assert_allclose(
                    np.array(evaluated)[:, 1], va[te], atol=1e-12
                )
                print(
                    "fresh test 1024 banks: sqrt-mean-mse, rmse quantiles",
                    np.sqrt(simulated.mean()),
                    np.quantile(np.sqrt(simulated), [0.025, 0.975]),
                    flush=True,
                )
