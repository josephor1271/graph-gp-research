"""Compare all training-row moment predictions with the archived action panel."""

import json, subprocess
from pathlib import Path
import numpy as np, torch
from scipy.sparse import csr_matrix, load_npz

repo = Path(__file__).resolve().parents[3]
base = repo / "results/operator_pilot/final/n5000_r12"
records = [
    json.loads(row)
    for row in subprocess.check_output(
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
print({k: sum(k in r for r in records) for k in ("actions", "checks", "fits")})
for family in ["ring", "road"]:
    if family == "ring":
        ids = np.arange(5000)
        L = csr_matrix(
            (
                np.repeat([1.0, -0.5, -0.5], 5000),
                (np.tile(ids, 3), np.r_[ids, (ids + 1) % 5000, (ids - 1) % 5000]),
            ),
            shape=(5000, 5000),
        )
        tr = torch.randperm(
            5000, generator=torch.Generator().manual_seed(751000 + 5000 + 1200000)
        ).numpy()[:1250]
    else:
        L = load_npz(base / "laplacian_5000.npz").tocsr()
        tr = np.load(base / "data_5000.npz")["train"]
    tr = np.sort(tr)
    deg = np.diff(L.indptr)

    def options(i):
        return zip(
            L.indices[L.indptr[i] : L.indptr[i + 1]],
            2 * deg[i] * L.data[L.indptr[i] : L.indptr[i + 1]],
        )

    support = L.copy()
    support.data[:] = 1
    support = (support @ support)[tr]
    mask = (support @ support.T).tocoo()
    for state, (b, c) in [
        ("initial", (-1 / (1 + np.exp(-1)), (2 / (1 + np.exp(-1))) ** 2 / 8)),
        ("stress", (-2.15, 0.9)),
    ]:
        means = []
        covs = []
        positions = []
        raw = []
        degrees = []
        for i in tr:
            loc = support.indices[
                support.indptr[len(raw)] : support.indptr[len(raw) + 1]
            ]
            loc = np.sort(loc)
            vals = np.eye(len(loc))
            pos = {x: j for j, x in enumerate(loc)}
            f = vals[pos[i]]
            weights = [0.5]
            observed = [f]
            for j, s in options(i):
                g = f + b * s * vals[pos[j]]
                weights.append(0.25 / deg[i])
                observed.append(g)
                for k, t in options(j):
                    weights.append(0.25 / deg[i] / deg[j])
                    observed.append(g + c * s * t * vals[pos[k]])
            p = np.array(weights)
            y = np.array(observed)
            m = p @ y
            Q = (p[:, None] * y).T @ y
            z = (y * y).sum(1)
            g = m @ m
            diag = [
                g * g,
                2 * (p @ z) * g + 4 * m @ Q @ m,
                (p @ z) ** 2 + 2 * (Q * Q).sum() + 4 * (p * z) @ (y @ m),
                p @ (z * z),
            ]
            raw.append(diag)
            degrees.append((g, p @ z))
            means.append(m)
            covs.append(Q - np.outer(m, m))
            positions.append(loc)
        raw = np.array(raw)
        g, v = np.array(degrees).T
        den = g @ g
        off1 = 0.0
        off2 = 0.0
        for i, j in zip(mask.row, mask.col):
            if i >= j:
                continue
            _, a, bidx = np.intersect1d(
                positions[i], positions[j], return_indices=True, assume_unique=True
            )
            m, h = means[i][a], means[j][bidx]
            ci = covs[i][np.ix_(a, a)]
            cj = covs[j][np.ix_(bidx, bidx)]
            den += 2 * (m @ h) ** 2
            off1 += 2 * (m @ cj @ m + h @ ci @ h)
            off2 += 2 * (ci * cj).sum()
        for w in [100, 256, 1024]:
            w2 = w * (w - 1)
            w3 = w2 * (w - 2)
            w4 = w3 * (w - 3)
            fourth = raw @ np.array([w4, w3, w2, w], float) / w**4
            bias = (v - g) / w
            diag = (fourth - 2 * g * (g + bias) + g * g).sum()
            total = diag + off1 / w + off2 / w**2
            pr = [
                r["actions"]["relative_error"]
                for r in records
                if "actions" in r
                and all(
                    r["actions"][k] == val
                    for k, val in dict(
                        family=family, n=5000, W=w, width=33, state=state
                    ).items()
                )
            ]
            print(
                family,
                state,
                w,
                "rms median bias-squared-share",
                np.sqrt(total / den),
                np.median(pr),
                bias @ bias / total,
                flush=True,
            )
