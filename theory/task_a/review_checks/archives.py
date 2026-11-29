"""Rebuild the twelve historical traffic checkpoint scores from saved feature factors."""

from pathlib import Path
import csv, math
import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.special import expit

p = Path(__file__).resolve().parents[3] / "results/traffic/heldout"
d = np.load(p / "data.npz")
ids = np.r_[d["train"], d["test"]]
with (p / "rows.csv").open() as fh:
    rows = list(csv.DictReader(fh))
torch.set_num_threads(1)
field = [
    "kernel_nll",
    "oracle_rmse",
    "oracle_nlpd",
    "latent_var_min",
    "latent_var_mean",
    "latent_var_max",
]
errs = []
for arm in "CH":
    for seed in (101, 202):
        matrices = [
            v.to_dense().numpy()[ids]
            for v in torch.load(p / f"walks_{arm}_{seed}.pt", weights_only=True)[
                "matrices"
            ]
        ]
        for g, k in enumerate(d["indices"]):
            s = torch.load(p / f"fit_{k}_{arm}_{seed}.pt", weights_only=True)["model"]
            row = next(
                r
                for r in rows
                if (r["arm"], int(r["feature_seed"]), int(r["index"])) == (arm, seed, k)
            )
            noise = np.logaddexp(
                0, float(s["likelihood.noise_covar.raw_noise"])
            ) + float(s["likelihood.noise_covar.raw_noise_constraint.lower_bound"])
            beta = 2 * expit(s["covar_module.raw_beta"].item())
            sig = np.logaddexp(0, s["covar_module.raw_sigma_f"].item())
            F = sum(
                sig * (-beta / 2) ** l / math.factorial(l) * A
                for l, A in enumerate(matrices)
            )
            X = F[:250]
            Q = F[250:]
            C = np.linalg.cholesky(X @ X.T + noise * np.eye(250))
            y = solve_triangular(C, d["y"][g], lower=True)
            v = solve_triangular(C, X @ Q.T, lower=True)
            var = (Q * Q).sum(1) - (v * v).sum(0)
            e = (v.T @ y - d["yt"][g]) ** 2
            nll = (y @ y + 2 * np.log(np.diag(C)).sum()) / 500 + np.log(2 * np.pi) / 2
            out = [
                nll,
                d["std"][g] * e.mean() ** 0.5,
                np.mean(np.log(2 * np.pi * (var + noise)) + e / (var + noise)) / 2,
                var.min(),
                var.mean(),
                var.max(),
            ]
            errs.append(np.abs(np.array(out) - [float(row[f]) for f in field]))
            if arm == "C" and seed == 101 and g == 0:
                print(out)
print("max absolute across", len(errs), "rows", dict(zip(field, np.max(errs, axis=0))))
assert len(errs) == 12 and np.max(errs) < 1e-10
