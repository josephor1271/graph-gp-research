"""Read-only local action check and fixed-endpoint rescoring on saved PR #23 inputs."""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
from scipy.sparse import diags, eye, load_npz
from verify_moments import paths
from verify_risk import ROOTS, diag_error_coefficients


def compare(directory):
    lap = load_npz(directory / "laplacian_5000.npz")
    with np.load(directory / "data_5000.npz") as data:
        train = data["train"]
    selected = np.random.default_rng(2305).choice(train, 32, replace=False)
    train_set = set(train)
    rows = [list(zip(lap.indices[a:b], lap.data[a:b]))
            for a, b in zip(lap.indptr[:-1], lap.indptr[1:])]

    for name, coef in ROOTS.items():
        @lru_cache(maxsize=None)
        def moments(start):
            outcomes = list(paths(rows, start, 2, Q(1, 2)))
            ids = np.unique([i for _, _, steps in outcomes for i, _ in steps if i >= 0])
            index = {node: j for j, node in enumerate(ids)}
            p = np.array([float(prob) for prob, _, _ in outcomes])
            scores = np.zeros((len(p), len(ids)))
            for k, (_, _, steps) in enumerate(outcomes):
                for c, (i, weight) in zip(coef, steps):
                    if i >= 0:
                        scores[k, index[i]] += c*float(weight)
            mu = p @ scores
            x = scores - mu
            cov = (x.T * p) @ x
            return ids, mu, cov, diag_error_coefficients(mu, cov, p, scores)

        errors, signals = [], []
        for i in selected:
            ids, mu, cov, diagonal = moments(i)
            coeffs = diagonal.copy()
            signal = (mu @ mu)**2
            reachable = set(ids)
            for _ in range(2):
                reachable.update({dst for src in reachable for dst, _ in rows[src]})
            for j in (reachable & train_set) - {i}:
                other, m, c, _ = moments(j)
                _, a, b = np.intersect1d(ids, other, assume_unique=True, return_indices=True)
                ci, cj = cov[np.ix_(a, a)], c[np.ix_(b, b)]
                coeffs[0] += mu[a] @ cj @ mu[a] + m[b] @ ci @ m[b]
                coeffs[1] += np.sum(ci*cj)
                signal += (mu[a] @ m[b])**2
            errors.append(coeffs)
            signals.append(signal)
        for w in (100, 256, 1024):
            energy = np.array(errors) @ (1/w, 1/w**2, 1/w**3)
            total = np.sum(signals)
            estimate = np.sqrt(energy.sum()/total)
            # Leave one sampled row out; SE measures uncertainty from row subsampling.
            leave_one = np.sqrt((energy.sum()-energy)/(total-signals))
            se = np.sqrt((len(energy)-1) * np.var(leave_one))
            print(f"{name} W={w}: {estimate:.5f}, row jackknife SE {se:.5f}")
        print(f"{len(selected)} focal rows; {moments.cache_info().currsize} local row laws")


def score_endpoints(repo, directory):
    """Score exact polynomial roots at published Walk fits; reuse recorded full-GRF scores."""
    lap = load_npz(directory / "laplacian_1000.npz")
    with np.load(directory / "data_1000.npz") as data:
        train, test = data["train"], data["test"]
    with np.load(directory / "regimes.npz") as data:
        targets, scales = data["normalized"], data["scale"]
    records = subprocess.check_output(["git", "-C", repo, "show",
        "8a89675:evidence/operator-pilot/measurements.jsonl"], text=True).splitlines()
    square = lap @ lap
    h = diags(2*np.diff(lap.indptr), dtype=lap.dtype) @ lap.multiply(lap)
    def row_dots(a, b):
        return a.multiply(b).sum(axis=1).A1
    hsum = h.sum(axis=1).A1
    v1, v2 = hsum - row_dots(lap, lap), h @ hsum - row_dots(square, square)
    cross = h @ lap.diagonal() - row_dots(lap, square)
    for line in records:
        fit = json.loads(line).get("fits", {})
        if fit.get("method") not in ("Cheb", "Walk"):
            continue
        g = "HM".index(fit["regime"])
        param = fit["final"]
        a1, a2 = (param["covar_module.base_kernel."+key] for key in ("a1", "a2"))
        sigma = np.logaddexp(0., param["covar_module.raw_outputscale"])
        b, c = a1-4*a2, 2*a2
        root = (sigma*(eye(lap.shape[0]) + b*lap + c*square)).tocsr()
        train_k = (root[train] @ root[train].T).toarray()
        test_k = root[test] @ root[train].T
        def score(diagonal):
            mean = test_k @ np.linalg.solve(train_k + np.diag(diagonal), targets[g, train])
            return scales[g]*np.sqrt(np.mean((mean - targets[g, test])**2))
        noise = np.full(len(train), fit["noise"])
        direct = score(noise)
        if fit["method"] == "Cheb":
            np.testing.assert_allclose(direct, fit["exact_rmse"], rtol=1e-11)
            print(fit["regime"], "direct endpoint", f"{direct:.8f}")
        else:
            shift = sigma**2*(b*b*v1 + 2*b*c*cross + c*c*v2) / fit["W"]
            print(fit["regime"], fit["W"], "direct / mean-kernel / published full RMSE",
                  *(f"{v:.8f}" for v in (direct, score(noise + shift[train]), fit["exact_rmse"])))


if __name__ == "__main__":
    repo = Path(sys.argv[1])
    saved = repo / "results/operator_pilot/final"
    compare(saved / "n5000_r12")
    score_endpoints(repo, saved / "n1000_r12")

