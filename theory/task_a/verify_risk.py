"""Small fixed-design GRF prediction-risk experiment, using NumPy and exact path laws."""
from fractions import Fraction as Q
from math import exp, log, log1p
import numpy as np

from verify_moments import paths, row_law

N = 16
TRAIN = np.array([0, 1, 6, 11])
TEST = np.setdiff1d(np.arange(N), TRAIN)
REPLICATES = 512
BETA = 2 / (1 + exp(-1))
ROOTS = {"initial": log1p(exp(1)) * np.array([1., -BETA/2, BETA**2/8]),
         "stress": 1.5 * np.array([1., -2.15, .9])}
NOISE = (.05, log(2) + .0001)


def two_vertex_check():
    # f(z)=1-z gives orthogonal exact features on this graph and oracle mean zero.
    rows = [[(0, 1), (1, -1)], [(0, -1), (1, 1)]]
    train, test = (row_law(rows, i, 1) for i in range(2))
    train_error = test_error = joint = Q(0)
    for (a, b), p in train.items():
        x = (1-a, -b)
        den = 1 + sum(v*v for v in x)
        train_error += p * 2*x[0]**2 / den**2  # exact test row is (1,0)
        test_error += p * 2*(3*x[0]**2 + 2*x[0]*x[1] + 3*x[1]**2) / den**2
        for (c, d), q in test.items():
            k = -c*x[0] + (1-d)*x[1]
            joint += p*q * 2*k*k / den**2
    assert (train_error, test_error) == (Q(1201, 4050), Q(3953, 4050))
    assert joint == train_error + test_error == Q(859, 675)


def ring_law(coef):
    eye = np.eye(N)
    lap = eye - (np.roll(eye, 1, axis=1) + np.roll(eye, -1, axis=1)) / 2
    root = coef[0]*eye + coef[1]*lap + coef[2]*(lap @ lap)
    rows = [[(j, Q(row[j])) for j in np.flatnonzero(row)] for row in lap]
    probabilities, scores = [], []
    for p, _, deposits in paths(rows, 0, 2, Q(1, 2)):
        feature = np.zeros(N)
        for weight, (vertex, load) in zip(coef, deposits):
            if vertex >= 0:
                feature[vertex] += weight * float(load)
        probabilities.append(float(p))
        scores.append(feature)
    p, scores = np.array(probabilities), np.array(scores)
    # C_0 from the shared-prefix formula in DERIVATIONS, omitting deterministic length 0.
    h = 6 * lap**2
    row1, row2 = lap[0], (lap @ lap)[0]
    cross = h[0, :, None] * lap - np.outer(row1, row2)
    cov = (coef[1]**2 * (np.diag(h[0]) - np.outer(row1, row1))
           + coef[1]*coef[2] * (cross + cross.T)
           + coef[2]**2 * (np.diag((h @ h)[0]) - np.outer(row2, row2)))
    centered = scores - root[0]
    np.testing.assert_allclose(p @ scores, root[0], atol=1e-14)
    np.testing.assert_allclose((centered.T * p) @ centered, cov, atol=1e-12)
    return root, cov, p, scores


def diag_error_coefficients(mu, cov, p, scores):
    """Coefficients of 1/W, 1/W² and 1/W³ in diagonal Gram MSE (DERIVATIONS §4)."""
    x = scores - mu
    norm2 = np.sum(x*x, axis=1)
    cc = np.sum(cov*cov)
    d = np.trace(cov)
    return np.array([4*(mu @ cov @ mu), 4*mu @ (x.T @ (p*norm2)) + 2*cc + d*d,
                     p @ norm2**2 - d*d - 2*cc])


def ring_action_ratio(root, cov, p, scores, w):
    """Existing Gram variances on local stencils, averaged over a PR-size random split."""
    mu = root[0]
    kernel = root @ root.T
    diag_mse = diag_error_coefficients(mu, cov, p, scores) @ (1/w, 1/w**2, 1/w**3)
    off_variance = 0.
    for j in range(1, N):
        cj = np.roll(cov, (j, j), axis=(0, 1))
        off_variance += (mu @ cj @ mu + root[j] @ cov @ root[j])/w + np.sum(cov*cj)/w**2
    neighbor_fraction = 1249/4999
    denominator = kernel[0, 0]**2 + neighbor_fraction * np.sum(kernel[0, 1:]**2)
    return np.sqrt((diag_mse + neighbor_fraction*off_variance) / denominator)


def gain(features, nu):
    x = features[..., TRAIN, :]
    gram = x @ x.swapaxes(-1, -2) + nu*np.eye(len(TRAIN))
    return gram, np.linalg.solve(gram, x).swapaxes(-1, -2)


def se(x):
    return x.std(ddof=1)/np.sqrt(len(x))


def risk_sweep():
    laws = {name: ring_law(coef) for name, coef in ROOTS.items()}
    columns = (np.arange(N)[None, :] - np.arange(N)[:, None]) % N
    print("root W noise bayes mean-kernel hybrid test-term realized se paired-gap gap-se action-rms")
    for w in (100, 256, 1024):
        streams = np.random.SeedSequence([20261128, w]).spawn(REPLICATES)
        p = laws["initial"][2]
        counts = np.stack([np.random.default_rng(seed).multinomial(w, p, size=N)
                           for seed in streams])
        candidates = []
        for name, (root, cov, p, scores) in laws.items():
            sampled = np.take_along_axis(counts @ scores / w, columns[None], axis=2)
            mean_cov = np.mean([np.roll(cov, (i, i), axis=(0, 1)) for i in TEST], axis=0)
            action = ring_action_ratio(root, cov, p, scores, w)
            for nu in NOISE:
                truth, exact_gain = gain(root, nu)
                shifted, shifted_gain = gain(root, nu + np.trace(cov)/w)
                observed, sample_gain = gain(sampled, nu)
                chol = np.linalg.cholesky(truth)
                oracle = root[TEST] @ exact_gain
                mean_kernel = root[TEST] @ shifted_gain
                hybrid = root[TEST] @ sample_gain
                realized = sampled[:, TEST] @ sample_gain
                bayes = np.mean(np.sum(root[TEST]**2, axis=1) -
                                np.sum((oracle @ chol)**2, axis=1))

                def excess(predictor):
                    return np.sum(((predictor - oracle) @ chol)**2, axis=-1).mean(axis=-1)

                weights = sample_gain @ chol
                fresh = np.sum(weights * (mean_cov @ weights), axis=(-2, -1)) / w
                train = excess(hybrid)
                full = excess(realized)
                # Independently integrate the joint GP loss E[(a y - g_i)^2].
                prior_var = np.sum(root[TEST]**2, axis=1)
                cross_cov = root[TEST] @ root[TRAIN].T
                joint_mse = prior_var - 2*np.sum(realized*cross_cov, axis=-1)
                joint_mse += np.sum((realized @ truth)*realized, axis=-1)
                np.testing.assert_allclose(joint_mse.mean(axis=-1), bayes+full, atol=1e-13)
                gap = full - train - fresh
                print(name, w, f"{nu:.6f}", *(f"{v:.7f}" for v in
                      (bayes, excess(mean_kernel), train.mean(), fresh.mean(), full.mean(),
                       se(full), gap.mean(), se(gap), action)))
                candidates.append(((name, nu), (truth, shifted, observed, observed),
                                   (oracle, mean_kernel, realized, hybrid)))
        if w == 100:
            refit_check(candidates)


def refit_check(candidates):
    # Fit only to training observations, selecting among four paired (root, noise) cases.
    true_id = next(j for j, (theta, _, _) in enumerate(candidates) if theta == ("stress", .05))
    _, true_blocks, true_maps = candidates[true_id]
    rng = np.random.default_rng(907)
    targets = rng.normal(size=(REPLICATES, len(TRAIN))) @ np.linalg.cholesky(true_blocks[0]).T
    oracle = targets @ true_maps[0].T
    print("refit at W=100, stress/.05: arm fixed-loss fitted-loss paired-change paired-SE true-choice")
    for arm, label in enumerate(("exact", "mean", "realized", "hybrid")):
        losses, scores = [], []
        for _, blocks, maps in candidates:
            block, prediction = blocks[arm], maps[arm]
            solution = np.linalg.solve(block, targets[..., None])[..., 0]
            scores.append(np.linalg.slogdet(block)[1] + np.sum(targets*solution, axis=1))
            estimate = (prediction @ targets[..., None])[..., 0]
            losses.append(np.mean((estimate - oracle)**2, axis=1))
        best = np.argmin(scores, axis=0)
        fitted = np.asarray(losses)[best, np.arange(REPLICATES)]
        fixed = losses[true_id]
        change = fitted - fixed
        print(label, *(f"{v:.7f}" for v in (fixed.mean(), fitted.mean(), change.mean(),
                                             se(change), np.mean(best == true_id))))


if __name__ == "__main__":
    two_vertex_check()
    print("Exact independent two-vertex risk enumeration passed.")
    risk_sweep()

