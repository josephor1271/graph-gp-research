"""Serial confirmatory driver. See CONFIRMATORY_ROAD_PROTOCOL.md."""
from contextlib import nullcontext
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

import gpytorch
from linear_operator.utils.warnings import NumericalWarning
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import expm_multiply
import torch

from chebyshev import heat_coefficients
from experiment_scalable_road import archive, iterations, learning, precision_case, prior, timed, wide, wide_context

OUT = Path("results/confirmatory_road")
ARMS = ("Poly2", "J3", "Heat6", "HeatWide", "M1", "M2")
HEAT_MENU = ((2, 14), (4, 18), (7, 22), (12, 27))
HISTORICAL = {"Poly2": ("Poly", 0), "J3": ("General", 1024), "Heat6": ("Heat", 0)}


def selected_heat(time, degree):
    physical = time.detach().item()
    for ceiling, order in HEAT_MENU:
        if physical <= ceiling:
            return heat_coefficients(time, order)
    raise ValueError(f"Out-of-range heat time {physical}")


def heat_context(arm):
    if arm == "HeatWide":
        return patch("experiment_speed_accuracy.heat_coefficients", selected_heat)
    return wide_context() if arm == "Heat32" else nullcontext()


def inputs(n, r):
    with patch.object(prior, "OUT", OUT):
        graph, _, train, test, _, directory, fingerprint, _ = prior.inputs(n, r)
    laplacian = sp.load_npz(directory / f"laplacian_{n}.npz").tocsc()
    with np.load(directory / "regimes.npz") as saved, np.load(directory / f"data_{n}.npz") as raw:
        long = 2 * expm_multiply(-5 * laplacian, raw["z"]) + (raw["y"] - raw["f"])
        observations = np.vstack((saved["observations"], long))
    return graph, laplacian, observations, train, test, directory, fingerprint


def build(graph, train, y, directory, r, arm, walks=None):
    if arm in ("HeatWide", "Heat32"):
        return wide(graph, train, y, directory), 0.
    name, historical_walks = HISTORICAL[arm]
    return prior.construct(graph, train, y, name, historical_walks if walks is None else walks, directory, r)


def fit_operator(graph, train, test, y, directory, r, arm, steps, checkpoint=None, *, walks=1024, budget=(32, 16)):
    if arm == "J3":
        assert (directory / f"walks_{walks}.pt").is_file(), "Prepare the common bank first"
    start = perf_counter()
    model, walk = build(graph, train, y, directory, r, arm, walks if arm == "J3" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.05, weight_decay=.01)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    setup = perf_counter() - start
    trace_seed = 781000 + len(y) + 100000*r
    elapsed = 0.
    with heat_context(arm), learning.inference(*budget), iterations() as counts:
        torch.manual_seed(trace_seed)
        start = perf_counter()
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            loss = -mll(model(train), y[train])
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            if step in (100, steps) and checkpoint is not None:
                elapsed += perf_counter() - start
                rng = torch.get_rng_state()
                checkpoint(step, model, elapsed)
                torch.set_rng_state(rng)
                model.train()
                start = perf_counter()
        training = elapsed + perf_counter() - start
        training_cg = counts.copy()
        counts.clear()
        model.eval()
        with torch.no_grad(), gpytorch.settings.skip_posterior_variances(True):
            mean, prediction = timed(lambda: model(test).mean)
            prediction_cg = counts.copy()
            residual = prior.residual(model, train, y)
        model.train()
        torch.manual_seed(trace_seed)
        with torch.no_grad():
            nll = float(-mll(model(train), y[train]))
    return mean.numpy(), dict(setup=setup, walk=walk, training=training, prediction=prediction,
                             nll=nll, residual=residual, steps=steps, training_cg=training_cg,
                             prediction_cg=prediction_cg, final=learning.raw(model))


def score(n, r, regime, arm, selection):
    data, preparation = timed(inputs, n, r)
    graph, laplacian, observations, train, test, directory, fp = data
    regional = regime == "regional"
    if regional:
        column = np.arange(n) % 100
        band = (column >= 44) & (column < 56)
        permutation = np.random.default_rng(751000+n+100000*r).permutation(n)
        train = torch.from_numpy(permutation[~band[permutation]][:n//4].copy())
        test = torch.from_numpy(np.flatnonzero(band))
    observation = observations["HML".index("L" if regional else regime)]
    center, scale = observation[train.numpy()].mean(), observation[train.numpy()].std()
    y = torch.from_numpy((observation-center)/scale)
    assert not np.intersect1d(train, test).size
    out = OUT / f"{n}_{r}_{regime}_{arm}.json"
    if out.exists():
        raise FileExistsError(out)
    physical_arm = selection["wide"] if arm == "HeatWide" else arm
    if arm in ("M1", "M2"):
        mean, row = precision_case(laplacian, train.numpy(), test.numpy(), y.numpy(), int(arm[1]), profile=True)
    else:
        hundred = {}
        def save_hundred(step, model, elapsed):
            if step == 100:
                hundred.update(params=learning.raw(model), training=elapsed)
        checkpoint = save_hundred if regime in ("H", "M") and arm in HISTORICAL else None
        mean, row = fit_operator(graph, train, test, y, directory, r, physical_arm,
                                 selection["updates"], checkpoint)
        if checkpoint:
            name, walks = HISTORICAL[arm]
            path = archive() / "learned_kernel_scaling_final" / f"n{n}_r{r}_{'HM'.index(regime)}_{name}_W{walks}_100.json"
            saved = json.loads(path.read_text())
            assert saved["fingerprint"] == fp and saved["status"] == "complete"
            error = max(np.max(np.abs(np.array(v) - saved["final"][k])) for k, v in hundred["params"].items())
            assert error < 1e-7
            row.update(archived_rmse=saved["rmse"], archived_raw_error=float(error))
    adjacency = laplacian.tocsr(copy=True)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1)
    distances = dijkstra(adjacency, directed=False, unweighted=True, indices=train.numpy(), min_only=True)
    blind = distances[test.numpy()] > 4
    errors = (mean - y[test].numpy()) * scale
    row["rmse"] = float(np.sqrt(np.mean(errors**2)))
    if regional:
        for label, mask in (("blind", blind), ("covered", ~blind)):
            row[label] = dict(count=int(mask.sum()), rmse=float(np.sqrt(np.mean(errors[mask]**2))),
                              raw_training_mean_rmse=float(np.sqrt(np.mean((scale*y[test].numpy()[mask])**2))))
        if arm == "Poly2":
            assert np.max(np.abs(mean[blind])) < 1e-12
    assert np.isfinite([row["nll"], row["rmse"], row["residual"]]).all() and row["residual"] <= 2e-4
    row["amortized"] = row["setup"] + row["training"] + row["prediction"]
    row["standalone"] = row["amortized"] + row["walk"]
    row.update(n=n, r=r, regime=regime, arm=arm, implementation=physical_arm, target_count=len(test),
               blind_count=int(blind.sum()), fingerprint=fp, input_preparation=preparation,
               split_sha=prior.sha(train.numpy().tobytes()+test.numpy().tobytes()),
               target_sha=prior.sha(y.numpy().tobytes()),
               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024))
    out.write_text(json.dumps(row, indent=2))
    print(out, row["rmse"], row["standalone"], flush=True)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error", category=NumericalWarning)
    n, r = map(int, sys.argv[1:3])
    selection_bytes = (OUT / "selection.json").read_bytes()
    assert selection_bytes == Path("CONFIRMATORY_ROAD_SELECTION.json").read_bytes()
    selection = json.loads(selection_bytes)
    assert n in (5000, 10000) and r in (1, 2)
    if sys.argv[3] == "bank":
        graph, _, ys, train, _, directory, _ = inputs(n, r)
        build(graph, train, torch.from_numpy(ys[0]), directory, r, "J3")
    else:
        regime, arm = sys.argv[3:5]
        assert (regime in ("H", "M", "L") and arm in ARMS or
                (n, r, regime) == (5000, 1, "regional") and arm in ("Poly2", "HeatWide", "M1", "M2"))
        score(n, r, regime, arm, selection)
