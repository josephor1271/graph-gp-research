"""Check official ERA5 inputs or preview the target-independent grid geometry."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from netCDF4 import Dataset, num2date
from scipy.sparse.csgraph import dijkstra
import torch
from grf_gp.utils.spectral import get_normalized_laplacian

from experiment_learned_polynomial_traffic import model_for, polynomial_kernel
from experiment_grf_traffic import UPSTREAM

sys.path.insert(0, str(UPSTREAM / "experiments/regression/wind_interpolation"))
import data_utils as wind


def wind_inputs(path):
    with Dataset(path) as ds:
        u, v = ds["u"], ds["v"]
        time, level, lat, lon = u.dimensions
        assert v.dimensions == u.dimensions and (lat, lon) == ("latitude", "longitude")
        assert time in ("valid_time", "time") and level in ("pressure_level", "level")
        times = num2date(ds[time][:], ds[time].units)
        assert [(t.year, t.month) for t in times] == [(2010, m) for m in range(1, 13)]
        assert sorted(ds[level][:].tolist()) == [500, 800, 1000]
        print("Selected monthly field:", times[0], ds[level][0], ds[level].units, u.units, v.units)
        for variable in (u, v):
            field = variable[0, 0]
            assert not np.ma.getmaskarray(field).any() and np.isfinite(field).all()
        np.testing.assert_array_equal(ds[lat][:], np.arange(90, -90.25, -.25))
        np.testing.assert_array_equal(ds[lon][:], np.arange(0, 360, .25))
    with path.open("rb") as source:
        print("NetCDF SHA-256:", hashlib.file_digest(source, "sha256").hexdigest())
    data = wind.prepare_wind_graph_data(path)
    train, test = data["train_idx"], data["test_idx"]
    speed = np.hypot(data["u_500"], data["v_500"]).ravel()
    np.testing.assert_allclose(data["y"], (speed-speed[train].mean())/speed[train].std())
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(speed.size))
    return data["adjacency"], train, test, torch.from_numpy(np.asarray(data["y_train"]))


def audit(adjacency, train, test, y_train):
    distance = dijkstra(adjacency, directed=False, indices=train, unweighted=True, min_only=True)[test]
    assert np.isfinite(distance).all() and distance.min() >= 1
    print("Observed/test:", len(train), len(test), "maximum hops:", int(distance.max()))
    for radius in (4, 8, 16, 32):
        print(radius, int((distance > radius).sum()), float((distance > radius).mean()))
    L = get_normalized_laplacian(adjacency, sparse=True).tocoo()
    graph = torch.sparse_coo_tensor(np.stack((L.row, L.col)), L.data, L.shape).coalesce()
    ids = torch.from_numpy(train)
    kernel = polynomial_kernel(graph) if y_train is None else model_for(
        "Poly", graph, None, ids, y_train).covar_module
    # Verify selected observed/held-out entries of the full graph kernel.
    rows = np.r_[train[:8], test[:8]]
    columns = train[:8]
    basis = np.zeros((L.shape[0], len(columns)))
    basis[columns, np.arange(len(columns))] = 1
    with torch.no_grad():
        a, b = kernel.base_kernel.a1.item(), kernel.base_kernel.a2.item()
        for _ in range(2):
            basis = basis + (a-4*b)*(L @ basis) + 2*b*(L @ (L @ basis))
        expected = kernel.outputscale.item()*basis[rows]
        actual = kernel(torch.from_numpy(rows), ids[:8]).to_dense().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-11)
    print("Maximum covariance entry discrepancy:", np.max(np.abs(actual-expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--netcdf", type=Path)
    mode.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.geometry_only:
        print("Expected CDS coordinates only; no ERA5 file or wind targets used.")
        lat, lon = np.arange(90, -90.25, -.25)[::10], np.arange(0, 360, .25)[::10]
        _, adjacency = wind.build_sphere_grid_graph(lat, lon)
        track = wind.generate_aeolus_track()
        train = np.unique(wind.nearest_node_indices_for_track(track.lat, track.lon, lat, lon))
        audit(adjacency, train, np.setdiff1d(np.arange(adjacency.shape[0]), train), None)
    else:
        audit(*wind_inputs(args.netcdf))
