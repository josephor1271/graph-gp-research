"""Prepare official LargeST graph and only the three frozen development rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

OUT = Path("results/largest")
SOURCE = OUT / "source"
DATES = ("2019-01-15 08:00", "2019-04-17 02:00", "2019-07-21 13:00")


def xyz(lat, lon):
    lat, lon = np.deg2rad([lat, lon])
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def prepare():
    graph_path = SOURCE / "ca_rn_adj.npy"
    flow_path = SOURCE / "ca_his_raw_2019.h5"
    meta_path = SOURCE / "ca_meta.csv"
    meta = pd.read_csv(meta_path)
    assert len(meta) == 8600 and meta.ID.is_unique and np.array_equal(meta.ID2, np.arange(len(meta)))
    assert np.isfinite(meta[["Lat", "Lng"]]).all().all()
    adjacency = np.load(graph_path, mmap_mode="r")
    assert adjacency.shape == (len(meta), len(meta))
    A = sp.csr_matrix(adjacency)
    assert np.isfinite(A.data).all() and A.data.min() >= 0
    info = dict(nodes=len(meta), raw_nnz=A.nnz, self_edges=int(np.count_nonzero(A.diagonal())),
                raw_asymmetry_nnz=(A-A.T).nnz)
    A.setdiag(0)
    A.eliminate_zeros()
    info.update(raw_offdiag_nnz=A.nnz, raw_weight_range=[A.data.min(), A.data.max()],
                offdiag_asymmetry_nnz=(A-A.T).nnz,
                one_way_nnz=A.astype(bool).nnz-A.astype(bool).multiply(A.T.astype(bool)).nnz)
    info["strong_components"] = connected_components(A, directed=True, connection="strong", return_labels=False)
    W = ((A+A.T)*.5).tocsr()
    count, labels = connected_components(W, directed=False)
    degrees = np.asarray(W.sum(axis=1)).ravel()
    positive = degrees > 0
    d = sp.diags(np.divide(1, np.sqrt(degrees), out=np.zeros_like(degrees), where=positive))
    L = (sp.diags(positive.astype(float)) - d@W@d).tocsr()
    L = ((L+L.T)*.5).tocsr()
    info.update(components=count, largest_component=int(np.bincount(labels).max()),
                isolated=int((~positive).sum()), symmetric_offdiag_nnz=W.nnz,
                symmetric_weight_range=[W.data.min(), W.data.max()])
    with pd.HDFStore(flow_path, "r") as store:
        key, = store.keys()
        storer = store.get_storer(key)
        if storer.is_table:
            index = pd.DatetimeIndex(store.select_column(key, "index"))
        else:
            index = pd.DatetimeIndex(storer.group.axis1.read())
        assert index.is_unique and index.is_monotonic_increasing
        info.update(hdf_key=key, timestamp_rows=len(index), first=str(index[0]), last=str(index[-1]))
        values = []
        for date in DATES:
            i = index.get_loc(pd.Timestamp(date))
            frame = store.select(key, start=i, stop=i+1)
            assert len(frame) == 1 and frame.index[0] == pd.Timestamp(date)
            columns = pd.Index(frame.columns.astype(int))
            if set(columns) == set(meta.ID):
                frame.columns = columns
                frame = frame.loc[:, meta.ID]
                info["column_alignment"] = "station ID"
            else:
                assert np.array_equal(columns, meta.ID2)
                info["column_alignment"] = "ID2"
            values.append(frame.to_numpy(dtype=float).ravel())
    data = np.stack(values)
    info["snapshots"] = [dict(date=date, nonfinite=int((~np.isfinite(y)).sum()),
                             negative=int((y<0).sum()), zero=int((y==0).sum()),
                             median=float(np.nanmedian(y))) for date,y in zip(DATES,data)]
    info["sha256"] = {}
    for path in (graph_path,flow_path,meta_path):
        with path.open("rb") as file:
            info["sha256"][path.name] = hashlib.file_digest(file,"sha256").hexdigest()
    sp.save_npz(OUT/"laplacian.npz",L)
    np.savez(OUT/"development.npz", flow=data, points=xyz(meta.Lat.to_numpy(),meta.Lng.to_numpy()))
    (OUT/"provenance.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))


def split(index, kind, points, flow):
    valid = np.isfinite(flow) & (flow >= 0)
    rng = np.random.default_rng(918001+index)
    order = rng.permutation(len(flow))
    order = order[valid[order]]
    if kind == "random":
        train, test = order[:512], order[512:1536]
    else:
        center = xyz(np.array([34.0522]),np.array([-118.2437]))[0]
        inside = np.linalg.norm(points-center,axis=1) <= 2*np.sin(28/(2*6371))
        train, test = order[~inside[order]][:512], order[inside[order]][:1024]
    assert len(train)==512 and len(test)>128 and not np.intersect1d(train,test).size
    return train,test


def idw(points, train, test, observed):
    chord, indices = cKDTree(points[train]).query(points[test], k=8)
    km = 2*6371*np.arcsin(np.minimum(1,chord/2))
    weights = 1/np.maximum(km,.01)**2
    return (observed[indices]*weights).sum(axis=1)/weights.sum(axis=1)


if __name__ == "__main__":
    prepare()
