"""Replay saved assessment scores through independent dense GP equations."""
import json
from collections import Counter

import numpy as np
from scipy import linalg
from scipy.sparse.csgraph import shortest_path

import pilot

lap, coords = pilot.graph()
lam, vec = linalg.eigh(lap.toarray())
records = json.loads((pilot.HERE/"results.json").read_text())["records"]
assert sum(row["stage"] == "assessment" for row in records) == 70
walk = pilot.setup("GRF", lap)[0]["walk"].numpy()
edges = lap.copy()
edges.data[:] = 1
distance = shortest_path(edges, directed=False, unweighted=True)
counts = {"random": Counter(), "region": Counter()}
regional_errors = {}
max_error = 0.
for row in records:
    if row["stage"] != "assessment":
        continue
    name, p = row["model"], np.array(row["parameters"])
    train, test = pilot.mask(coords, row["rep"], row["regime"])
    assert len(train) == 48 and len(test) == 32 and not np.intersect1d(train,test).size
    latent, y = pilot.field(lam, vec, row["rep"])
    spectrum = np.zeros_like(lam)
    offset = 0
    if name.startswith(("Poly", "Hybrid")):
        degree = 4 if name == "Poly4" else 2
        c = p[1:degree+1]
        anchor = 1 - np.polynomial.chebyshev.chebval(-1, np.r_[0,c])
        q = np.polynomial.chebyshev.chebval(lam-1, np.r_[anchor,c])
        spectrum += np.exp(p[0])*q**2
        offset = degree+1
    if name.startswith(("Low", "Hybrid", "Heat", "Matern")):
        rank = 4 if name.startswith(("Low","Hybrid")) else len(lam)
        scale = np.exp(p[offset+1])
        u = np.maximum(lam[:rank],0)
        w = np.exp(-scale*u) if name == "Heat" else (1+u/scale)**(-1 if name=="Matern1" else -2)
        spectrum[:rank] += len(lam)*np.exp(p[offset])*w/w.sum()
    if name == "GRF":
        phi = np.einsum("k,kij->ij",p[:3],walk)
        K = phi@phi.T
    else:
        K = (vec*spectrum)@vec.T
    pred = K[np.ix_(test,train)]@linalg.solve(K[np.ix_(train,train)]+np.eye(48)*np.exp(p[-1]),y[train],assume_a="pos")
    for key, target in [("mse",y[test]),("latent_mse",latent[test])]:
        max_error = max(max_error,abs(np.mean((pred-target)**2)-row[key]))
    if row["regime"] == "region":
        blind = distance[np.ix_(test,train)].min(axis=1) > 4
        errors = regional_errors.setdefault(name,[[],[]])
        for bucket, group in zip(errors, [~blind,blind]):
            bucket.extend((pred[group]-latent[test[group]])**2)
    if name == "Poly2":
        counts[row["regime"]].update(distance[np.ix_(test,train)].min(axis=1).astype(int))
assert max_error < 1e-8
print("Maximum absolute score discrepancy", max_error)
print("Nearest-training-hop counts",counts)
print("Regional latent RMSE within / beyond four hops", {m:[round(np.sqrt(np.mean(g)),4) for g in groups] for m,groups in regional_errors.items()})
