"""Exact finite Fisher matrices for a small reconstruction of the tracked road generator."""
import json
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.csgraph import connected_components

shape = (25, 40)
n = int(np.prod(shape))
rng = np.random.default_rng(731000+n)
coords = np.indices(shape).reshape(2, -1).T + rng.uniform(-.15, .15, (n, 2))
nodes = np.arange(n).reshape(shape)
diagonal = rng.random((shape[0]-1)*(shape[1]-1)) < .1
v = np.concatenate((nodes[:, :-1].ravel(), nodes[:-1, :].ravel(), nodes[:-1, :-1].ravel()[diagonal]))
w = np.concatenate((nodes[:, 1:].ravel(), nodes[1:, :].ravel(), nodes[1:, 1:].ravel()[diagonal]))
weight = 1/np.linalg.norm(coords[v]-coords[w], axis=1)
A = sp.csr_matrix((np.tile(weight, 2), (np.r_[v,w], np.r_[w,v])), shape=(n,n))
D = sp.diags(1/np.sqrt(np.asarray(A.sum(1)).ravel()))
L = sp.eye(n, format="csr") - D @ A @ D
shift = L-sp.eye(n, format="csr")
order = np.random.default_rng(751000+n).permutation(n)
cluster = np.concatenate([nodes[x:x+4,y:y+4].ravel() for x in [2,16] for y in [3,22]])
masks = {"historical_quarter": order[:250], "uniform_64": order[:64], "four_tiles_64": cluster}
beta = 2/(1+np.exp(-1.0))
scale = np.logaddexp(0,1.)**2
noise = np.log(2)+1e-4
target = order[~np.isin(order, np.unique(np.concatenate(list(masks.values()))))][:250]
for mask, observed in masks.items():
    selection = np.eye(n)[:, observed]
    for d in (2,4):
        adjacency = A.astype(bool) + sp.eye(n, format="csr", dtype=bool)
        reached = adjacency[observed]
        for j in range(2, 2*d+1):
            reached = reached @ adjacency
            if j == d:
                active = int(np.count_nonzero(reached.getnnz(axis=0)))
        envelope = reached[:, observed]
        _, labels = connected_components(envelope, directed=False)
        sizes = np.bincount(labels)
        coverage = int(np.count_nonzero(reached[:, target].getnnz(axis=0)))
        terms = [selection, shift @ selection]
        for j in range(2,d+1):
            terms.append(2*(shift @ terms[-1])-terms[-2])
        basis = [terms[j]-(-1)**j*selection for j in range(1,d+1)]
        Q = selection + (-beta/2+beta**2/4)*basis[0] + beta**2/16*basis[1]
        latent = scale*(Q.T @ Q)
        nugget = noise*np.eye(len(observed))
        root = cholesky(latent+nugget, lower=True)
        derivs = []
        for term in basis:
            cross = scale*(Q.T @ term)
            derivs.append(cross+cross.T)
        derivs.extend([latent,nugget])
        def whiten(matrix):
            left = solve_triangular(root, matrix, lower=True)
            return solve_triangular(root,left.T,lower=True).T
        H = np.stack([whiten(matrix).ravel() for matrix in derivs])
        information = H @ H.T / 2
        nuis = H[d:].T
        projected = H[:d].T-nuis @ np.linalg.lstsq(nuis,H[:d].T,rcond=None)[0]
        eig = np.linalg.eigvalsh(information)
        eig_shape = np.linalg.eigvalsh(projected.T @ projected/2)
        assert eig[0]>=-1e-7*eig[-1]
        print(json.dumps({"mask":mask, "d":d, "m":len(observed), "d_halo":active, "components":sizes.tolist(),
                          "structural_nnz":envelope.nnz, "common_targets_covered":coverage, "eigenvalues":eig.tolist(),
                          "shape_eigenvalues_per_obs":(eig_shape/len(observed)).tolist()}))
