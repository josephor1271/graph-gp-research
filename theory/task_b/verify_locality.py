"""Exact target-integrated GP risk on three tiny graphs. No model fitting or timing."""
from pathlib import Path
import sys

import numpy as np
from scipy import linalg, sparse, special
from scipy.sparse.csgraph import shortest_path

DEGREES = (0, 1, 2, 4, 8, 16)
NOISE = .1


def graph_inputs(road_file):
    cycle = np.eye(96)
    yield "ring", cycle - (np.roll(cycle, 1, 1) + np.roll(cycle, -1, 1))/2, 0
    line = np.eye(10, k=1) + np.eye(10, k=-1)
    adj = np.kron(np.eye(10), line) + np.kron(line, np.eye(10))
    d = 1/np.sqrt(adj.sum(axis=1))
    yield "grid", np.eye(100) - d[:, None]*adj*d, 44
    road = sparse.load_npz(road_file).toarray()
    assert road.shape == (36, 36)
    # The stored normalized road weights are symmetric up to roundoff.
    yield "road", (road + road.T)/2, 14


def covariances(lam, vec, family, scale):
    shape = np.exp(-scale*lam/2) if family == "heat" else scale/(scale+lam)
    amplitude = 1/np.sqrt(np.mean(shape**2))
    def gram(root):
        return (vec * (amplitude*root)**2) @ vec.T
    exact = gram(shape)
    approx = []
    for degree in DEGREES:
        if family == "heat":
            z = scale/2  # lambda in [0,2], root exp(-scale*lambda/2)
            coeff = special.ive(np.arange(degree+1), z)
            coeff[1:] *= 2
            root = np.polynomial.chebyshev.chebval(1-lam, coeff)
        else:
            m = degree+1
            cheb = np.cos(m*np.arccos(np.clip(1-lam, -1, 1)))
            root = shape * (1-cheb / np.cosh(m*np.arccosh(1+scale)))
        approx.append(gram(root))
    return exact, approx


def measure(teacher, models, dist, train):
    test = np.setdiff1d(np.arange(len(dist)), train)
    ti = np.ix_(test, train)
    ss = np.ix_(train, train)
    noise = NOISE*np.eye(len(train))
    b = teacher[ss] + noise
    k = teacher[ti]
    oracle = linalg.solve(b, k.T, assume_a="pos").T
    information = np.sum(k*oracle, axis=1)
    bayes = teacher.diagonal()[test]-information
    distance = dist[ti].min(axis=1)
    output = []
    for m, model in zip(DEGREES, models):
        weights = linalg.solve(model[ss]+noise, model[ti].T, assume_a="pos").T
        difference = weights - oracle
        excess = np.sum((difference @ b)*difference, axis=1)
        # Independent risk calculation from the joint law of true observations and targets.
        total = teacher.diagonal()[test]-2*np.sum(weights*k, axis=1)+np.sum((weights@b)*weights, axis=1)
        np.testing.assert_allclose(total, bayes+excess, atol=3e-12)
        blind = distance > 2*m
        np.testing.assert_allclose(model[ti][blind], 0., atol=3e-12)
        np.testing.assert_allclose(excess[blind], information[blind], atol=3e-12)
        output.append([bayes.mean(), excess.mean(), np.mean(information*blind), blind.mean()])
    return output


def experiment(road_file):
    print("graph teacher scale obs mask | Bayes | excess at root degrees 0,1,2,4,8,16 | blind info and fraction at m=2")
    for name, lap, center in graph_inputs(road_file):
        n = len(lap)
        adjacency = sparse.csr_matrix((lap-np.diag(lap.diagonal())) != 0)
        dist = shortest_path(adjacency, directed=False, unweighted=True)
        lam, vec = np.linalg.eigh(lap)
        order = np.lexsort((np.arange(n), dist[center]))
        for count in (n//4, n//2):
            rng = np.random.default_rng(28600+n+count)
            splits = {"random": [rng.choice(n, count, replace=False) for _ in range(12)],
                      "region": [order[n-count:]]}
            for law, scale in (("heat", 1.), ("heat", 16.), ("M2", .5), ("M2", .04)):
                teacher, models = covariances(lam, vec, law, scale)
                for mask, designs in splits.items():
                    stats = np.mean([measure(teacher, models, dist, s) for s in designs], axis=0)
                    print(name, law, scale, count, mask, *(f"{x:.7g}" for x in
                          [stats[0, 0], *stats[:, 1], stats[2, 2], stats[2, 3]]))


if __name__ == "__main__":
    experiment(Path(sys.argv[1]))

