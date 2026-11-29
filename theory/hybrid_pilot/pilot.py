"""One synthetic graph, paired masks, training-only exact Gaussian likelihood."""
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np
import torch
from scipy import linalg, sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("GRAPH_GP_REPO", HERE.parents[1]))
sys.path.insert(0, str(REPO))
from chebyshev import apply_chebyshev
from learned_polynomial import LearnedPolynomialKernel
from experiment_spectral_expressivity import Poly4
from grf_gp.sampler import GRFSampler

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
NAMES = ["Poly2", "Poly4", "Low4", "Low12", "Hybrid4", "Hybrid12", "Heat", "Matern1", "Matern2", "GRF"]
NOISE = .08


def graph():
    base = REPO/"results/operator_pilot/final/n1000_r12"
    xy = np.round(np.load(base/"data_1000.npz")["coordinates"])
    ids = np.flatnonzero(np.all(xy < 12, axis=1))
    # Recover original inverse-distance adjacency, then normalize on the induced subgraph.
    coords = np.load(base/"data_1000.npz")["coordinates"][ids]
    edges = sparse.triu(-sparse.load_npz(base/"laplacian_1000.npz")[ids][:, ids], k=1).tocoo()
    w = 1/np.linalg.norm(coords[edges.row]-coords[edges.col], axis=1)
    adj = sparse.csr_matrix((w, (edges.row, edges.col)), shape=(144, 144))
    adj = adj + adj.T
    d = sparse.diags(1/np.sqrt(adj.sum(1).A1))
    lap = (sparse.eye(144)-d@adj@d).tocsr()
    assert len(ids) == 144
    return (lap+lap.T)*.5, coords


def setup(name, lap):
    n = lap.shape[0]
    data = {}
    size = 0
    if name.startswith(("Poly", "Hybrid", "GRF")):
        coo = lap.tocoo()
        L = torch.sparse_coo_tensor(np.stack([coo.row, coo.col]), coo.data, lap.shape).coalesce()
        if name == "GRF":
            mats = GRFSampler(L, 100, .5, 3, seed=217101, n_processes=1, use_tqdm=False)()
            # Dense loads for the small exact-block backend. Charge conversion and dense storage.
            data["walk"] = torch.stack([m.sparse_csr_tensor.to_dense() for m in mats])
            size += data["walk"].numel()*8
        else:
            data["L"] = L
            size += L._nnz()*24
    if name.startswith(("Low","Hybrid","Heat","Matern")):
        if name.startswith(("Heat","Matern")):
            lam, vec = linalg.eigh(lap.toarray())
        else:
            rank = int(name.removeprefix("Low").removeprefix("Hybrid"))
            lam, vec = eigsh(lap, k=rank, which="SA", v0=np.random.default_rng(149).normal(size=n),
                             tol=1e-12)
        assert np.max(abs(lap@vec-vec*lam)) < 1e-9
        data["eig"] = torch.from_numpy(np.maximum(lam, 0)), torch.from_numpy(vec)
        size += lam.nbytes+vec.nbytes
    return data, size


def starts(name):
    degree = 4 if name=="Poly4" else 2
    for restart in range(2):
        p, bounds = [], []
        if name.startswith(("Poly","Hybrid")):
            beta = 2/(1+np.exp(-1))
            shape = [-beta/2+beta**2/4, beta**2/16]+[0.]*(degree-2)
            p += [0.]+(shape if restart==0 else [-.6,.2]+[0.]*(degree-2))
            bounds += [(-9,6)]+[(-10,10)]*degree
        if name.startswith(("Low","Hybrid","Heat","Matern")):
            p += [-.5 if name.startswith("Hybrid") else 0.,
                  (0. if restart==0 else 3.) if name=="Heat" else (-1. if restart==0 else -4.)]
            bounds += [(-9,6),(-6,7) if name=="Heat" else (-9,4)]
        if name=="GRF":
            p += [1.,-.73,.27] if restart==0 else [1.,-.4,.1]
            bounds += [(-10,10)]*3
        yield np.array(p+[-2. if restart==0 else -1.]), bounds+[(-9,3)]


def block(name, data, p, rows, train, rhs):
    k = 0
    offset = 0
    if "L" in data:
        degree = 4 if name=="Poly4" else 2
        shape = SimpleNamespace(**{f"a{j}":p[j] for j in range(1,degree+1)})
        cls = Poly4 if degree==4 else LearnedPolynomialKernel
        coeff = cls.coefficients.fget(shape)
        k = p[0].exp()*apply_chebyshev(data["L"], coeff, rhs)[rows]
        offset = degree+1
    if "eig" in data:
        lam, vec = data["eig"]
        length = p[offset+1].exp()
        if name=="Heat":
            logw = -length*lam
        else:
            power = 1 if name=="Matern1" else 2
            logw = -power*torch.log1p(lam/length)
        w = torch.softmax(logw, dim=0)*len(vec)*p[offset].exp()
        k = k + (vec[rows]*w) @ vec[train].T
    if "walk" in data:
        phi = (p[:3,None,None]*data["walk"]).sum(0)
        k = phi[rows] @ phi[train].T
    return k


def fit(name, data, train, test, y):
    start = perf_counter()
    n = len(y)
    rhs = torch.zeros(n,len(train))
    rhs[train, np.arange(len(train))] = 1.
    eye = torch.eye(len(train))
    target = torch.tensor(y[train])
    def evaluate(x):
        p = torch.tensor(x, requires_grad=True)
        b = block(name,data,p,train,train,rhs)+eye*p[-1].exp()
        chol = torch.linalg.cholesky(b)
        alpha = torch.cholesky_solve(target[:,None],chol)
        loss = (target @ alpha[:,0])/2+chol.diag().log().sum()
        grad, = torch.autograd.grad(loss,p)
        return loss.item(), grad.numpy()
    results = [minimize(evaluate,x,jac=True,bounds=bounds,method="L-BFGS-B",
                        options={"maxiter":100,"ftol":1e-9,"gtol":1e-6})
               for x,bounds in starts(name)]
    best = min(results,key=lambda res:res.fun)
    p = torch.tensor(best.x)
    b = block(name,data,p,train,train,rhs)+eye*p[-1].exp()
    alpha = torch.cholesky_solve(target[:,None],torch.linalg.cholesky(b))
    train_s = perf_counter()-start
    start = perf_counter()
    pred = (block(name,data,p,test,train,rhs)@alpha).numpy().ravel()
    return pred, dict(train_s=train_s, pred_s=perf_counter()-start, parameters=best.x.tolist(),
                      nll_without_constant=float(best.fun),success=bool(best.success),
                      status=[str(r.message) for r in results],calls=sum(r.nfev for r in results))


def field(lam, vec, rep):
    rng = np.random.default_rng(17000+rep)
    # Mixture of two full heat spectra, independently normalized by mean marginal variance.
    slow, fast = np.exp(-40*lam), np.exp(-1.5*lam)
    spectrum = .75*slow/slow.mean()+.25*fast/fast.mean()
    latent = vec @ (np.sqrt(spectrum)*rng.normal(size=len(lam)))
    return latent, latent+np.sqrt(NOISE)*rng.normal(size=len(lam))


def mask(coords, rep, regime):
    rng = np.random.default_rng(29000+rep)
    order = rng.permutation(len(coords))
    if regime=="random":
        return order[32:80],order[:32]
    nearest = np.argsort(np.linalg.norm(coords-coords[order[0]],axis=1),kind="stable")[:32]
    return order[~np.isin(order,nearest)][:48],nearest


def run():
    lap, coords = graph()
    lam, vec = linalg.eigh(lap.toarray())  # teacher only, never passed to a student's setup
    np.testing.assert_allclose(lam[0],0,atol=1e-12)
    cache, costs = {}, {}
    # Warm imports, tiny LAPACK and autograd before measuring numerical work.
    dummy = torch.eye(4,requires_grad=True)
    torch.linalg.cholesky(dummy).sum().backward()
    for name in NAMES:
        times = []
        for _ in range(3):
            start = perf_counter()
            cache[name], size = setup(name,lap)
            times.append(perf_counter()-start)
        costs[name] = dict(setup_s=float(np.median(times)),setup_samples=times,basis_bytes=size)
    records = []
    def panel(reps, names, stage):
        for rep in reps:
            latent, y = field(lam,vec,rep)
            for regime in ("random","region"):
                train,test = mask(coords,rep,regime)
                order = np.random.default_rng(500+rep).permutation(names)
                for name in order:
                    pred,row = fit(name,cache[name],train,test,y)
                    records.append(dict(stage=stage,rep=rep,regime=regime,model=str(name),
                        mse=float(np.mean((pred-y[test])**2)),latent_mse=float(np.mean((pred-latent[test])**2)),**row))
    panel(range(3),NAMES,"validation")
    families = [["Poly2"],["Poly4"],["Low4","Low12"],["Hybrid4","Hybrid12"],["Heat"],["Matern1","Matern2"],["GRF"]]
    selected = [min(group,key=lambda name:np.mean([r["mse"] for r in records if r["model"]==name]))
                for group in families]
    print("validation selection",selected,flush=True)
    panel(range(100,105),selected,"assessment")
    (HERE/"results.json").write_text(json.dumps(dict(costs=costs,selected=selected,records=records),indent=1))
    print("completed",len(records),"fits; unsuccessful chosen endpoints",sum(not r["success"] for r in records))


if __name__=="__main__":
    run()
