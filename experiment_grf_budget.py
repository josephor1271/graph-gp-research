"""Training-only shifted-walk budget screen and matched sparse refits."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

import gpytorch
from linear_operator.utils.warnings import NumericalWarning
import numpy as np
import scipy.sparse as sp
import torch

import experiment_confirmatory_road as road
import experiment_largest_mechanism as mechanism
from experiment_grf_representation import ShiftedFeatures, bases, scipy_bank, shift, tensor
from experiment_largest_pilot import case, data, learning, prior
from experiment_poly_posterior import sparse

OUT = Path("results/grf_budget")
MENU = (16,32,64,128,256,512,1024)
SEEDS = (31,32,33)
SETTINGS = Path("GRF_BUDGET_SELECTION.json")
REGIMES = ("random","regional","road")


def inputs(kind, index):
    if kind != "road":
        graph,L,flows,points = data()
        train,test,y,center,scale = case(flows,points,index,kind)
        return graph,L,torch.from_numpy(flows[index]),train,test
    with patch.object(prior,"OUT",OUT/"road_inputs"):
        graph,ys,train,test,scales,directory,fingerprint,_ = prior.inputs(5000,0)
    archived = json.loads(Path("results/scalable_road/case_5000_H_Poly2.json").read_text())
    assert archived["fingerprint"]==fingerprint
    L = sp.load_npz(directory/"laplacian_5000.npz").tocsc()
    return graph,L,ys[0]*scales[0],train,test


def standardized(raw, train):
    scale = raw[train].std(unbiased=False)
    return (raw-raw[train].mean())/scale,scale.item()


def bank(A, train, y, seed, W):
    directory = OUT/f"n{len(y)}_s{seed}"
    directory.mkdir(exist_ok=True)
    return road_build(A,train,y,directory,seed,"J3",W)


road_build = road.build


def observed(root, train):
    Z = root[train]
    return torch.from_numpy((Z @ Z.T).toarray())


def check_prediction(model, exact_mean, train, test, y):
    model.train()
    with learning.inference(),sparse(len(y),len(train),len(test)):
        mean,residual = learning.prediction(model,train,test,y)
    mean_error = float(np.max(np.abs(mean.numpy()-exact_mean)))
    return residual,mean_error


def screen(kind):
    graph,L,_,_,_ = inputs(kind,0)
    exact = bases(L)["L"]
    A = tensor(bases(L)["A"][1])
    rows, splits = [], []
    for index in range(1 if kind=="road" else 3):
        _,_,raw,outer,test = inputs(kind,index)
        border = 3*len(outer)//4
        train,val = outer[:border],outer[border:]
        assert not np.intersect1d(val,test).size
        splits.append(dict(index=index,inner=prior.sha(outer.numpy().tobytes()),
                           outer=prior.sha(outer.numpy().tobytes()+test.numpy().tobytes())))
        y,scale = standardized(raw,train)
        params = []
        def remember(model):
            params.append((mechanism.coefficients(model,"Poly2").detach().numpy(),
                           model.likelihood.noise.detach()))
        model,_ = road_build(graph,train,y,OUT,index,"Poly2")
        remember(model)
        def checkpoint(step,model,elapsed):
            remember(model)
        road.fit_operator(graph,train,val,y,OUT,index,"Poly2",25,checkpoint)
        states = []
        for b,noise in params:
            F = mechanism.root(b,exact)
            K = observed(F,train.numpy())
            mu = mechanism.forecast(F,F,K,train.numpy(),val.numpy(),y,noise)
            rmse = mechanism.rms(mu-y[val].numpy())*scale
            states.append((shift(b),noise,K,rmse))
        for seed in SEEDS:
            for W in MENU:
                model,walk = bank(A,train,y,seed,W)
                matrices = scipy_bank(model)
                for state,(c,noise,K,ref_rmse) in enumerate(states):
                    F = mechanism.root(c,matrices)
                    G = observed(F,train.numpy())
                    exact_mean = mechanism.forecast(F,F,G,train.numpy(),val.numpy(),y,noise)
                    score = mechanism.rms(exact_mean-y[val].numpy())*scale
                    model.covar_module.initialize(raw_modulation_function=torch.from_numpy(c))
                    model.likelihood.noise = noise
                    row = dict(index=index,state=state,seed=seed,W=W,rmse=score,reference=ref_rmse,
                               excess=score/ref_rmse-1,gram=float((G-K).norm()/K.norm()),sampling=walk,
                               nnz=sum(m.nnz for m in matrices))
                    try:
                        row["residual"],row["mean_error"] = check_prediction(model,exact_mean,train,val,y)
                        model.train()
                        model.eval()
                        with learning.inference(),torch.no_grad(),gpytorch.settings.skip_posterior_variances(True):
                            start = perf_counter()
                            model(val).mean
                            row["prediction"] = perf_counter()-start
                    except NumericalWarning as error:
                        row["failure"] = str(error)
                    rows.append(row)
    eligible = []
    for W in MENU:
        group = [r for r in rows if r["W"]==W]
        cells = {(r["index"],r["state"]) for r in group}
        if max(median(r["excess"] for r in group if (r["index"],r["state"])==c) for c in cells)<=.01 and all(
                r["excess"]<=.02 and r.get("residual",1)<=2e-4 and r.get("mean_error",1)<=.002 for r in group):
            eligible.append(W)
    (OUT/f"screen_{kind}.json").write_text(json.dumps(dict(rows=rows,splits=splits,eligible=eligible),indent=2))
    print(kind,"eligible",eligible,flush=True)


def fit(kind,index,W,repeat):
    chosen = json.loads(SETTINGS.read_text())
    raw_screen = (OUT/f"screen_{kind}.json").read_bytes()
    assert chosen[kind]["sha256"]==prior.sha(raw_screen)
    assert W in [0,*chosen[kind]["fit"]]
    assert index in (0,1) and (kind!="road" or index==0) and repeat in (34,35)
    graph,L,raw,train,test = inputs(kind,index)
    split = prior.sha(train.numpy().tobytes()+test.numpy().tobytes())
    assert split==json.loads(raw_screen)["splits"][index]["outer"]
    y,scale = standardized(raw,train)
    exact_basis = bases(L)["L"]
    A = tensor(bases(L)["A"][1])
    trace_replicate = index
    prepared = {}
    if W:
        bank(A,train,y,repeat,W)

    def build_matched(graph, train, y, directory, r, arm, walks=None):
        model,_ = road_build(graph,train,y,OUT,r,"Poly2")
        walk = 0.
        if W:
            native,walk = bank(A,train,y,repeat,W)
            base = ShiftedFeatures(graph)
            base.rw_mats = native.covar_module.rw_mats
            model.covar_module.base_kernel = base
            prepared["native"] = native
        prepared["model"] = model
        return model,walk

    model,_ = build_matched(graph,train,y,OUT,trace_replicate,"Poly2")
    sampled_basis = scipy_bank(prepared["native"]) if W else exact_basis
    gram = mechanism.observed_gram(sampled_basis,train.numpy())
    exact_gram = mechanism.observed_gram(exact_basis,train.numpy())
    trace_seed = 781000+len(y)+100000*trace_replicate

    def audit(model):
        coefficient = mechanism.coefficients
        with patch.object(mechanism,"coefficients",lambda m,a:shift(coefficient(m,a)) if W else coefficient(m,a)):
            K,mu,stats = mechanism.reference(model,"Poly2",gram,sampled_basis,train.numpy(),test.numpy(),y,scale)
        stats["numerical"] = mechanism.measured(K,mu,model,train,test,y,trace_seed)
        b = coefficient(model,"Poly2").detach()
        K_exact = torch.einsum("i,ijk->jk",torch.outer(b,b).flatten(),exact_gram)
        stats["relative_gram"] = float((K-K_exact).norm()/K_exact.norm())
        return stats

    initial = audit(model)
    model = None
    with patch.object(road,"build",build_matched):
        mean,row = road.fit_operator(graph,train,test,y,OUT,trace_replicate,"Poly2",100)
    final = audit(prepared["model"])
    row.update(kind=kind,index=index,W=W,repeat=repeat,initial=initial,exact_endpoint=final,
               split=split,rmse=float(scale*mechanism.rms(mean-y[test].numpy())),
               nnz=sum(m.nnz for m in sampled_basis) if W else L.nnz)
    row["amortized"] = sum(row[k] for k in ("setup","training","prediction"))
    row["standalone"] = row["amortized"]+row["walk"]
    row["qualified"] = all(s["numerical"]["residual"]<=2e-4 and s["numerical"]["max_prediction_error"]<=.002
                           for s in (initial,final))
    (OUT/f"fit_{kind}_{index}_{W}_{repeat}.json").write_text(json.dumps(row,indent=2))
    print(kind,index,W,repeat,row["rmse"],row["standalone"],row["qualified"],flush=True)


if __name__=="__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error",category=NumericalWarning)
    OUT.mkdir(exist_ok=True)
    stage,kind,*args = sys.argv[1:]
    assert kind in REGIMES
    if stage=="screen":
        screen(kind)
    elif stage=="fit":
        fit(kind,*map(int,args))
