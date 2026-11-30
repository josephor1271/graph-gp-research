"""Development qualification and one paired LargeST case at a time."""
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
import torch

from experiment_confirmatory_road import build, fit_operator, heat_context
from experiment_largest_data import OUT, idw, split
from experiment_poly_posterior import sparse
from experiment_scalable_road import learning, precision_case, prior, timed
from experiment_scalable_road_checks import stress
import experiment_road_precision as precision

OPERATORS = {"Poly2":"Poly", "Heat6":"Heat", "HeatWide":"Heat", "J3":"General"}
WALKS = (128,512,1024)


def data():
    L = sp.load_npz(OUT/"laplacian.npz").tocoo()
    graph = torch.sparse_coo_tensor(np.stack((L.row,L.col)), L.data,L.shape).coalesce()
    saved = np.load(OUT/"development.npz")
    return graph,L.tocsc(),saved["flow"],saved["points"]


def case(flows, points, i, kind):
    flow = flows[i]
    train,test = split(i,kind,points,flow)
    center,scale = flow[train].mean(),flow[train].std()
    return torch.from_numpy(train), torch.from_numpy(test), torch.from_numpy((flow-center)/scale), center,scale


def bank(seed):
    directory = OUT/f"walk_seed_{seed}"
    directory.mkdir(exist_ok=True)
    graph,_,flows,points = data()
    train,_,y,_,_ = case(flows,points,0,"random")
    for walks in WALKS:
        _,elapsed = build(graph,train,y,directory,seed,"J3",walks)
        print(seed,walks,elapsed,flush=True)


def qualify():
    graph,L,flows,points = data()
    train,test,y,_,scale = case(flows,points,0,"random")

    def gates(arm, directory, walks, seed):
        small = train[:128],test[:128]
        model,_ = build(graph,small[0],y,directory,seed,arm,walks)
        override = patch.object(prior,"second_state",stress) if arm=="HeatWide" else patch.object(prior,"second_state",prior.second_state)
        with heat_context(arm), override:
            groups = learning.numerical(model,OPERATORS[arm],*small,y)["groups"]
        budget = next(((p,l) for p,l in learning.MENU if
                       all(g["passed"] for g in groups if (g["probes"],g["lanczos"])==(p,l))),None)
        if budget:
            model,_ = build(graph,train,y,directory,seed,arm,walks)
            with heat_context(arm),learning.inference(*budget),sparse(len(y),len(train),len(test)):
                loss = -gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood,model)(model(train),y[train])
                loss.backward()
                _,residual = learning.prediction(model,train,test,y)
                assert residual<=2e-4
        return dict(budget=budget,groups=groups)

    report = {a:gates(a,OUT,None,31) for a in OPERATORS if a!="J3"}
    ids = train[:36].numpy()
    local = L[ids][:,ids].tocsc()
    dense = torch.from_numpy(local.toarray())
    obs = y[train[:18]]
    errors = {}
    for power in (1,2):
        params = torch.tensor([.3,-1.,-.5],requires_grad=True)
        K = params[0].exp()*torch.linalg.matrix_power(torch.linalg.inv(dense+params[1].exp()*torch.eye(36)),power)
        nll,mean,_ = learning.posterior(K,obs,params[2].exp())
        gradient, = torch.autograd.grad(nll,params)
        def objective(p):
            return precision.posterior(local,np.arange(18),obs.numpy(),p,power)
        x = params.detach().numpy()
        a,b,_ = objective(x)
        err = max(abs(a-nll.item()),np.max(np.abs(b[18:]-mean.detach().numpy())),
                  np.max(np.abs(precision.gradient(lambda p:objective(p)[0],x)-gradient.numpy())))
        assert err<1e-7
        errors[power] = float(err)
    report["precision_errors"] = errors
    report["screen"] = {}
    for kind in ("random","regional"):
        screen = []
        for seed in (31,32):
            directory = OUT/f"walk_seed_{seed}"
            for i in range(2):
                obs,targets,truth,_,scale = case(flows,points,i,kind)
                for walks in WALKS:
                    model,_ = build(graph,obs,truth,directory,seed,"J3",walks)
                    with learning.inference():
                        mean,residual = learning.prediction(model,obs,targets,truth)
                    assert residual<=2e-4
                    screen.append(dict(seed=seed,case=i,walks=walks,rmse=float(scale*(mean-truth[targets]).square().mean().sqrt())))
        report["screen"][kind] = screen
    report["J3"] = {}
    for kind,rows in report["screen"].items():
        for w in WALKS:
            refs = {(x["seed"],x["case"]):x["rmse"] for x in rows if x["walks"]==1024}
            if all(x["rmse"] <= 1.01*refs[x["seed"],x["case"]] for x in rows if x["walks"]==w):
                record = report["J3"].get(w)
                if record is None:
                    record = gates("J3",OUT/"walk_seed_31",w,31)
                report["J3"][w] = record
                if record["budget"]:
                    report[kind] = w
                    break
    (OUT/"qualification.json").write_text(json.dumps(report,indent=2))
    print({a: report[a]["budget"] for a in OPERATORS if a!="J3"},report.get("random"),report.get("regional"),flush=True)


def score(index,kind,arm):
    out = OUT/f"case_{index}_{kind}_{arm}.json"
    if out.exists():
        raise FileExistsError(out)
    selection = json.loads(Path("LARGEST_SELECTION.json").read_text())
    assert selection["qualification_sha256"] == prior.sha((OUT/"qualification.json").read_bytes())
    graph,L,flows,points = data()
    train,test,y,center,scale = case(flows,points,index,kind)
    observed = flows[index,train]
    started = perf_counter()
    if arm in OPERATORS:
        qualified = json.loads((OUT/"qualification.json").read_text())
        walks = qualified.get(kind) if arm=="J3" else None
        record = qualified["J3"].get(str(walks),{}) if arm=="J3" else qualified[arm]
        if not record.get("budget"):
            print(arm, "excluded by numerical gates")
            return
        directory = OUT/"walk_seed_31" if arm=="J3" else OUT
        prediction,row = fit_operator(graph,train,test,y,directory,31,arm,100,walks=walks,budget=record["budget"])
        prediction = prediction*scale+center
        row["walks"] = walks
        row["budget"] = record["budget"]
    elif arm in ("M1","M2"):
        prediction,row = precision_case(L,train.numpy(),test.numpy(),y.numpy(),int(arm[1]),profile=True)
        prediction = prediction*scale+center
    else:
        prediction = np.full(len(test),center) if arm=="Mean" else idw(points,train,test,observed)
        row = dict(setup=0.,walk=0.,training=0.,prediction=perf_counter()-started)
    adjacency = L.tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1)
    distance = dijkstra(adjacency,directed=False,indices=train.numpy(),min_only=True,unweighted=True)[test.numpy()]
    error = prediction-flows[index,test]
    assert np.isfinite(error).all() and row.get("residual",0)<=2e-4
    row.update(index=index,kind=kind,arm=arm,rmse=float(np.sqrt(np.mean(error**2))),
               mae=float(np.mean(np.abs(error))),train=len(train),test=len(test),
               blind=int(np.sum(distance>4)), rmse_blind=float(np.sqrt(np.mean(error[distance>4]**2))) if np.any(distance>4) else None,
               rmse_covered=float(np.sqrt(np.mean(error[distance<=4]**2))) if np.any(distance<=4) else None,
               split_sha=prior.sha(train.numpy().tobytes()+test.numpy().tobytes()),
               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024))
    row["amortized"] = row["setup"]+row["training"]+row["prediction"]
    row["standalone"] = row["amortized"]+row["walk"]
    out.write_text(json.dumps(row,indent=2))
    print(out,row["rmse"],row["standalone"],flush=True)


if __name__=="__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error",category=NumericalWarning)
    if sys.argv[1]=="bank":
        bank(int(sys.argv[2]))
    elif sys.argv[1]=="qualify":
        qualify()
    else:
        score(int(sys.argv[1]),*sys.argv[2:])
