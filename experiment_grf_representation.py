"""Development-only comparison of two walk representations of one root."""
from fractions import Fraction

import gpytorch
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

from linear_operator.utils.warnings import NumericalWarning
import numpy as np
import scipy.sparse as sp
import torch

import experiment_confirmatory_road as road
from experiment_confirmatory_road import build as build_model
from experiment_largest_mechanism import (
    OUT as ENDPOINTS, SEEDS, comparisons, load_bank, measured, observed_gram,
    reference, root, variance_terms,
)
from experiment_largest_pilot import case, data, learning, prior
from experiment_operator_pilot import MatchedFeatures, root_coeff
from experiment_poly_posterior import sparse

OUT = Path("results/grf_representation")


def shift(b):
    if torch.is_tensor(b):
        return torch.stack((b.sum(), -b[1]-2*b[2], b[2]))
    return np.array((b.sum(), -b[1]-2*b[2], b[2]))


class ShiftedFeatures(MatchedFeatures):
    """Use the same fitted coordinates and change only the features."""
    @property
    def modulation_function(self):
        return shift(root_coeff(self))


def tensor(matrix):
    mat = matrix.tocoo()
    return torch.sparse_coo_tensor(np.stack((mat.row,mat.col)),mat.data,mat.shape).coalesce()


def bases(L):
    I = sp.eye(L.shape[0],format="csr")
    A = (I-L).tocsr()
    A.eliminate_zeros()
    return {"L": (I,L.tocsr(),(L@L).tocsr()), "A": (I,A,(A@A).tocsr())}


def check_enumeration():
    # Exact prefix probabilities for an unweighted 5-cycle, 4-clique,
    # and a weighted component with an isolated vertex.
    sys.path.insert(0,str(Path("theory/task_a").resolve()))
    from verify_moments import paths

    cycle = np.roll(np.eye(5),1,axis=0)+np.roll(np.eye(5),-1,axis=0)
    clique = np.ones((4,4))-np.eye(4)
    weighted = np.array([[0.,2.,.4,0.],[2.,0.,1.,0.],[.4,1.,0.,0.],[0.,0.,0.,0.]])
    b = np.array([1.,-2.15,.9])
    for adjacency in (cycle,clique,weighted):
        degree = adjacency.sum(axis=1)
        scale = 1/np.sqrt(np.where(degree>0,degree,1))
        unit = adjacency*scale[:,None]*scale
        L = sp.csr_matrix(np.diag(degree>0)-unit)
        for label,(I,M,M2) in bases(L).items():
            c = b if label=="L" else shift(b)
            F = root(c,(I,M,M2)).toarray()
            v1,cross,v2 = variance_terms(M,M2)
            actual = v1*c[1]**2+2*c[1]*c[2]*cross+v2*c[2]**2
            graph = [list(zip(M.indices[a:z],M.data[a:z])) for a,z in zip(M.indptr[:-1],M.indptr[1:])]
            for i in range(L.shape[0]):
                expected, mean = 0., np.zeros(L.shape[0])
                for p,_,steps in paths(graph,i,2,Fraction(1,2)):
                    feature = np.zeros(L.shape[0])
                    for f,(j,v) in zip(c,steps):
                        if j>=0:
                            feature[j]+=float(f*v)
                    mean += float(p)*feature
                    expected += float(p)*np.square(feature-F[i]).sum()
                np.testing.assert_allclose(mean,F[i],atol=1e-12)
                np.testing.assert_allclose(expected,actual[i],atol=1e-12)
            if adjacency is not weighted:
                d = degree[0]
                tau,kappa = (np.linalg.matrix_power(unit,k).diagonal() for k in (3,4))
                q = .5
                t = (d+1)**2/(d*q)
                formula = (b[1]**2*(t-1-1/d)+2*b[1]*b[2]*(t-1-3/d+tau)
                           +b[2]**2*(t*t-1-6/d+4*tau-kappa)) if label=="L" else (
                               c[1]**2*(1/q-1/d)-2*c[1]*c[2]*tau+c[2]**2*(1/q**2-kappa))
                np.testing.assert_allclose(actual,formula,atol=1e-12)


def file_bank(label, seed):
    directory = OUT/f"{label}_{seed}"
    directory.mkdir(exist_ok=True)
    return directory


def initialize(graph, train, y, directory, walks, seed):
    return build_model(graph,train,y,directory,seed,"J3",walks)


def scipy_bank(native):
    return [sp.csr_matrix((s.values().numpy(),s.col_indices().numpy(),s.crow_indices().numpy()),shape=s.shape)
            for s in (op.sparse_csr_tensor for op in native.covar_module.rw_mats)]


def fixed():
    check_enumeration()
    graph,L,flows,points = data()
    representations = bases(L)
    operators = {"L":graph,"A":tensor(representations["A"][1])}
    isolates = np.diff(L.tocsr().indptr)==0
    assert (representations["A"][1].diagonal()[isolates]==1).all()
    rows = []
    for kind,W in (("random",1024),("regional",128)):
        train,_,y,_,_ = case(flows,points,0,kind)
        banks = {}
        for seed in SEEDS:
            _,archive,_ = load_bank(graph,train,y,seed,W)
            for label in ("L","A"):
                native,elapsed = initialize(operators[label],train,y,file_bank(label,seed),W,seed)
                sampled = scipy_bank(native)
                if label=="L":
                    assert all((a-b).nnz==0 for a,b in zip(archive,sampled))
                banks[label,seed] = (sampled,elapsed)
        for index in range(3):
            train,test,y,_,scale = case(flows,points,index,kind)
            previous = json.loads((ENDPOINTS/f"endpoint_{index}_{kind}.json").read_text())
            assert previous["walks"]==W
            for arm,endpoint in previous["arms"].items():
                b = np.array(endpoint["b"])
                difference = root(b,representations["L"])-root(shift(b),representations["A"])
                assert np.max(np.abs(difference.data),initial=0)<1e-12
                for label,basis in representations.items():
                    c = b if label=="L" else shift(b)
                    matrices = {s:banks[label,s][0] for s in SEEDS}
                    v1,cross,v2 = variance_terms(basis[1],basis[2])
                    bias = (c[1]**2*v1+2*c[1]*c[2]*cross+c[2]**2*v2)/W
                    record = comparisons(c,torch.tensor(endpoint["noise"]),basis,matrices,train.numpy(),
                                         test.numpy(),y,scale,(v1,cross,v2),W)
                    assert abs(record["exact"]["rmse"]-endpoint["comparisons"]["exact"]["rmse"])<1e-8
                    for seed,sampled in matrices.items():
                        z = root(c,sampled)[train.numpy()]
                        f = root(c,basis)[train.numpy()]
                        diag = np.asarray(z.multiply(z).sum(axis=1)-f.multiply(f).sum(axis=1)).ravel()
                        native, _ = initialize(operators[label],train,y,file_bank(label,seed),W,seed)
                        native.covar_module.initialize(raw_modulation_function=torch.from_numpy(c))
                        native.likelihood.noise = endpoint["noise"]
                        times = []
                        with learning.inference(),torch.no_grad(),gpytorch.settings.skip_posterior_variances(True):
                            with sparse(len(y),len(train),len(test)):
                                mean,residual = learning.prediction(native,train,test,y)
                            for _ in range(3):
                                native.train()
                                native.eval()
                                start = perf_counter()
                                native(test).mean
                                times.append(perf_counter()-start)
                        score = float(scale*(mean-y[test]).square().mean().sqrt())
                        exact_rmse = record["banks"][seed]["full"]["rmse"]
                        assert residual<=2e-4 and abs(score-exact_rmse)<max(.02,scale*.002)
                        rows.append(dict(index=index,kind=kind,arm=arm,operator=label,seed=seed,W=W,
                                         bias=record["mean_diagonal_shift"],isolated_bias=float(bias[isolates].mean()),
                                         diagonal_rms=float(np.sqrt(np.mean(diag**2))),
                                         gram_error=record["banks"][seed]["relative_gram"],
                                         rmse=exact_rmse,exact_rmse=record["exact"]["rmse"],
                                         expected_rmse=record["expected"]["rmse"],prediction_s=median(times),
                                         residual=residual,sampling_s=banks[label,seed][1],
                                         feature_nnz=[m.nnz for m in sampled]))
    gate = {}
    for kind in ("random","regional"):
        score = [r for r in rows if r["kind"]==kind and r["arm"]=="Poly2"]
        ratio = median([r["gram_error"] for r in score if r["operator"]=="A"])/median(
                       [r["gram_error"] for r in score if r["operator"]=="L"])
        gate[kind] = ratio
    (OUT/"fixed.json").write_text(json.dumps(dict(rows=rows,gate=gate),indent=2))
    print("Median Gram error ratios A/L",gate,flush=True)


def learn(label,kind):
    frozen = json.loads((OUT/"fixed.json").read_text())
    assert max(frozen["gate"].values())<=.5
    graph,L,flows,points = data()
    W = 1024 if kind=="random" else 128
    train,test,y,_,scale = case(flows,points,0,kind)
    polynomial = bases(L)
    operator = tensor(polynomial["A"][1]) if label=="A" else graph
    exact = polynomial["L"]
    seed = 31
    holder = {}

    def matched(graph, train, y, directory, seed, arm, walks):
        model,_ = build_model(graph,train,y,OUT,seed,"Poly2")
        elapsed = 0.
        if label!="Poly2":
            native,elapsed = initialize(operator,train,y,file_bank(label,seed),W,seed)
            cls = ShiftedFeatures if label=="A" else MatchedFeatures
            base = cls(graph)
            base.rw_mats = native.covar_module.rw_mats
            model.covar_module.base_kernel = base
            holder["native"] = native
        holder["model"] = model
        return model,elapsed

    # Separate guarded starting-state check. Keep dense references outside the timer.
    model,_ = matched(graph,train,y,OUT,seed,"Poly2",None)
    basis = scipy_bank(holder["native"]) if label!="Poly2" else exact
    gram = observed_gram(basis,train.numpy())
    def state(model):
        arm = "Poly2"
        if label=="A":
            # Reference coefficients are in the shifted basis, including the fitted amplitude.
            import experiment_largest_mechanism as mechanism
            coeff = mechanism.coefficients
            with patch.object(mechanism,"coefficients",lambda m,a:shift(coeff(m,a))):
                return reference(model,arm,gram,basis,train.numpy(),test.numpy(),y,scale)
        return reference(model,arm,gram,basis,train.numpy(),test.numpy(),y,scale)
    trace_seed = 781000+len(y)+100000*seed
    K,mean,initial = state(model)
    initial["inference"] = measured(K,mean,model,train,test,y,trace_seed)
    # fit_operator uses the original sparse AdamW loop and cold prediction.
    with patch.object(road,"build",matched):
        prediction,row = road.fit_operator(graph,train,test,y,OUT,seed,"Poly2",100)
    model = holder["model"]
    K,mean,final = state(model)
    final["inference"] = measured(K,mean,model,train,test,y,trace_seed)
    assert all(s["inference"]["residual"]<=2e-4 and s["inference"]["max_prediction_error"]<=.002
               for s in (initial,final))
    row.update(arm=label,kind=kind,walks=W if label!="Poly2" else 0,rmse=final["rmse"],
               iterative_rmse=float(scale*np.sqrt(np.mean((prediction-y[test].numpy())**2))),
               initial=initial,finite=final,
               transported=reference(model,"Poly2",observed_gram(exact,train.numpy()),exact,
                                     train.numpy(),test.numpy(),y,scale)[2],
               amortized=row["setup"]+row["training"]+row["prediction"])
    row["standalone"] = row["amortized"]+row["walk"]
    (OUT/f"fit_{kind}_{label}.json").write_text(json.dumps(row,indent=2))
    print(kind,label,row["rmse"],row["standalone"],flush=True)


if __name__=="__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error",category=NumericalWarning)
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=="fixed":
        fixed()
    elif sys.argv[1]=="learn":
        learn(*sys.argv[2:])
