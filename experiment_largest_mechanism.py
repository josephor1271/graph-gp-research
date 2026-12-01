"""Untimed selected-block references and a bounded sparse LargeST continuation."""
import json
from pathlib import Path
from time import perf_counter
import sys
import warnings

import gpytorch
from linear_operator.utils.warnings import NumericalWarning
import numpy as np
import scipy.sparse as sp
import torch

from experiment_confirmatory_road import build
from experiment_largest_pilot import OUT as PILOT, case, data, learning, prior
from experiment_poly_posterior import sparse

OUT = Path("results/largest_mechanism")
SEEDS = (31, 32, 33)


def load_bank(graph, train, y, seed, walks):
    directory = PILOT/f"walk_seed_{seed}" if seed != 33 else OUT/"walk_seed_33"
    directory.mkdir(exist_ok=True)
    model, _ = build(graph,train,y,directory,seed,"J3",walks)
    tensors = [operator.sparse_csr_tensor for operator in model.covar_module.rw_mats]
    basis = [sp.csr_matrix((x.values().numpy(),x.col_indices().numpy(),x.crow_indices().numpy()),
                           shape=x.shape) for x in tensors]
    return model, basis, prior.sha((directory/f"walks_{walks}.pt").read_bytes())


def coefficients(model, arm):
    if arm == "J3":
        return model.covar_module.modulation_function
    base = model.covar_module.base_kernel
    return model.covar_module.outputscale.sqrt()*torch.stack((torch.ones_like(base.a1), base.a1-4*base.a2, 2*base.a2))


def root(b, basis):
    return b[0]*basis[0] + b[1]*basis[1] + b[2]*basis[2]


def solve(K, y, noise):
    factor = torch.linalg.cholesky(K + torch.diag(noise.expand(len(y))))
    alpha = torch.cholesky_solve(y[:,None],factor)[:,0]
    loss = (y @ alpha + 2*factor.diagonal().log().sum() + len(y)*np.log(2*np.pi))/(2*len(y))
    return loss, alpha


def observed_gram(basis, train):
    selected = [a[train] for a in basis]
    return torch.from_numpy(np.stack([(a @ b.T).toarray() for a in selected for b in selected]))


def rms(x):
    return np.linalg.norm(x)/np.sqrt(len(x))


def reference(model, arm, gram, basis, train, test, y, scale):
    b = coefficients(model,arm)
    K = torch.einsum("i,ijk->jk",torch.outer(b,b).flatten(),gram)
    nll,alpha = solve(K,y[train],model.likelihood.noise)
    gradient = learning.gradient(nll,model)
    feature = root(b.detach().numpy(),basis)
    mean = feature[test] @ (feature[train].T @ alpha.detach().numpy())
    return K.detach(), mean, dict(nll=nll.item(),gradient=gradient.tolist(),
                                  raw_gradient_norm=gradient.norm().item(),rmse=rms(mean-y[test].numpy())*scale)


def forecast(left, right, observed, train, test, y, noise):
    means = left[test] @ (right[train].T @ solve(observed,y[train],noise)[1].numpy())
    return means


def measured(K, mean, model, train, test, y, trace_seed):
    model.train()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    probes = torch.randn((len(train),3),generator=torch.Generator().manual_seed(885))
    with learning.inference(), sparse(len(y),len(train),len(test)):
        torch.testing.assert_close(model.covar_module(train) @ probes,K @ probes,atol=1e-10,rtol=1e-9)
        torch.manual_seed(trace_seed)
        loss = -mll(model(train),y[train])
        gradient = learning.gradient(loss,model)
        predicted,residual = learning.prediction(model,train,test,y)
    return dict(nll=loss.item(),gradient=gradient.tolist(),residual=residual,
                max_prediction_error=np.abs(predicted.numpy()-mean).max().item())


def variance_terms(L, square):
    L = L.tocsr()
    # Uniform CSR-slot choice, survival 1/2. This includes stored diagonal slots.
    H = sp.diags(2*np.diff(L.indptr),dtype=L.dtype) @ L.multiply(L)
    rowdot = lambda a,b: np.asarray(a.multiply(b).sum(axis=1)).ravel()
    total = np.asarray(H.sum(axis=1)).ravel()
    return (total-rowdot(L,L), H@L.diagonal()-rowdot(L,square), H@total-rowdot(square,square))


def comparisons(b, noise, exact, sampled, train, test, y, scale, variances, walks):
    F = root(b,exact)
    Ft = F[train]
    K = torch.from_numpy((Ft @ Ft.T).toarray())
    shift = (b[1]**2*variances[0] + 2*b[1]*b[2]*variances[1] + b[2]**2*variances[2])[train]/walks
    assert shift.min() >= -1e-12
    mean = forecast(F,F,K,train,test,y,noise)
    expected = forecast(F,F,K+torch.diag(torch.from_numpy(shift)),train,test,y,noise)
    truth = y[test].numpy()
    def score(pred):
        return dict(rmse=rms(pred-truth)*scale, displacement=rms(pred-mean)*scale)
    result = dict(exact=score(mean),expected=score(expected),mean_diagonal_shift=shift.mean(),
                  max_diagonal_shift=shift.max(), shift_over_noise=shift.mean()/noise.item(), banks={})
    for seed,basis in sampled.items():
        Z = root(b,basis)
        Zt = Z[train]
        realized = torch.from_numpy((Zt @ Zt.T).toarray())
        exact_test = forecast(F,Z,realized,train,test,y,noise)
        full = forecast(Z,Z,realized,train,test,y,noise)
        result["banks"][seed] = dict(exact_test=score(exact_test),full=score(full),
                                    sampling_test_displacement=rms(full-exact_test)*scale,
                                    relative_gram=(realized-K).norm().item()/K.norm().item())
    return result


def continuation(model, arm, gram, basis, train, test, y, scale, trace_seed):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0.)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood,model)
    obs = torch.from_numpy(train)
    sparse_s = 0.
    report = {}
    torch.manual_seed(trace_seed)
    with learning.inference():
        for step in (50,100):
            start = perf_counter()
            for _ in range(50):
                optimizer.zero_grad()
                loss = -mll(model(obs),y[obs])
                loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step()
            sparse_s += perf_counter()-start
            _, _, row = reference(model,arm,gram,basis,train,test,y,scale)
            row["sparse_s"] = sparse_s
            report[step] = row
    return report


def run(index, kind, extend):
    assert index in (0,1,2) and kind in ("random","regional")
    graph,L,flows,points = data()
    train,test,y,_,scale = case(flows,points,index,kind)
    observed,targets = train.numpy(),test.numpy()
    trace_seed = 781000 + len(y) + 3100000
    checksums = {name: digest for digest,name in (line.split(maxsplit=1) for line in
                 (PILOT/"SHA256SUMS").read_text().splitlines())}
    saved = {}
    for arm in ("Poly2","J3"):
        name = f"case_{index}_{kind}_{arm}.json"
        payload = (PILOT/name).read_bytes()
        assert checksums[name]==prior.sha(payload)
        saved[arm] = json.loads(payload)
    walk_count = saved["J3"]["walks"]
    assert all(x["split_sha"]==prior.sha(observed.tobytes()+targets.tobytes()) for x in saved.values())
    square = L@L
    exact = [sp.eye(len(y),format="csr"),L.tocsr(),square.tocsr()]
    banks, hashes = {}, {}
    for seed in (SEEDS if not extend else (31,)):
        j3,banks[seed],hashes[seed] = load_bank(graph,train,y,seed,walk_count)
        if seed==31:
            original = j3
    poly,_ = build(graph,train,y,PILOT,31,"Poly2")
    input_hashes = {name:prior.sha((PILOT/name).read_bytes()) for name in ("laplacian.npz","development.npz")}
    report = dict(index=index,kind=kind,walks=walk_count,bank_hashes=hashes,input_hashes=input_hashes,arms={})
    covariances = {}
    for arm,model,basis in (("Poly2",poly,exact),("J3",original,banks[31])):
        with torch.no_grad():
            for key,param in model.named_parameters():
                param.copy_(torch.tensor(saved[arm]["final"][key]))
        gram = observed_gram(basis,observed)
        K,mean,record = reference(model,arm,gram,basis,observed,targets,y,scale)
        record["inference"] = measured(K,mean,model,train,test,y,trace_seed)
        assert abs(record["inference"]["nll"]-saved[arm]["nll"])<1e-8
        assert abs(record["rmse"]-saved[arm]["rmse"])<max(.02,scale*.002)
        record.update(b=coefficients(model,arm).detach().tolist(),noise=model.likelihood.noise.item(),
                      archived_rmse=saved[arm]["rmse"])
        covariances[arm] = K.numpy()
        if extend:
            record["continuation"] = continuation(model,arm,gram,basis,observed,targets,y,scale,trace_seed)
        else:
            record["comparisons"] = comparisons(np.array(record["b"]),model.likelihood.noise.detach(),
                exact,banks,observed,targets,y,scale,variance_terms(L,square),walk_count)
        report["arms"][arm] = record
    tag = f"{'continuation' if extend else 'endpoint'}_{index}_{kind}"
    if not extend:
        np.savez_compressed(OUT/f"{tag}.npz",train=observed,**covariances)
    (OUT/f"{tag}.json").write_text(json.dumps(report,indent=2))
    print(tag,[(a,x["rmse"],x["nll"]) for a,x in report["arms"].items()],flush=True)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error",category=NumericalWarning)
    OUT.mkdir(exist_ok=True)
    stage = sys.argv[1]
    if stage == "continue":
        run(0,sys.argv[2],True)
    elif stage == "endpoint":
        run(int(sys.argv[2]),sys.argv[3],False)
    else:
        raise ValueError(f"Unknown stage: {stage}")
