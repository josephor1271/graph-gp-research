"""One isolated, paired road development case. See SCALABLE_ROAD_PROTOCOL.md."""
from contextlib import contextmanager, nullcontext
import json
import resource
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

import gpytorch
import linear_operator.utils as utils
from linear_operator.utils.warnings import NumericalWarning
import numpy as np
from scipy.optimize import minimize
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import torch

from experiment_scalable_road_checks import wide, wide_context
from experiment_scalable_road_replay import OUT, archive, high, learning, prior
import experiment_road_precision as precision


@contextmanager
def iterations():
    original = utils.linear_cg
    counts = []
    def counted(action, *args, **kwargs):
        calls = 0
        def multiply(rhs):
            nonlocal calls
            calls += 1
            return action(rhs)
        result = original(multiply, *args, **kwargs)
        counts.append(calls - 1)
        return result
    with patch.object(utils, "linear_cg", counted):
        yield counts


def timed(function, *args):
    start = perf_counter()
    value = function(*args)
    return value, perf_counter()-start


def precision_case(L, train, test, y, power, profile=False):
    start = perf_counter()
    x = np.array([0., 0., np.log(.6932471805599453)])
    obs = y[train]
    row = dict(setup=perf_counter()-start, walk=0., source="fresh")
    def action():
        _, factor = precision.prior_factor(L, x[1])
        rhs = np.zeros(len(y))
        rhs[train] = obs
        return precision.covariance(factor, power, np.exp(x[0]), rhs)[train]
    _, row["action_s"] = timed(action)
    evals = 0
    def objective(params):
        nonlocal evals
        evals += 1
        return precision.posterior(L, train, obs, params, power)[0]
    row["initial_nll"], row["initial_nll_s"] = timed(objective, x)
    def predict(params):
        return precision.posterior(L, train, obs, params, power, mean_only=True)
    _, row["initial_prediction_s"] = timed(predict, x)
    evals = 0
    gradient_s = 0.
    def jac(params):
        nonlocal gradient_s
        value, elapsed = timed(precision.gradient, objective, params)
        gradient_s += elapsed
        return value
    start = perf_counter()
    fit = minimize(objective, x, jac=jac,
                   bounds=[(-8,8),(-6,4),(-9,2)], method="L-BFGS-B",
                   options=dict(maxiter=100, gtol=1e-5, ftol=1e-9))
    row.update(training=perf_counter()-start, steps=fit.nit, objective_evals=evals,
               convergence=fit.message, final=fit.x.tolist(), nll=float(fit.fun))
    assert fit.success, fit.message
    if profile:
        row.update(gradient_s=gradient_s, gradient_evals=fit.njev, fill={})
        precision.posterior(L, train, obs, fit.x, power, fill=row["fill"])
    mean, row["prediction"] = timed(predict, fit.x)
    s,h,v = fit.x
    alpha = (obs-mean[train])/np.exp(v)
    rhs = np.zeros(len(mean))
    rhs[train] = alpha
    _, base = precision.prior_factor(L,h)
    residual = precision.covariance(base,power,np.exp(s),rhs)[train]+np.exp(v)*alpha-obs
    row["residual"] = np.linalg.norm(residual)/np.linalg.norm(obs)
    return mean[test], row


def operator_case(graph, train, test, y, directory, fingerprint, regime, arm, budget):
    n = len(y)
    old = archive()/"learned_kernel_scaling_final"
    higher = archive()/"higher_degree_scaling"
    g = "HML".index(regime)
    start = perf_counter()
    walk = 0.
    if arm in ("Poly4","J5"):
        w = 4096 if arm=="J5" else 0
        bank_dir = higher if (higher/f"n{n}_r0_J5_W4096.json").exists() else OUT
        with patch.object(high,"OUT",bank_dir):
            mats, walk = high.walks(graph,0,w)
        start = perf_counter()
        model = high.model4(graph,train,y,mats)
        endpoint = higher/f"final_{n}_0_{g}_{w}"
    else:
        name = {"Poly2":"Poly","Heat6":"Heat","Heat32":"Heat","J3":"General"}[arm]
        w = 1024 if arm=="J3" else 0
        bank_dir = old/f"final/n{n}_r0"
        if arm=="Heat32":
            model = wide(graph,train,y,directory)
        else:
            model, walk = prior.construct(graph,train,y,name,w,bank_dir if (bank_dir/"walks_1024.pt").exists() else directory,0)
            # As in PR17, load the bank once then time model initialization with its matrices.
            mats = model.covar_module.rw_mats if w else None
            start = perf_counter()
            torch.manual_seed(0)
            model = prior.model_for("Cheb" if name=="Heat" else name,graph,mats,train,y[train])
        endpoint = old/f"n{n}_r0_{g}_{name}_W{w}_100"
    opt = torch.optim.AdamW(model.parameters(),lr=.05,weight_decay=.01)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood,model)
    row = dict(setup=perf_counter()-start, walk=walk, source="fresh", budget=budget)
    def nll():
        return -mll(model(train),y[train])
    def predict():
        model.eval()
        with torch.no_grad(), gpytorch.settings.skip_posterior_variances(True):
            return model(test).mean
    with wide_context() if arm=="Heat32" else nullcontext(), learning.inference(*budget):
        with torch.no_grad(), iterations() as fixed:
            _, row["action_s"] = timed(lambda: model.covar_module(train) @ y[train])
            torch.manual_seed(781000+n)
            loss, row["initial_nll_s"] = timed(nll)
            row["initial_nll"] = loss.item()
            row["initial_nll_cg"] = fixed.copy()
            fixed.clear()
            _, row["initial_prediction_s"] = timed(predict)
            row["initial_prediction_cg"] = fixed.copy()
        model.train()
        if arm!="Heat32" and endpoint.with_suffix(".json").exists():
            saved = json.loads(endpoint.with_suffix(".json").read_text())
            assert saved["status"]=="complete"
            assert fingerprint == (saved.get("fingerprint") or saved["inputs"]["fingerprint"])
            statefile = endpoint.with_suffix(".pt")
            digest = prior.sha(statefile.read_bytes())
            if "checkpoint_sha" in saved:
                assert saved["checkpoint_sha"]==digest
            state = torch.load(statefile,weights_only=True)
            model.load_state_dict(state["model"])
            row.update(source="archive", checkpoint_sha=digest, steps=len(saved["losses"]))
            for key in ("training","setup","walk"):
                row[key] = saved.get(key,saved.get(key+"_s"))
        else:
            torch.manual_seed(781000+n)
            with iterations() as counts:
                start = perf_counter()
                for _ in range(100):
                    opt.zero_grad()
                    loss = nll()
                    loss.backward()
                    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
                    opt.step()
                row.update(training=perf_counter()-start, steps=100, training_cg=counts)
        with iterations() as final:
            mean, seconds = timed(predict)
            row.update(prediction=seconds,prediction_cg=final)
        if row["source"]=="archive":
            torch.testing.assert_close(mean,state["mean"],atol=.002,rtol=1e-8)
            row.update(replay_prediction_s=seconds,prediction=saved.get("prediction",saved.get("prediction_s")))
        row.update(residual=prior.residual(model,train,y), final=learning.raw(model))
        model.train()
        torch.manual_seed(781000+n)
        with torch.no_grad():
            row["nll"] = nll().item()
    return mean.detach().numpy(), row


def run(n, regime, arm):
    assert n in (5000,10000) and regime in ("H","M","L")
    output = OUT/f"case_{n}_{regime}_{arm}.json"
    if output.exists():
        raise FileExistsError(f"Preserve existing case before repeating: {output}")
    assert (OUT/"continuity.json").is_file()
    qualified = json.loads((OUT/"qualification.json").read_text())
    if arm=="Heat32" and not qualified["budget"]:
        print("Excluded by frozen qualification gate")
        return
    graph, ys, train, test, scales, directory, fp, _ = prior.inputs(n,0)
    L = sp.load_npz(directory/f"laplacian_{n}.npz").tocsc()
    if regime=="L":
        with np.load(directory/f"data_{n}.npz") as saved:
            obs = 2*expm_multiply(-5*L,saved["z"]) + (saved["y"]-saved["f"])
        scale = obs[train.numpy()].std()
        y = torch.from_numpy((obs-obs[train.numpy()].mean())/scale)
    else:
        i = "HM".index(regime)
        y, scale = ys[i], scales[i]
    if arm in ("M1","M2"):
        mean, row = precision_case(L,train.numpy(),test.numpy(),y.numpy(),int(arm[1]))
    else:
        budget = qualified["budget"] if arm=="Heat32" else (128,24) if arm in ("Poly4","J5") else (32,16)
        mean, row = operator_case(graph,train,test,y,directory,fp,regime,arm,budget)
    rmse = scale*np.sqrt(np.mean((mean-y[test].numpy())**2))
    assert np.isfinite([rmse,row["nll"],row["residual"]]).all() and row["residual"]<=2e-4
    amortized = row["setup"]+row["training"]+row["prediction"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform=="darwin" else 1024)
    row.update(n=n,regime=regime,arm=arm,rmse=rmse,amortized=amortized,standalone=amortized+row["walk"],
               process_peak_mib=rss, fingerprint=fp, target_sha=prior.sha(y.numpy().tobytes()))
    if arm == "J5":
        row["largest_child_mib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1048576 if sys.platform=="darwin" else 1024)
    output.write_text(json.dumps(row,indent=2))
    print(n,regime,arm,rmse,amortized,flush=True)


if __name__=="__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error",category=NumericalWarning)
    with patch.object(prior,"OUT",OUT):
        run(int(sys.argv[1]),*sys.argv[2:])
