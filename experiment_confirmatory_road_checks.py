"""Endpoint audit followed by development-only optimization and numerical checks."""
import json
import math
from time import perf_counter
from unittest.mock import patch
import warnings

import gpytorch
from linear_operator.utils.warnings import NumericalWarning
import numpy as np
import torch

from chebyshev import heat_coefficients
from experiment_confirmatory_road import OUT, HEAT_MENU, build, fit_operator, heat_context, inputs
from experiment_grf_traffic import signal_variance
from experiment_poly_posterior import sparse
from experiment_scalable_road import learning, precision_case, prior
from experiment_scalable_road_checks import stress
from experiment_scalable_road_replay import OUT as PR27
import experiment_road_precision as precision


def dump(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(value, indent=2))


def physical_audit():
    rows = []
    case_data = {n: inputs(n, 0) for n in (5000, 10000)}
    for path in sorted(PR27.glob("case_*.json")):
        saved = json.loads(path.read_text())
        arm, n, regime, raw = (saved[k] for k in ("arm", "n", "regime", "final"))
        _, L, observations, train, _, _, fp = case_data[n]
        assert saved["fingerprint"] == fp
        obs = observations["HML".index(regime), train.numpy()]
        row = dict(n=n, regime=regime, arm=arm, near_bounds=[])
        if arm in ("M1", "M2"):
            scale, shift, noise = np.exp(raw)
            row.update(scale=scale, shift=shift, fill={})
            for name, param, bounds in zip(("log scale", "log shift", "log noise"), raw, ((-8,8),(-6,4),(-9,2))):
                for value in bounds:
                    if abs(param-value) <= 1e-7:
                        row["near_bounds"].append(f"{name}={value}")
            normalized = (obs-obs.mean())/obs.std()
            precision.posterior(L, train.numpy(), normalized, raw, int(arm[1]), fill=row["fill"])
            row["initial_fill"] = {}
            precision.posterior(L, train.numpy(), normalized, (0.,0.,np.log(.6932471805599453)),
                                int(arm[1]), fill=row["initial_fill"])
        else:
            constraint = gpytorch.likelihoods.GaussianLikelihood().noise_covar.raw_noise_constraint
            noise = constraint.transform(torch.tensor(raw["likelihood.noise_covar.raw_noise"])).item()
            if noise < 1.01*constraint.lower_bound.item():
                row["near_bounds"].append("noise floor")
            if arm in ("J3", "J5"):
                row["modulation"] = raw["covar_module.raw_modulation_function"]
            else:
                row["scale"] = signal_variance(torch.tensor(raw["covar_module.raw_outputscale"])).item()
                if arm.startswith("Heat"):
                    upper = 2 if arm == "Heat6" else 12
                    time = upper * torch.sigmoid(torch.tensor(raw["covar_module.base_kernel.raw_heat_time"])).item()
                    row["heat_time"] = time
                    if min(time, upper-time) < .01*upper:
                        row["near_bounds"].append("heat range edge within 1%")
                else:
                    row["shape"] = [v for k,v in raw.items() if k.startswith("covar_module.base_kernel.a")]
        row.update(noise=noise, raw_noise=noise*obs.var())
        rows.append(row)
    assert len(rows) == 48
    dump("physical", rows)
    print("Audited 48 PR #27 endpoints", flush=True)
    _, L, ys, train, test, _, _ = case_data[5000]
    y = (ys[2]-ys[2,train].mean())/ys[2,train].std()
    profile = [precision_case(L, train.numpy(), test.numpy(), y, p, profile=True)[1] for p in (1,2)]
    dump("gradient_profile", profile)


def certify():
    def tail(upper, order):
        return (2 * math.exp(-upper+upper**2/(4*(order+1))) * (upper/2)**order /
                math.factorial(order) / (1-upper/(2*(order+1))))
    x = np.linspace(0, 2, 2049)
    summary = []
    lo = 0
    for hi, degree in HEAT_MENU:
        assert degree >= hi
        assert 2*tail(hi, degree+1) < .1*math.exp(-2*hi)
        assert 4*tail(hi, degree) < 5e-11
        errors = []
        for time in np.linspace(lo, hi, 65):
            t = torch.tensor(time)
            c, dc = torch.autograd.functional.jvp(lambda p: heat_coefficients(p, degree), t, torch.ones_like(t))
            value = np.polynomial.chebyshev.chebval(x-1, c.numpy())
            deriv = np.polynomial.chebyshev.chebval(x-1, dc.numpy())
            exact = np.exp(-time*x)
            errors.append([np.max(np.abs(value-exact)), np.max(np.abs(deriv+x*exact)), np.min(value)])
        values = np.asarray(errors)
        assert values[:,:2].max()<1e-10 and values[:,2].min()>0
        summary.append(dict(ceiling=hi, degree=degree, max_response=values[:,0].max(),
                            max_derivative=values[:,1].max(), minimum=values[:,2].min()))
        lo = hi
    graph, _, obs, train, test, directory, _ = inputs(36, 9)
    y = torch.from_numpy((obs[0]-obs[0,train].mean())/obs[0,train].std())
    model, _ = build(graph, train, y, directory, 9, "HeatWide")
    L = graph.to_dense()
    ids = torch.cat((train, test))
    dense_errors = []
    with heat_context("HeatWide"), learning.inference(exact=True):
        for time in (1.462117157, 2+1e-8, 4+1e-8, 7+1e-8, 10., 11.999):
            kernel = model.covar_module.base_kernel
            kernel.initialize(raw_heat_time=kernel.raw_heat_time_constraint.inverse_transform(torch.tensor(time)))
            loss, g, mean = learning.oracle(model,train,test,y)
            K = model.covar_module.outputscale * torch.matrix_exp(-kernel.heat_time*L)
            ref, pred, _ = learning.posterior(K[ids][:,ids], y[train], model.likelihood.noise)
            error = max(abs(loss-ref.item()), (mean-pred).abs().max().item(),
                        (g-learning.gradient(ref, model)).abs().max().item())
            assert error < 1e-7
            dense_errors.append(error)
    graph, _, obs, train, test, directory, _ = inputs(1000, 10)
    y = torch.from_numpy((obs[0]-obs[0,train].mean())/obs[0,train].std())
    model, _ = build(graph, train, y, directory, 10, "HeatWide")
    with heat_context("HeatWide"), patch.object(prior, "second_state", stress):
        groups = learning.numerical(model, "Heat", train, test, y)["groups"]
    assert all(group["passed"] for group in groups if (group["probes"],group["lanczos"])==(32,16))
    dump("numerics", dict(spectrum=summary, dense_max=max(dense_errors), historical_gates=groups))


def continuation():
    graph, _, observations, train, test, directory, _ = inputs(1000, 10)
    build(graph, train, torch.from_numpy(observations[0]), directory, 10, "J3")
    rows = {}
    for regime in ("M", "L"):
        obs = observations["HML".index(regime)]
        scale = obs[train].std()
        y = torch.from_numpy((obs-obs[train].mean())/scale)
        for arm in ("Poly2", "J3", "Heat6", "Heat32", "HeatWide"):
            model, _ = build(graph, train, y, directory, 10, arm)
            with heat_context(arm), learning.inference(), sparse(1000,len(train),len(test)):
                torch.manual_seed(1782000)
                mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
                (-mll(model(train), y[train])).backward()
                learning.prediction(model, train, test, y)
            records = {}
            def checkpoint(step, fitted, elapsed):
                with learning.inference(exact=True):
                    nll, gradient, exact_mean = learning.oracle(fitted, train, test, y)
                mean, residual = learning.prediction(fitted, train, test, y)
                fitted.train()
                torch.manual_seed(1782000)
                with torch.no_grad():
                    estimate = float(-gpytorch.mlls.ExactMarginalLogLikelihood(fitted.likelihood,fitted)(fitted(train),y[train]))
                mean_error = (mean-exact_mean).abs().max().item()
                assert residual <= 2e-4 and mean_error <= .002
                records[step] = dict(nll=nll, slq_error=estimate-nll, gradient_norm=gradient.norm().item(),
                                     mean_error=mean_error, residual=residual,
                                     rmse=float(scale*(exact_mean-y[test]).square().mean().sqrt()), training=elapsed)
            fit_operator(graph, train, test, y, directory, 10, arm, 200, checkpoint)
            rows[regime+"_"+arm] = records
            dump("continuation", rows)
            print(regime, arm, records, flush=True)
    deltas = {arm: np.mean([rows[g+"_"+arm][100]["nll"]-rows[g+"_"+arm][200]["nll"] for g in "ML"])
              for arm in ("Poly2", "J3", "Heat6", "Heat32")}
    steps = 200 if max(deltas.values()) > .002 else 100
    choose = all(rows[g+"_HeatWide"][steps]["training"] <= .9*rows[g+"_Heat32"][steps]["training"]
                 and abs(rows[g+"_HeatWide"][steps]["nll"]-rows[g+"_Heat32"][steps]["nll"]) <= .002 for g in "ML")
    dump("selection", dict(updates=steps, wide="HeatWide" if choose else "Heat32", mean_nll_improvement=deltas))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    warnings.filterwarnings("error", category=NumericalWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    physical_audit()
    certify()
    continuation()
