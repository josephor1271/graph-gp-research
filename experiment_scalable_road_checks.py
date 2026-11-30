"""Qualify the two new road comparisons on development inputs only."""
import json
import math
from unittest.mock import patch

import gpytorch
import numpy as np
import scipy.sparse as sp
import torch

from chebyshev import heat_coefficients
from experiment_poly_posterior import sparse
from experiment_scalable_road_replay import OUT, learning, prior
import experiment_road_precision as precision


def wide_context():
    # controls() binds the degree on entry, including nested exact-reference contexts.
    return patch("experiment_speed_accuracy.heat_coefficients",
                 lambda t, degree: heat_coefficients(t, degree=32))


def wide(graph, train, y, directory):
    model, _ = prior.construct(graph, train, y, "Heat", 0, directory, 0)
    kernel = model.covar_module.base_kernel
    initial = kernel.heat_time.detach()
    kernel.register_constraint("raw_heat_time", gpytorch.constraints.Interval(0., 12.).to(initial))
    kernel.initialize(raw_heat_time=kernel.raw_heat_time_constraint.inverse_transform(initial))
    return model


def stress(model, arm):
    model.likelihood.noise = .05
    model.covar_module.outputscale = 2.25
    kernel = model.covar_module.base_kernel
    kernel.initialize(raw_heat_time=kernel.raw_heat_time_constraint.inverse_transform(torch.tensor(10.)))


def check():
    x = np.linspace(0, 2, 2049)
    errors, slopes, minima = [], [], []
    for time in np.linspace(0, 12, 129):
        t = torch.tensor(time)
        coeff, deriv = torch.autograd.functional.jvp(lambda tau: heat_coefficients(tau, 32), t, torch.ones_like(t))
        value = np.polynomial.chebyshev.chebval(x-1, coeff.numpy())
        slope = np.polynomial.chebyshev.chebval(x-1, deriv.numpy())
        exact = np.exp(-time*x)
        errors.append(np.abs(value-exact).max())
        slopes.append(np.abs(slope+x*exact).max())
        minima.append(value.min())
    # e^-t I_k(t) <= e^-t (t/2)^k/k! exp(t^2/[4(k+1)]), k>=33.
    tail = 2*np.exp(-12+36/34)*6.**33/math.factorial(33)/(1-6/34)
    assert 2*tail < np.exp(-24) and max(errors+slopes)<1e-10 and min(minima)>0
    report = dict(heat_absolute=max(errors), heat_derivative=max(slopes), minimum=min(minima), tail=tail)
    graph, ys, train, test, _, directory, _, _ = prior.inputs(36, 9)
    L = graph.to_dense()
    y = ys[0]
    model = wide(graph, train, y, directory)
    with wide_context(), learning.inference(exact=True):
        stress(model, "Heat")
        loss, g, mean = learning.oracle(model, train, test, y)
        ids = torch.cat((train, test))
        K = model.covar_module.outputscale * torch.matrix_exp(-model.covar_module.base_kernel.heat_time*L)
        ref, pred, _ = learning.posterior(K[ids][:,ids], y[train], model.likelihood.noise)
        errors = [abs(loss-ref.item()), (mean-pred).abs().max().item(),
                  (g-learning.gradient(ref, model)).abs().max().item()]
        assert max(errors)<1e-7
        report["heat_dense_errors"] = errors
    report["precision_dense_errors"] = {}
    for power in (1, 2):
        for s,h,v in [(0.,0.,np.log(.6932471805599453)), (.8,-2.,-3.)]:
            params = torch.tensor([s,h,v], requires_grad=True)
            shift = L + params[1].exp()*torch.eye(len(L))
            K = params[0].exp()*torch.linalg.matrix_power(torch.linalg.inv(shift),power)
            ref, pred, _ = learning.posterior(K[ids][:,ids], y[train], params[2].exp())
            grad, = torch.autograd.grad(ref, params)
            def objective(p):
                return precision.posterior(sp.csc_matrix(L.numpy()), train.numpy(), y[train].numpy(), p, power)
            raw = params.detach().numpy()
            nll, mu, _ = objective(raw)
            errors = [abs(nll-ref.item()), np.abs(mu[test.numpy()]-pred.detach().numpy()).max(),
                      np.abs(precision.gradient(lambda p: objective(p)[0],raw)-grad.numpy()).max()]
            assert max(errors)<1e-7
            report["precision_dense_errors"][f"{power}/{h}"] = errors
    graph, ys, train, test, _, directory, _, _ = prior.inputs(1000, 10)
    model = wide(graph, train, ys[0], directory)
    with wide_context(), patch.object(prior, "second_state", stress):
        with learning.inference(), sparse(1000,len(train),len(test)):
            loss = -gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood,model)(model(train),ys[0,train])
            loss.backward()
            learning.prediction(model,train,test,ys[0])
        model.train()
        groups = learning.numerical(model,"Heat",train,test,ys[0])["groups"]
    report["groups"] = groups
    report["budget"] = next(([p,l] for p,l in learning.MENU if
                             all(r["passed"] for r in groups if (r["probes"],r["lanczos"])==(p,l))), None)
    (OUT/"qualification.json").write_text(json.dumps(report, indent=2))
    print({k:v for k,v in report.items() if k!="groups"})


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    with patch.object(prior, "OUT", OUT):
        check()
