"""Reproduce PR #23 diagonal dispatch and trace representative operations on eight vertices."""

import argparse
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import gpytorch
import linear_operator
import torch


@contextmanager
def trace(model):
    kernel = model.covar_module
    base = getattr(kernel, "base_kernel", kernel)
    original = base.forward
    counts = Counter()

    def observed(*args, **kwargs):
        counts["diagonal" if kwargs.get("diag", False) else "full"] += 1
        return original(*args, **kwargs)

    with patch.object(base, "forward", observed):
        yield counts


def run(repo):
    # Import the pilot definition without executing its timing or training driver.
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    script = "experiment_operator_pilot.py"
    source = subprocess.check_output(["git", "show", f"8a89675:{script}"], text=True)
    pilot = ModuleType("audit_operator_pilot")
    exec(compile(source, script, "exec"), pilot.__dict__)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(91)
    ids = torch.arange(8)
    train, test = ids[:4], ids[4:]
    y = torch.linspace(-1, 1, len(ids))
    cols = torch.cat((ids, (ids-1) % 8, (ids+1) % 8))
    L = torch.sparse_coo_tensor(torch.stack((ids.repeat(3), cols)),
                                torch.tensor([1., -.5, -.5]).repeat_interleave(8), (8, 8)).coalesce()
    mats = pilot.basis("Walk", L, 100, 217101)
    model = pilot.make("Walk", L, train, y, mats)
    pilot.prior.second_state(model, "Poly")
    kernel = model.covar_module
    base = kernel.base_kernel
    phi = sum(c * m.sparse_csr_tensor.to_dense() for c, m in zip(pilot.root_coeff(base), mats))
    gram = kernel.outputscale * (phi @ phi.T)
    print("torch", torch.__version__, "gpytorch", gpytorch.__version__, "linear_operator", linear_operator.__version__)
    with gpytorch.settings.max_eager_kernel_size(0):
        for selected in (ids[:2], ids):
            full = kernel(selected).to_dense()
            reference = gram[selected][:, selected]
            torch.testing.assert_close(full, reference, atol=1e-13, rtol=0)
            print("full", len(selected), "max error", float((full-reference).abs().max().detach()))
            for name, query in [("diag=True", lambda: kernel(selected, diag=True)),
                                ("lazy.diagonal", lambda: kernel(selected).diagonal())]:
                with trace(model) as count:
                    try:
                        got = query()
                    except RuntimeError as exc:
                        assert len(selected) == 2 and "root_decomposition" in str(exc), str(exc)
                        result = str(exc).splitlines()[0]
                    else:
                        error = float((got-reference.diag()).abs().max().detach())
                        assert len(selected) == 8 and abs(error-2.760738) < 1e-6, error
                        result = f"max error {error:.9g}"
                assert count["diagonal"] > 0
                print(name, len(selected), result, dict(count))

        def train_loss():
            model.train()
            loss = -gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)(model(train), y[train])
            torch.autograd.grad(loss, tuple(model.parameters()))
            return loss.detach()

        with trace(model) as count:
            kernel(train).evaluate_kernel() @ torch.ones(len(train), 2)
            with pilot.learning.inference(probes=4, lanczos=4):
                train_loss()
                model.eval()
                with torch.no_grad(), gpytorch.settings.skip_posterior_variances(True):
                    mean = model(test).mean
            with pilot.learning.inference(exact=True):
                loss = train_loss()
                ref, _, ref_mean = pilot.learning.oracle(model, train, test, y)
                assert abs(float(loss)-ref) < 1e-12
                torch.testing.assert_close(mean, ref_mean, atol=1e-7, rtol=0)
        assert count["full"] > 0 and count["diagonal"] == 0
        print("action, exact and iterative MLL/gradient, mean-only prediction, dense oracle", dict(count))

        # ExactGP evaluates the test Gram before extracting posterior variances.
        with pilot.learning.inference(exact=True), trace(model) as count, torch.no_grad():
            model.eval()
            model.prediction_strategy = None
            noise = model.likelihood.noise
            solver = gram[train][:, train] + noise*torch.eye(len(train))
            cross = gram[test][:, train]
            ref_var = gram.diagonal()[test] - (cross*torch.linalg.solve(solver, cross.T).T).sum(1)
            lazy_posterior = model(test)
            for label, operation in [("evaluated Gram diagonal", lambda: kernel(test).evaluate_kernel().diagonal()),
                                     ("lazy posterior variance", lambda: lazy_posterior.variance)]:
                try:
                    operation()
                except RuntimeError as exc:
                    assert "Sparse CSR tensors do not have strides" in str(exc), str(exc)
                    print(label, str(exc))
                else:
                    raise AssertionError(f"{label} was expected to fail on the pinned stack")
            torch.testing.assert_close(lazy_posterior.covariance_matrix.diagonal(), ref_var, atol=1e-12, rtol=0)
            with gpytorch.settings.max_eager_kernel_size(512):
                model.prediction_strategy = None
                torch.testing.assert_close(model(test).variance, ref_var, atol=1e-12, rtol=0)
        assert count["diagonal"] == 0
        print("ordinary ExactGP, full posterior covariance and eager variance", dict(count))

        native = pilot.make("Native", L, train, y, mats)
        with trace(native) as count, torch.no_grad():
            native.eval()
            prediction = native.predict(test, batch_size=8)
            assert torch.isfinite(prediction.variance).all()
        assert count["diagonal"] == 0
        print("native pathwise predict and variance", dict(count))
        with pilot.learning.inference(exact=True), trace(native) as count, torch.no_grad():
            native.eval()
            # This is the author evaluation helper's training-point, eval-mode LML.
            lml = gpytorch.mlls.ExactMarginalLogLikelihood(native.likelihood, native)
            assert torch.isfinite(lml(native(train), y[train]))
        assert count["diagonal"] == 0
        print("native eval-mode train-point LML", dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    run(parser.parse_args().repository.resolve())
