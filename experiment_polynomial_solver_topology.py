"""Fixed-state observed GP solver comparison. Run each case in a fresh process."""
import argparse
import json
import resource
from pathlib import Path
from runpy import run_path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp


def graph_case(n, topology):
    code = Path(__file__).with_name("literature") / "graph_gp_feasibility" / "structural_census.py"
    census = run_path(str(code))
    height, width = {1000: (25, 40), **census["SHAPES"]}[n]
    if topology == "road":
        # Replay the existing structural generator, then the original edge weights.
        census["SHAPES"][n] = (height, width)
        graph, observed, _ = census["graph_and_mask"](n, 0, False)
        rng = np.random.default_rng(731000 + n)
        xy = np.indices((height, width)).reshape(2, -1).T + rng.uniform(-.15, .15, (n, 2))
        graph = graph.tocoo()
        graph.data = 1 / np.linalg.norm(xy[graph.row] - xy[graph.col], axis=1)
        graph = graph.tocsr()
        normalizer = sp.diags(1 / np.sqrt(np.asarray(graph.sum(axis=1)).ravel()))
        laplacian = sp.eye(n) - normalizer @ graph @ normalizer
    else:
        if topology == "regular":
            import networkx as nx
            graph = nx.to_scipy_sparse_array(
                nx.random_regular_graph(4, n, seed=731000+n),
                nodelist=list(range(n)), dtype=np.float64, format="csr",
            )
        else:
            vertices = np.arange(n).reshape(height, width)
            if topology == "path":
                first, second = np.arange(n-1), np.arange(1, n)
            else:
                first = np.r_[vertices[:, :-1].ravel(), vertices[:-1, :].ravel()]
                second = np.r_[vertices[:, 1:].ravel(), vertices[1:, :].ravel()]
            graph = census["graph_from_edges"](n, first, second).astype(np.float64)
        degree = np.asarray(graph.sum(axis=1)).ravel()
        laplacian = (sp.diags(degree) - graph) / degree.max()
        observed = np.random.default_rng(751000+n).permutation(n)[:n//4]
    y = np.random.default_rng(741000+n).standard_normal(len(observed))
    y = (y-y.mean()) / y.std()
    return laplacian.tocsr(), observed, y, graph.nnz//2


def iterative(laplacian, observed, y, coefficients, scale, noise, repeats):
    import torch
    from linear_operator import settings
    from linear_operator.operators import DiagLinearOperator
    from chebyshev import apply_chebyshev
    from graph_gp import HeatOperator
    from learned_polynomial import LearnedPolynomialKernel

    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    clock = perf_counter()
    laplacian = laplacian.tocoo()
    graph = torch.sparse_coo_tensor(
        np.stack((laplacian.row, laplacian.col)), laplacian.data, laplacian.shape,
    ).coalesce()
    ids = torch.from_numpy(observed)
    labels = torch.from_numpy(y)
    kernel = LearnedPolynomialKernel(graph)
    kernel.initialize(a1=torch.tensor(coefficients[0]), a2=torch.tensor(coefficients[1]))
    signal = torch.tensor(scale, requires_grad=True)
    nugget = torch.tensor(noise, requires_grad=True)
    setup = perf_counter()-clock
    original = HeatOperator._matmul
    calls = []
    def counted(op, rhs):
        calls.append(rhs.shape[-1])
        return original(op, rhs)

    for probes, lanczos, tolerance in ((32, 16, 1e-4), (128, 32, 1e-4)):
        with (settings.max_cholesky_size(0), settings.max_preconditioner_size(0),
              settings.max_cg_iterations(128), settings.cg_tolerance(tolerance),
              settings.num_trace_samples(probes), settings.max_lanczos_quadrature_iterations(lanczos)):
            for seed in range(repeats):
                torch.manual_seed(81+seed)
                calls.clear()
                with patch.object(HeatOperator, "_matmul", counted):
                    clock = perf_counter()
                    weights = signal * kernel.coefficients
                    operator = HeatOperator(graph, weights, ids, ids)
                    covariance = operator + DiagLinearOperator(nugget.expand(len(y)))
                    quad, logdet = covariance.inv_quad_logdet(labels[:, None], logdet=True)
                    loss = (quad+logdet)/(2*len(y)) + np.log(2*np.pi)/2
                    forward = perf_counter()-clock
                    grad = torch.autograd.grad(loss, (kernel.a1, kernel.a2, signal, nugget))
                    backward = perf_counter()-clock-forward
                with torch.no_grad():
                    alpha = covariance.solve(labels)
                    embedded = torch.zeros(graph.shape[0], dtype=torch.float64)
                    embedded[ids] = alpha
                    diff = apply_chebyshev(graph, weights, embedded)[ids]+nugget*alpha-labels
                    residual = float(diff.norm()/labels.norm())
                yield dict(probes=probes, lanczos=lanczos, tolerance=tolerance, seed=81+seed,
                           setup=setup, forward=forward, backward=backward, matmul_calls=len(calls),
                           vector_actions=sum(calls), nll=float(loss.detach()),
                           gradient=list(map(float, grad)), residual=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=(1000, 5000, 10000))
    parser.add_argument("topology", choices=("path", "grid", "road", "regular"))
    parser.add_argument("method", choices=("direct", "iterative"))
    parser.add_argument("--selected-inverse")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    laplacian, observed, y, edges = graph_case(args.n, args.topology)
    beta = 2/(1+np.exp(-1.))
    coefficients = np.array([-beta/2+beta**2/4, beta**2/16])
    scale, noise = np.logaddexp(0, 1.)**2, np.log(2.)+1e-4
    def report(**fields):
        print(json.dumps(dict(n=args.n, m=len(observed), edges=edges, topology=args.topology,
                              method=args.method, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              **fields)), flush=True)
    if args.method == "direct":
        from sparse_polynomial_gp import SparsePolynomialGP

        gp = SparsePolynomialGP(laplacian, observed, 2, backend="cholmod",
                                selected_inverse_library=args.selected_inverse)
        for repeat in range(args.repeats):
            result = gp.evaluate(coefficients, scale, noise, y)
            residual = np.linalg.norm(result.covariance @ result.alpha-y)/np.linalg.norm(y)
            report(repeat=repeat, setup=gp.setup_times, times=result.times, nll=result.nll,
                   gradient=result.gradient.tolist(), residual=float(residual),
                   gradient_method=result.gradient_method, factor_nnz=result.factor_nnz,
                   covariance_nnz=result.covariance.nnz)
    else:
        for result in iterative(laplacian, observed, y, coefficients, scale, noise, args.repeats):
            report(**result)


if __name__ == "__main__":
    main()
