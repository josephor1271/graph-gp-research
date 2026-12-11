"""Qualify exact polynomial solvers on small, independently checked cases."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

from sparse_polynomial_gp import SparsePolynomialGP


@dataclass(frozen=True)
class Case:
    name: str
    laplacian: np.ndarray
    observed: np.ndarray
    targets: np.ndarray
    shape: tuple[float, ...]
    scale: float
    noise: float


def cycle_laplacian(size):
    adjacency = np.roll(np.eye(size), 1, axis=1) + np.roll(np.eye(size), -1, axis=1)
    return np.eye(size) - adjacency / 2


def weighted_laplacian():
    adjacency = np.zeros((15, 15))
    for vertex in range(10):
        adjacency[vertex, vertex + 1] = 0.45 + (vertex % 4) / 4
    for left, right, weight in [(0, 4, 0.31), (6, 9, 0.23), (11, 12, 0.67), (12, 13, 0.81)]:
        adjacency[left, right] = weight
    adjacency += adjacency.T
    degree = adjacency.sum(axis=1)
    inverse_root = np.zeros_like(degree)
    inverse_root[degree > 0] = degree[degree > 0] ** -0.5
    return np.diag((degree > 0).astype(float)) - inverse_root[:, None] * adjacency * inverse_root


def qualification_cases():
    return [
        Case("exact_cancellation", cycle_laplacian(16), np.array([2, 0, 1, 8]),
             np.array([3, 4, 7]), (-1.0, 0.5), 1.3, 0.16),
        Case("weighted_degree_four", weighted_laplacian(), np.array([12, 14, 0, 3, 6, 9, 11]),
             np.array([1, 4, 7, 10, 13]), (-0.31, 0.14, -0.09, 0.0625), 1.21, 0.27),
        Case("low_noise", cycle_laplacian(12), np.r_[np.arange(1, 12), 0],
             np.array([0, 5, 8]), (-0.5, 0.0), 0.85, 1e-5),
    ]


def dense_oracle(case, labels, parameters):
    """Diagonalize the full Laplacian instead of sharing sparse basis or support code."""
    shape, scale, noise = parameters[:-2], parameters[-2], parameters[-1]
    eigenvalues, eigenvectors = np.linalg.eigh(case.laplacian)
    basis = np.polynomial.chebyshev.chebvander(eigenvalues - 1, len(shape))[:, 1:]
    basis -= (-1.0) ** np.arange(1, len(shape) + 1)
    response = 1 + basis @ shape
    selected = eigenvectors[case.observed]
    kernel = (selected * (scale * response**2)) @ selected.T
    covariance = kernel + noise * np.eye(len(labels))
    chol = linalg.cho_factor(covariance, lower=True)
    alpha = linalg.cho_solve(chol, labels)
    logdet = 2 * np.log(np.diag(chol[0])).sum()
    objective = (labels @ alpha + logdet + len(labels) * np.log(2 * np.pi)) / (2 * len(labels))
    target = eigenvectors[case.targets]
    cross = (target * (scale * response**2)) @ selected.T
    prior_diag = (target**2) @ (scale * response**2)
    marginal = prior_diag - np.einsum("ij,ji->i", cross, linalg.cho_solve(chol, cross.T))
    inverse = linalg.cho_solve(chol, np.eye(len(labels)))
    score_kernel = inverse - np.outer(alpha, alpha)
    derivative = [2 * scale * (selected * (response * col)) @ selected.T for col in basis.T]
    derivative.extend([kernel / scale, np.eye(len(labels))])
    gradient = np.einsum("ij,kij->k", score_kernel, derivative) / (2 * len(labels))
    return covariance, chol, alpha, logdet, objective, gradient, cross, marginal


def finite_difference(case, labels, parameters):
    gradient = []
    for index, value in enumerate(parameters):
        step = 1e-4 * max(1, abs(value))
        if index >= len(parameters) - 2:
            step = min(step, value / 1000)
        offset = np.zeros_like(parameters)
        offset[index] = step
        plus = dense_oracle(case, labels, parameters + offset)[4]
        minus = dense_oracle(case, labels, parameters - offset)[4]
        plus_twice = dense_oracle(case, labels, parameters + 2 * offset)[4]
        minus_twice = dense_oracle(case, labels, parameters - 2 * offset)[4]
        gradient.append((8 * (plus - minus) - (plus_twice - minus_twice)) / (12 * step))
    return np.asarray(gradient)


def assert_agrees(observed, expected, *, relative=3e-8, absolute=2e-9):
    np.testing.assert_allclose(observed, expected, rtol=relative, atol=absolute)


def check_state(solver, case, labels, parameters, *, gradient=True):
    covariance, chol, alpha, logdet, nll, score, cross, marginal = dense_oracle(
        case, labels, parameters
    )
    result = solver.evaluate(parameters[:-2], parameters[-2], parameters[-1], labels, gradient=gradient)
    assert_agrees(result.covariance.toarray(), covariance)
    assert_agrees(result.alpha, alpha)
    assert_agrees(result.logdet, logdet)
    assert_agrees(result.nll, nll)
    rhs = np.stack((labels, np.linspace(-0.4, 1.0, len(labels))), axis=1)
    assert_agrees(result.solve(rhs), linalg.cho_solve(chol, rhs))
    mean, variance = solver.predict(result, case.targets, variance=True)
    assert_agrees(mean, cross @ alpha)
    assert_agrees(variance, marginal)
    assert_agrees(solver.predict(result, case.targets), mean)
    residual = np.linalg.norm(covariance @ result.alpha - labels) / np.linalg.norm(labels)
    assert residual < 2e-9
    if gradient:
        assert_agrees(result.gradient, score, relative=2e-6, absolute=2e-7)
    else:
        assert result.gradient is None
    return result


def qualify(backend, selected_inverse_library=None):
    rows = []
    for case in qualification_cases():
        labels = np.sin(np.arange(len(case.observed)) * 0.9 + 0.2)
        parameters = np.asarray((*case.shape, case.scale, case.noise))
        solver = SparsePolynomialGP(sparse.csr_matrix(case.laplacian), case.observed,
                                    len(case.shape), backend=backend, trace_block_size=2,
                                    selected_inverse_library=selected_inverse_library)
        symbolic = solver.analysis
        first = check_state(solver, case, labels, parameters)
        first_inverse = first.solve(np.eye(len(labels)))
        # Finite differences at high condition number amplify roundoff in the objective.
        fd_absolute = 2e-5 if case.name == "low_noise" else 1e-7
        fd_gradient = finite_difference(case, labels, parameters)
        assert_agrees(first.gradient, fd_gradient, relative=2e-6, absolute=fd_absolute)
        if case.name == "exact_cancellation":
            # The canceled lag-two entry has a nonzero inverse entry through lag one.
            # Omitting it from the trace support would give the wrong shape gradient.
            assert_agrees(first.covariance[0, 1], 0, absolute=1e-14)
            assert abs(first_inverse[0, 1]) > 1e-3
        updated = parameters.copy()
        updated[0] += 0.0625
        updated[1] -= 0.03125
        changed = check_state(solver, case, labels, updated)
        repeated = check_state(solver, case, labels, parameters, gradient=False)
        assert_agrees(repeated.nll, first.nll)
        assert_agrees(first.solve(np.eye(len(labels))), first_inverse)
        if solver.backend == "cholmod":
            assert symbolic is not None and solver.analysis is symbolic
        assert np.array_equal(first.covariance.indptr, changed.covariance.indptr)
        assert np.array_equal(first.covariance.indices, changed.covariance.indices)
        permutation = np.arange(len(labels))[::-1]
        permuted_case = Case(case.name, case.laplacian, case.observed[permutation], case.targets,
                             case.shape, case.scale, case.noise)
        permuted_solver = SparsePolynomialGP(sparse.csr_matrix(case.laplacian), permuted_case.observed,
                                             len(case.shape), backend=backend, trace_block_size=3,
                                             selected_inverse_library=selected_inverse_library)
        permuted = check_state(permuted_solver, permuted_case, labels[permutation], parameters)
        assert_agrees(permuted.nll, first.nll)
        assert_agrees(permuted.gradient, first.gradient, relative=2e-6, absolute=2e-7)
        if solver.backend == "cholmod" and selected_inverse_library is not None:
            assert first.gradient_method == "selected_inverse"
        reference_gradient = dense_oracle(case, labels, parameters)[5]
        absolute_error = np.abs(first.gradient - reference_gradient)
        rows.append(dict(case=case.name, degree=len(case.shape), m=len(labels), noise=case.noise,
                         backend=solver.backend,
                         gradient_method=first.gradient_method,
                         symbolic_reused=solver.backend == "cholmod" and solver.analysis is symbolic,
                         gradient_max_abs_error=float(np.max(absolute_error)),
                         gradient_max_scaled_error=float(np.max(
                             absolute_error / np.maximum(1, np.abs(reference_gradient)))),
                         fd_gradient_max_scaled_error=float(np.max(
                             np.abs(first.gradient - fd_gradient) / np.maximum(1, np.abs(fd_gradient))))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cholmod", "superlu"), default="auto")
    parser.add_argument("--selected-inverse-library", type=Path)
    args = parser.parse_args()
    print(json.dumps({"backend": args.backend,
                      "cases": qualify(args.backend, args.selected_inverse_library)}, indent=2))
