"""Sparse direct Gaussian inference for a fixed graph, mask and polynomial degree."""

import ctypes
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.polynomial.chebyshev import chebmul
from scipy import sparse
from scipy.sparse.linalg import splu


def _chebyshev_actions(shifted, seed, degree):
    yield seed
    if degree:
        previous, current = seed, seed @ shifted
        yield current
        for _ in range(2, degree + 1):
            previous, current = current, 2 * (current @ shifted) - previous
            yield current


def _selector(vertices, n):
    return sparse.csr_matrix(
        (np.ones(len(vertices)), (np.arange(len(vertices)), vertices)), shape=(len(vertices), n)
    )


def _load_selected_inverse(path):
    routine = ctypes.CDLL(str(path)).sparseinv
    indices = np.ctypeslib.ndpointer(dtype=np.intp, ndim=1, flags="C_CONTIGUOUS")
    values = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    routine.restype = ctypes.c_ssize_t
    routine.argtypes = [
        ctypes.c_ssize_t, indices, indices, values, values, indices, indices,
        values, indices, indices, values, values, indices, indices,
    ]
    return routine


def _selected_inverse(factor, rows, cols, routine, cached):
    ld = factor.LD().tocsc()
    ld.sort_indices()
    n = ld.shape[0]
    permutation = factor.P()
    if (
        cached is None or not np.array_equal(cached[0], permutation)
        or not np.array_equal(cached[1], ld.indptr) or not np.array_equal(cached[2], ld.indices)
    ):
        pattern = ld.copy()
        pattern.data[:] = 1
        pattern = (pattern + pattern.T).tocsc()
        pattern.sort_indices()
        locations = sparse.csc_matrix(
            (np.arange(1, pattern.nnz + 1, dtype=np.intp), pattern.indices, pattern.indptr),
            shape=pattern.shape,
        )
        inverse_permutation = np.argsort(permutation)
        slots = np.asarray(locations[inverse_permutation[rows], inverse_permutation[cols]]).ravel() - 1
        if np.any(slots < 0):
            raise RuntimeError("Exported CHOLMOD factor omitted a structural derivative entry.")
        cached = (
            permutation.copy(),
            np.ascontiguousarray(ld.indptr, dtype=np.intp),
            np.ascontiguousarray(ld.indices, dtype=np.intp),
            np.ascontiguousarray(pattern.indptr, dtype=np.intp),
            np.ascontiguousarray(pattern.indices, dtype=np.intp),
            slots,
        )
    _, lp, li, zp, zi, slots = cached
    lx = np.ascontiguousarray(ld.data)
    inverse_data = np.empty(len(zi))
    # The CSC arrays of L also represent its transpose in CSR, as sparseinv requires.
    status = routine(
        n, lp, li, lx, np.ascontiguousarray(ld.diagonal()), lp, li, lx, zp, zi,
        inverse_data, np.zeros(n), np.empty(n, dtype=np.intp), np.empty(n, dtype=np.intp),
    )
    if status < 0:
        raise RuntimeError("SuiteSparse selected inversion failed.")
    return inverse_data[slots], ld.nnz, cached


@dataclass
class SparsePolynomialFit:
    nll: float
    gradient: np.ndarray | None
    alpha: np.ndarray
    logdet: float
    covariance: sparse.csc_matrix
    coefficients: np.ndarray
    gradient_method: str | None
    times: dict
    _factor: object
    _backend: str
    _factor_nnz: int | None

    def solve(self, rhs):
        if self._backend == "cholmod":
            return self._factor.solve_A(rhs)
        return self._factor.solve(rhs)

    @property
    def factor_nnz(self):
        if self._factor_nnz is not None:
            return self._factor_nnz
        if self._backend == "cholmod":
            return self._factor.LD().nnz
        return self._factor.L.nnz + self._factor.U.nnz


class SparsePolynomialGP:
    """Cache selected covariance bases and reuse a symbolic CHOLMOD analysis."""

    def __init__(
        self, laplacian, observed, degree, *, backend="auto", trace_block_size=64,
        selected_inverse_library=None, max_entries=10_000_000,
    ):
        if degree not in (2, 4):
            raise ValueError("The supported root degrees are 2 and 4.")
        if backend not in ("auto", "cholmod", "superlu") or trace_block_size < 1:
            raise ValueError("Use a supported backend and a positive trace block size.")
        if laplacian.shape[0] != laplacian.shape[1] or not sparse.issparse(laplacian):
            raise ValueError("Expected a square sparse Laplacian.")
        now = perf_counter()
        self.n = laplacian.shape[0]
        self.observed = np.asarray(observed)
        if (
            self.observed.ndim != 1 or self.observed.dtype.kind not in "iu"
            or not len(self.observed) or np.unique(self.observed).size != len(self.observed)
            or self.observed.min() < 0 or self.observed.max() >= self.n
        ):
            raise ValueError("Expected distinct valid observed vertex IDs.")
        self.observed = self.observed.astype(np.intp, copy=True)
        self.m = len(self.observed)
        self.degree = degree
        self.trace_block_size = trace_block_size
        laplacian = sparse.csr_matrix(laplacian, dtype=np.float64)
        self.shifted = (laplacian - sparse.eye(self.n, format="csr")).tocsr()
        seed = _selector(self.observed, self.n)
        adjacency = laplacian.astype(bool)
        adjacency.setdiag(True)
        adjacency.eliminate_zeros()
        neighbors = np.diff(adjacency.indptr)
        reach = seed.astype(bool)
        for _ in range(degree):
            if min(self.m * self.n, neighbors[reach.indices].sum()) > max_entries:
                raise MemoryError("Selected root support exceeds the sparse assembly budget.")
            reach = reach @ adjacency
        counts = np.bincount(reach.indices, minlength=self.n)
        if min(self.m**2, counts @ counts) > max_entries:
            raise MemoryError("Observed Gram assembly exceeds the sparse assembly budget.")
        self.pattern = (reach @ reach.T).tocsc()
        self.pattern.sort_indices()
        self.rows = self.pattern.indices
        self.cols = np.repeat(np.arange(self.m), np.diff(self.pattern.indptr))
        self.diagonal = self.rows == self.cols
        root = list(_chebyshev_actions(self.shifted, seed, degree))
        bases = [matrix[:, self.observed] for matrix in root]
        # T_{d+j} = 2 T_d T_j - T_{d-j}. Reuse the selected degree-d root rows.
        for j in range(1, degree + 1):
            bases.append(2 * (root[-1] @ root[j].T) - bases[degree - j])
        self.bases = np.stack([np.asarray(b[self.rows, self.cols]).ravel() for b in bases])
        self.setup_times = {"basis": perf_counter() - now}
        now = perf_counter()
        self.backend = backend
        self.analysis = None
        if backend != "superlu":
            try:
                from sksparse.cholmod import analyze
            except ImportError:
                if backend == "cholmod":
                    raise
                self.backend = "superlu"
            else:
                self.backend = "cholmod"
                self.analysis = analyze(self.pattern.astype(np.float64))
        if selected_inverse_library is not None and self.backend != "cholmod":
            raise ValueError("SuiteSparse selected inversion requires the CHOLMOD backend.")
        self.selected_inverse = (
            None if selected_inverse_library is None else _load_selected_inverse(selected_inverse_library)
        )
        self.inverse_pattern = None
        self.setup_times["symbolic"] = perf_counter() - now

    def _inverse_slots_by_solves(self, fit):
        entries = np.empty(self.pattern.nnz)
        for start in range(0, self.m, self.trace_block_size):
            end = min(start + self.trace_block_size, self.m)
            local = np.arange(end - start)
            rhs = np.zeros((self.m, len(local)))
            rhs[start + local, local] = 1
            columns = fit.solve(rhs)
            slots = slice(self.pattern.indptr[start], self.pattern.indptr[end])
            entries[slots] = columns[self.rows[slots], self.cols[slots] - start]
        return entries

    def evaluate(self, coefficients, scale, noise, y, *, gradient=True):
        """Return NLL and gradient per observation in physical (shape, scale, noise) coordinates."""
        now = perf_counter()
        shape = np.asarray(coefficients, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if shape.shape != (self.degree,) or y.shape != (self.m,):
            raise ValueError("Expected one shape coefficient per root degree and one target per observation.")
        if not np.isfinite(shape).all() or not np.isfinite(y).all():
            raise ValueError("Coefficients and targets must be finite.")
        if not np.isfinite([scale, noise]).all() or scale <= 0 or noise <= 0:
            raise ValueError("Scale and noise variance must be positive and finite.")
        signs = (-1.0) ** np.arange(1, self.degree + 1)
        root = np.r_[1 - signs @ shape, shape]
        square = np.zeros(2 * self.degree + 1)
        product = chebmul(root, root)
        square[:len(product)] = product
        covariance_coefficients = scale * square
        matrix = self.pattern.astype(np.float64)
        matrix.data = covariance_coefficients @ self.bases
        matrix.data[self.diagonal] += noise
        times = {"assembly": perf_counter() - now}
        now = perf_counter()
        if self.backend == "cholmod":
            factor = self.analysis.cholesky(matrix)
            logdet = float(factor.logdet())
        else:
            factor = splu(matrix, permc_spec="MMD_AT_PLUS_A")
            logdet = float(np.log(np.abs(factor.U.diagonal())).sum())
        times["factor"] = perf_counter() - now
        now = perf_counter()
        alpha = factor.solve_A(y) if self.backend == "cholmod" else factor.solve(y)
        nll = 0.5 * (np.log(2 * np.pi) + (y @ alpha + logdet) / self.m)
        times["solve"] = perf_counter() - now
        fit = SparsePolynomialFit(
            nll, None, alpha, logdet, matrix, covariance_coefficients, None, times,
            factor, self.backend, None,
        )
        if gradient:
            now = perf_counter()
            if self.selected_inverse is None:
                inverse = self._inverse_slots_by_solves(fit)
                fit.gradient_method = "blocked_solves"
            else:
                inverse, fit._factor_nnz, self.inverse_pattern = _selected_inverse(
                    factor, self.rows, self.cols, self.selected_inverse, self.inverse_pattern
                )
                fit.gradient_method = "selected_inverse"
            times["inverse"] = perf_counter() - now
            now = perf_counter()
            score = (inverse - alpha[self.rows] * alpha[self.cols]) / (2 * self.m)
            contractions = self.bases @ score
            derivatives = np.empty(self.degree + 2)
            for j, sign in enumerate(signs, start=1):
                direction = np.zeros(j + 1)
                direction[0], direction[j] = -sign, 1
                product = chebmul(root, direction)
                derivatives[j - 1] = 2 * scale * (product @ contractions[:len(product)])
            derivatives[-2] = square @ contractions
            derivatives[-1] = score[self.diagonal].sum()
            fit.gradient = derivatives
            times["gradient"] = perf_counter() - now
        return fit

    def predict(self, fit, targets, *, variance=False):
        """Predict the centered mean and, when requested, the latent marginal variance."""
        targets = np.asarray(targets)
        if targets.ndim != 1 or (
            targets.size and (targets.dtype.kind not in "iu" or targets.min() < 0 or targets.max() >= self.n)
        ):
            raise ValueError("Expected valid target vertex IDs.")
        targets = targets.astype(np.intp, copy=False)
        embedded = np.zeros(self.n)
        embedded[self.observed] = fit.alpha
        mean = sum(
            coefficient * action[targets]
            for coefficient, action in zip(
                fit.coefficients, _chebyshev_actions(self.shifted, embedded, 2 * self.degree)
            )
        )
        if not variance:
            return mean
        variances = np.empty(len(targets))
        for start in range(0, len(targets), self.trace_block_size):
            block = targets[start:start + self.trace_block_size]
            action = sum(
                coefficient * basis
                for coefficient, basis in zip(
                    fit.coefficients, _chebyshev_actions(
                        self.shifted, _selector(block, self.n), 2 * self.degree
                    )
                )
            )
            prior = np.asarray(action[np.arange(len(block)), block]).ravel()
            cross = action[:, self.observed].toarray()
            variances[start:start + len(block)] = prior - np.sum(cross * fit.solve(cross.T).T, axis=1)
        return mean, variances
