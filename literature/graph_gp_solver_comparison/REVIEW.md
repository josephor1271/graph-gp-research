# Independent numerical qualification

**Result.** Independently qualified CHOLMOD with SuiteSparse selected inversion, CHOLMOD with blocked exact inverse-column solves, and SuperLU with blocked exact solves. The tiny checks pass for covariance, full observed normalized Gaussian NLL, log determinant, exact trace gradient, observed solve residuals, posterior mean and latent marginal variance at selected targets. No timing campaign or model fit was run in this review.

## Independent reference and cases

The qualification script diagonalizes the full dense $L$, evaluates a NumPy Chebyshev Vandermonde at the eigenvalues, and forms the selected physical covariance and its analytic sensitivity matrices. A separate SciPy dense Cholesky gives the reference likelihood, solves and conditional moments. Five-point finite differences of that dense objective check each physical coordinate independently of the derivative implementation. The finite difference step for noise stays positive under perturbation. No solver helper constructs the dense reference. The common acceptance tolerances are in the script and the finite-difference absolute tolerance is loosened only for the explicitly ill-conditioned check.

- **Degree two, exact cancellation.** At the normalized root shape $(-1,0.5)$ on a cycle, the covariance's lag-two coefficient is exactly zero. The selected covariance contains a length-two connection through a third observation, so the matching inverse entry exceeds $10^{-3}$ in magnitude. The derivative on this zero-valued cell is nonzero. The exact score therefore detects loss of the structural derivative slot.
- **Degree four, weighted and disconnected.** Different edge weights, disconnected components, an isolated observed node and nonmonotone observed IDs test original graph normalization, graph fragmentation and selected cross blocks. Reversing observations and labels verifies permutation invariance. The qualified CHOLMOD ordering is nonidentity in this case.
- **Degree two, low noise.** The even cycle has a root zero on a Laplacian eigenmode and uses noise variance $10^{-5}$. Almost singular directions are included in the full observed set. Selected latent variance is compared against independent dense truth despite close cancellation between prior and conditional correction.

Each case changes the root, reuses the solver, evaluates both gradient and forward-only paths, and returns to the original root. The fixed CSC index arrays match across states, and the original factor still solves its original system after later evaluations. In the CHOLMOD path the symbolic analysis object is reused. Static source review verifies analysis occurs in construction and the repeated evaluation calls the cached object's numeric factor method. Frozen numerical zeros are not used to decide which inverse entries to request.

## Results and reproducibility

| Backend | Cancellation maximum absolute gradient error | Weighted degree-four error | Low-noise error |
|---|---:|---:|---:|
| CHOLMOD selected inverse | $8.88\times10^{-16}$ | $6.77\times10^{-16}$ | $1.27\times10^{-5}$ |
| CHOLMOD blocked solves | $8.88\times10^{-16}$ | $6.77\times10^{-16}$ | $1.27\times10^{-5}$ |
| SuperLU blocked solves | $9.44\times10^{-16}$ | $6.20\times10^{-16}$ | $1.87\times10^{-5}$ |

The near-singular case contains a noise-score coordinate near $-4.59\times10^6$. The selected-inverse maximum componentwise error scaled by $\max(1,|g_{\mathrm{ref}}|)$ is $1.82\times10^{-10}$ in that case, and by the same scale the finite-difference discrepancy is $1.24\times10^{-6}$. The exact score agreements refer to the tested inputs, not a uniform accuracy guarantee for arbitrary shape/scale/noise values.

From the repository root, run qualify_polynomial_solver.py in the prepared environment with --backend cholmod --selected-inverse-library /tmp/graph-solvers/libsparseinv.so, with --backend cholmod alone, or with --backend superlu. I used PYTHONDONTWRITEBYTECODE=1, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1; JSON results are in qualification-cholmod-selected.json, qualification-cholmod-blocked.json and qualification-superlu.json under /tmp/graph-solvers.

## Implementation and performance review

The observed bases use selected root rows and the identity $T_{d+j}=2T_dT_j-T_{d-j}$. Their stored numerical supports are indexed against a mask-derived fixed envelope. The selected-inversion adapter exports the CHOLMOD factor in its own permutation, verifies that its filled structural pattern contains every original derivative slot mapped into that order, and contracts against the selected entries after the native inversion. The fallback computes the same trace with blocked identities. It is an exact small reference, not a competitive exact-gradient baseline where solving every column is prohibitively expensive. The recorded structural entry bound protects chosen sparse products, not total memory or eventual factor fill.

The separate topology driver times a fixed scalar likelihood and gradient for matched physical parameters. Its labels are generated for that numerical workload, and it does not compare optimized fits or time posterior prediction. A small iterative residual certifies a linear solve, not the stochastic trace or score. Timing conclusions should pair exact objective and gradient error with time; separate first-call library initialization from warmed objective/gradient timings. Process peak RSS includes runtime libraries, setup and any earlier timed repetitions in that process. These caveats limit interpretation of performance results, even with the successful small numerical qualification.
