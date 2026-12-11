# Deterministic polynomial GP solver comparison

## Decision

**No-go for a broad scaling campaign or a standalone theoretical paper on the current method.** The comparison identifies a useful solver regime. Use exact sparse direct inference as the reference for the current road-like workload and keep matrix-free inference for observed systems with heavy factor fill. A follow-up is justified only if a representative graph or observation design exhibits that heavy fill, or if a new method improves the measured accuracy–cost tradeoff. The random-regular stress case demonstrates a crossover, while the path and road cases strongly favor the direct reference at the tested state.

## Comparison and reproduction

Both methods evaluate the observed Gaussian likelihood of the existing finite squared Chebyshev root with the same $L$, observations, standardized labels, physical hyperparameters and per-observation loss. Root degree two gives a degree-four covariance action. The physical parameters are the original initialization: $\beta=2/(1+e^{-1})$, $a_1=-\beta/2+\beta^2/4$, $a_2=\beta^2/16$, signal variance $s=\operatorname{softplus}(1)^2$ and observation noise variance $\nu=\log 2+10^{-4}$. Labels are a standardized seeded normal draw for this fixed-state comparison. The heat arm is outside its scope.

The benchmark uses a path, a rectangular grid, the original weighted synthetic road-like generator (replicate-zero edge and split seeds), and a seeded simple random 4-regular graph as an expander-like stress case. The road generator uses weighted symmetric normalization. The unweighted cases use $(D-A)/\max_i D_{ii}$. Each case observes one quarter of the vertices in the frozen permutation order. Expansion of those particular random observed subgraphs was unverified. The road results concern generated graphs.

- **Direct.** Precompute selected covariance bases and reuse CHOLMOD symbolic analysis. Each state assembles and factors the sparse observed covariance and solves for the quadratic form. SuiteSparse's Takahashi implementation supplies an exact inverse subset for all likelihood derivatives. The solver preserves structural zeros and checks that factor storage covers every derivative entry. Blocked exact trace solves are available for qualification and excluded from timings.
- **Matrix-free.** Reuse the production polynomial coefficients, HeatOperator and pinned LinearOperator fused CG/SLQ loss and backward. Both timed budgets used CG tolerance $10^{-4}$, no preconditioner, and a 128-iteration cap. The budgets are 32 probes / 16 Lanczos steps and 128 / 32. Recompute the data residual using a separate untimed solve. The counted operator calls include backward products.
- **Measurement.** CPU float64 on an AMD EPYC 9V74 Cloud instance with a two-CPU quota and two Torch, OpenMP and BLAS threads. Each method and case runs in a fresh process. Setup is measured once and per-state times are medians of three evaluations, with seeds 81–83 for each iterative budget. Graph and label generation and import wall time are outside phase timings. The first Torch forward also incurs lazy initialization. Process high-water RSS includes framework imports, allocator workspaces and both iterative budgets. Factor and covariance entries give a separate structural measure.

The environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Torch 2.11.0+cpu, GPyTorch 1.15.2, LinearOperator 0.6.1, NetworkX 3.3, scikit-sparse 0.4.16, CHOLMOD from Debian SuiteSparse 7.10.1, and SuiteSparse sparseinv C from v7.12.2. Dependencies were prepared in a temporary environment. Build scikit-sparse against matching SuiteSparse development headers and libraries. [Selected inverse source](https://github.com/DrTimothyAldenDavis/SuiteSparse/tree/v7.12.2/MATLAB_Tools/sparseinv) · [CHOLMOD wrapper](https://github.com/scikit-sparse/scikit-sparse/tree/v0.4.16) · [Implementation notes](IMPLEMENTATION.md)

~~~sh
base=https://raw.githubusercontent.com/DrTimothyAldenDavis/SuiteSparse/v7.12.2/MATLAB_Tools/sparseinv
scratch=$(mktemp -d)
curl -fLsS "$base/sparseinv.c" -o "$scratch/sparseinv.c"
curl -fLsS "$base/sparseinv.h" -o "$scratch/sparseinv.h"
cc -O3 -fPIC -shared "$scratch/sparseinv.c" -o "$scratch/libsparseinv.so"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

python qualify_polynomial_solver.py --backend cholmod --selected-inverse-library "$scratch/libsparseinv.so"
for n in 1000 5000 10000; do
    for graph in path grid road regular; do
        python experiment_polynomial_solver_topology.py "$n" "$graph" direct \
            --selected-inverse "$scratch/libsparseinv.so"
        python experiment_polynomial_solver_topology.py "$n" "$graph" iterative
    done
done
~~~

On the Cloud host, the system CHOLMOD library was available without headers. The binding was built with GCC and explicit include and link paths after extracting the matching Debian development archive into scratch. The upstream C and header hashes are recorded in the implementation notes.

## Numerical qualification

The independent oracle builds the kernel by dense eigendecomposition, solves by dense Cholesky, and differentiates analytically and by five-point finite differences. Cases exercise a numeric covariance zero on nonzero derivative support, weighted degree four with disconnected vertices, and a cycle with observation variance $10^{-5}$. The tests compare observed matrices, NLL, score, solves, mean and latent marginal variances, then update parameters on the same symbolic graph and permute observation order. CHOLMOD selected inversion, CHOLMOD blocked solves and SuperLU blocked solves passed. For selected inversion the maximum absolute score errors were $8.88\times10^{-16}$, $6.77\times10^{-16}$ and $1.27\times10^{-5}$. The last case has a score coordinate of magnitude about $4.59\times10^6$. [Independent numerical review](REVIEW.md)

The nine existing repository unit tests also passed. Their strict-CG iteration warnings remained visible. The Cloud image used a temporary Matplotlib cache because its default cache location was read-only.

## Measurements

The NLL and gradient errors are maximum absolute discrepancies over three seeds, with gradient error taken over all physical coordinates. Matrix nonzeros include both triangles, and factor nonzeros are for the stored triangular LDL factor.

| n | Topology | nnz(B) | Factor nnz | Basis / symbol (ms) | Assembly / factor (ms) | Solve / inverse+gradient (ms) | Direct total (ms) | MF32 / MF128 (ms) | Peak RSS direct / MF (MiB) | MF32 / MF128 NLL error | MF32 / MF128 gradient error |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | path | 720 | 486 | 2.00 / 3.61 | 0.12 / 0.05 | 0.02 / 0.69 | 0.87 | 23.71 / 115.15 | 75.5 / 370.1 | 0.0013 / 0.00058 | 0.02 / 0.0087 |
| 1,000 | grid | 2,492 | 2,485 | 2.29 / 3.52 | 0.16 / 0.11 | 0.02 / 0.32 | 0.61 | 24.67 / 143.80 | 76.1 / 370.6 | 0.00051 / 0.00074 | 0.025 / 0.01 |
| 1,000 | road | 2,612 | 2,569 | 2.14 / 3.24 | 0.12 / 0.12 | 0.02 / 0.25 | 0.53 | 26.05 / 165.47 | 76.1 / 369.8 | 0.00038 / 0.0008 | 0.024 / 0.01 |
| 1,000 | regular | 9,436 | 27,706 | 3.26 / 3.39 | 0.24 / 0.88 | 0.05 / 6.43 | 7.61 | 25.92 / 185.25 | 91.9 / 382.6 | 0.0018 / 0.00048 | 0.035 / 0.014 |
| 5,000 | path | 3,746 | 2,508 | 3.15 / 3.61 | 0.18 / 0.12 | 0.03 / 0.34 | 0.66 | 88.47 / 863.19 | 76.6 / 444.6 | 0.00038 / 0.00031 | 0.0094 / 0.0028 |
| 5,000 | grid | 13,262 | 18,090 | 5.09 / 3.79 | 0.22 / 0.50 | 0.05 / 1.07 | 1.80 | 160.04 / 692.77 | 79.3 / 431.0 | 0.00029 / 0.0001 | 0.011 / 0.0026 |
| 5,000 | road | 14,438 | 20,463 | 6.74 / 4.32 | 0.23 / 0.70 | 0.06 / 1.32 | 2.31 | 151.43 / 965.34 | 80.0 / 429.0 | 0.00045 / 0.00012 | 0.012 / 0.0025 |
| 5,000 | regular | 50,630 | 636,595 | 11.41 / 19.71 | 0.45 / 81.67 | 1.12 / 762.90 | 846.09 | 198.16 / 984.98 | 162.3 / 444.2 | 0.00021 / 0.00019 | 0.011 / 0.0026 |
| 10,000 | path | 7,444 | 4,987 | 3.95 / 3.29 | 0.19 / 0.19 | 0.04 / 0.37 | 0.80 | 257.27 / 1609.24 | 77.9 / 523.4 | 0.00072 / 0.00024 | 0.0049 / 0.0027 |
| 10,000 | grid | 26,544 | 43,909 | 9.83 / 4.91 | 0.29 / 1.27 | 0.09 / 2.92 | 4.57 | 268.39 / 1055.22 | 83.9 / 503.6 | 3.6e-05 / 0.00029 | 0.0077 / 0.0042 |
| 10,000 | road | 28,638 | 47,220 | 10.05 / 5.16 | 0.27 / 1.33 | 0.10 / 2.92 | 4.62 | 285.31 / 1865.08 | 84.7 / 523.1 | 8e-05 / 0.00027 | 0.0075 / 0.004 |
| 10,000 | regular | 101,676 | 2,427,256 | 26.51 / 38.88 | 0.99 / 675.64 | 4.87 / 8707.82 | 9396.82 | 255.77 / 2161.99 | 355.2 / 535.7 | 0.00045 / 0.00025 | 0.008 / 0.0038 |

The relative score compares the Euclidean error to the larger of 0.01 and the exact score norm. Each cell reports the worst of the three seed errors. Phase medians are computed separately, so their sums can differ from the total medians.

| n | Topology | MF32 forward / backward (ms) | MF128 forward / backward (ms) | MF32 / MF128 relative gradient error |
|---:|---|---:|---:|---:|
| 1,000 | path | 18.5 / 5.3 | 111.6 / 4.4 | 9.28% / 3.70% |
| 1,000 | grid | 22.9 / 1.8 | 138.1 / 6.3 | 11.11% / 4.29% |
| 1,000 | road | 24.1 / 2.7 | 159.9 / 5.6 | 11.72% / 4.45% |
| 1,000 | regular | 23.5 / 2.4 | 180.9 / 4.6 | 12.66% / 5.13% |
| 5,000 | path | 82.1 / 6.4 | 830.3 / 29.5 | 3.90% / 1.05% |
| 5,000 | grid | 150.6 / 11.6 | 666.2 / 23.2 | 4.12% / 0.92% |
| 5,000 | road | 137.8 / 10.9 | 941.9 / 24.7 | 4.34% / 0.92% |
| 5,000 | regular | 186.5 / 10.7 | 951.2 / 27.4 | 4.19% / 1.03% |
| 10,000 | path | 245.7 / 13.0 | 1496.0 / 113.3 | 2.13% / 1.06% |
| 10,000 | grid | 252.6 / 16.0 | 1016.1 / 39.1 | 2.81% / 1.50% |
| 10,000 | road | 269.3 / 16.2 | 1800.9 / 64.2 | 2.75% / 1.48% |
| 10,000 | regular | 232.0 / 23.7 | 2092.7 / 98.8 | 2.96% / 1.38% |

### What changed with topology

- **Road, 10K.** Exact sparse direct took 4.62 ms per state after 15.21 ms of basis and symbolic setup. The 32-probe matrix-free budget took 285 ms, and produced a 2.75% worst-seed relative physical gradient error. The road factor stored 47,220 entries. Grid and path also favored direct at all three sizes.
- **Random-regular, 10K.** The factor stored 2,427,256 entries, about 51 times the road factor on the same observation count. Exact direct took 9.40 s, of which inverse and score work was about 8.71 s. The 32-probe and 128-probe matrix-free routes took 0.256 s and 2.16 s, with 2.96% and 1.38% relative gradient error. Direct had lower process peak RSS at this size. This comparison establishes a runtime crossover, with no measured RSS crossover.
- **Accuracy changes the 5K decision.** Using the previous proposal's diagnostic gates of NLL error at most 0.002 per label and relative score error at most 3%, the 32-probe 5K regular arm misses the score gate and the 128-probe arm passes. The latter took 985 ms versus 846 ms exact direct. At 10K both regular arms pass. The 1K cases miss the score gate even at 128 probes. These are checks at one parameter state and three probe draws, not convergence or guarantees for arbitrary optimization states.
- **Residuals and numerical caps.** Direct data residuals were at most $2.73\times10^{-15}$ and matrix-free residuals at most $6.94\times10^{-6}$. There were 19 operator calls per evaluation at 32 probes and 35 at 128 probes, including backward products. A preliminary run with CG tolerance $10^{-6}$ hit the 1,000-iteration cap in the completed 1K high-probe trials. Those diagnostics are excluded from the timed comparison. The final timings preserve loss and derivative errors so the looser data solve cannot hide inaccurate stochastic scores.

This is a fixed-state, one-draw-per-topology comparison with seeded probe repeats. It establishes neither whole-fit speed nor large-scale uncertainty performance. The selected-inverse C route is conventional simplicial sparse inverse computation. Supernodal, parallel or augmented exact implementations could move the crossover. Where the observed covariance is already affordable to assemble, sparse-matrix CG with the same SLQ rule may also be competitive. The table is a comparison of the two implemented routes. The original sparse tensor invariant warning remained visible during timing.

## Theoretical and prior-art implications

At fixed root degree, banded elimination is linear on paths. Geometric nested dissection gives $O(n^{3/2})$ classical factor work and $O(n\log n)$ factor storage on 2D meshes. Uniform expansion of the **observed power graph** forces $\Omega(m^3)$ classical symbolic work and $\Omega(m^2)$ factor entries. The mesh upper bound covers the generated road geometry. General road graphs can have different separators, and arbitrary quarter masks do not imply the lower bounds. Selected inversion shares the conventional factor work order and supports all derivative contractions. Matrix-free work depends on original edge count and on solve, probe and quadrature budgets at the requested accuracy.

Nested dissection, Takahashi selected inversion and BBMM are established. The generic polynomial support proof, observed-mask qualifications and measured same-covariance comparison help diagnose solver choice. The results give neither algorithmic priority nor a lower bound on all inference methods. [Proofs and primary prior art](THEORY.md)
