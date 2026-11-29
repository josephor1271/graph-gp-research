# Does a small global component earn its cost?

**Development decision.** Retain the rank–degree example as theory. This pilot does not justify scaling the learned additive hybrid. Four global modes helped Poly2, particularly on regional observations. Increasing the polynomial root degree to four gave lower pooled error at lower standalone and amortized cost. The exact single-scale heat and Matérn fits provided the measured accuracy–time frontier. These comparisons concern regression means on one small graph.

## Reproducing the known-teacher result

On the normalized 256-cycle the eigenvalues are λⱼ = 1 − cos(2πj/256). Take a = cosh(12/256) − 1, a teacher covariance proportional to (aI+L)⁻² with unit marginal variance, observation variance 0.1 and target relative excess risk 0.1. Keep the 15 real modes corresponding to frequencies 0, ±1, …, ±7. The first remaining eigenvalue is b = 0.019214720. For the reciprocal teacher root, the degree-m Chebyshev construction has relative residual bounded by sech((m+1) arcosh((2a+2+b)/(2−b))) on [b,2]. Replacing the retained root eigenvalues by their exact values makes their error zero. With discrete maximum relative root error e, the Task B all-observation-design bound on excess latent prediction risk relative to oracle risk is (2e/(1−e²))².

The direct frequency calculation gives **m = 12, e = 0.14362483 and relative-risk bound 0.08602481**. For the pure polynomial certificate, setting b = 0 gives sufficient degree 54. For necessity, the normalized teacher column from an inverse FFT gives ρ(d)²/(1.1−ρ(d)²) > 0.1 through distance 50. A root of degree below 25 has zero covariance at distance 50 and fails the singleton design there. Thus 12 plus 15 global modes beats a genuine pure-degree lower bound, even though 54 is only an upper bound. This certifies degree, not wall time. Cached modes cost O(nr) storage and arithmetic per vector; a pure degree-m covariance costs O(m nnz(L)) arithmetic per vector. The cycle itself has Fourier and sparse-precision alternatives. [Task B review](../task_b/REVIEW.md) · [Executable reproduction](reproduce.py)

For learning we use K = s q₂(L)² + Vᵣ diag(wⱼ) Vᵣᵀ with an anchored polynomial q₂(0)=1, positive fitted amplitude s, and weights proportional to (1+λⱼ/h)⁻² with learned positive shift h and separate amplitude. The graph determines the eigenvectors. In the certificate, the required covariance correction on mode j equals gⱼ²−qₘ(λⱼ)² and the teacher supplies gⱼ. An additive PSD component can only raise a mode at fixed local polynomial. Jointly fitting the polynomial and two spectral parameters gives flexibility, but supplies neither oracle mode values nor the certificate. Restricting the weights to one smooth envelope keeps the parameter count independent of rank.

## Protocol

- Use a 12 by 12 induced patch of the archived PR #23 synthetic jittered road-like grid. Rebuild inverse-edge-length weights and normalize the Laplacian on the patch. This is a 144-vertex synthetic graph. No prepared ERA5 wind target was found in the accessible data and wind preparation directories. No wind fits or claims are included.
- Draw independent zero-mean Gaussian fields with 75% of average marginal variance from exp(−40L) and 25% from exp(−1.5L), each normalized by its mean eigenvalue response. Add independent Gaussian noise of variance 0.08. This supplies both smooth global and local variation and gives the single-scale baselines a misspecified teacher. All models use a known zero mean.
- Pair models on identical fields, observations and evaluation vertices. Each fit sees 48 training responses. Random masks reserve 32 random vertices. Regional masks reserve the 32 vertices nearest a random center and draw training vertices outside. For each fresh field and mask, fit all continuous parameters, including noise, by training marginal likelihood with two fixed bounded L-BFGS-B starts. Fit and predict using full covariance blocks and exact Cholesky. GRF uses the same-feature Gram, with no diagonal-query shortcut.
- Use three development fields, each with both mask types, to select among ranks 4/12 for each spectral family and precision powers 1/2 for Matérn. Minimize pooled noisy validation MSE. Low-rank validation RMSE was 0.5548/0.5746, hybrid 0.5494/0.5571, and Matérn 0.5468/0.5611, in candidate order. Freeze these choices before refitting on training observations from five fresh fields with both masks. One rank-12 hybrid regional validation fit reached the iteration limit at its better likelihood endpoint. Its score was retained. All selected assessment endpoints reported convergence.
- Poly2/4 use the repository's anchored Chebyshev roots, full-graph squared filters and sparse recurrence. Heat and Matérn use an exact full graph eigendecomposition with trainable scale and amplitude. Pure low rank uses the same envelope as the hybrid. GeneralGRF uses the upstream sampler on L with 100 walks per vertex, stopping probability 0.5, three length coefficients and one fixed sampler seed shared across fits. All three coefficients are fitted. This is a fixed-realization development comparator, with no walk-seed average or official benchmark rerun.

## Accuracy on fresh fields

Entries are square roots of pooled mean squared errors. Each mask column contains 32 targets on each of five fields. Noisy responses supply the selection and primary assessment metric. Latent truth is available for synthetic diagnostics.

| Model | Noisy random | Noisy regional | Noisy pooled | Latent random | Latent regional |
|---|---:|---:|---:|---:|---:|
| Poly2 | .6467 | .6992 | .6735 | .5834 | .6287 |
| Poly4 | .6412 | .6412 | .6412 | .5729 | .5552 |
| Low rank 4 | .7023 | .6969 | .6996 | .6215 | .6168 |
| Poly2 + rank 4 | .6386 | .6571 | .6479 | .5667 | .5686 |
| Heat | .6310 | .6330 | .6320 | .5563 | .5451 |
| Matérn power 1 | .6268 | .6289 | .6278 | .5439 | .5332 |
| GeneralGRF | .7210 | .7772 | .7496 | .6524 | .7140 |

Relative to Poly2 the hybrid's paired mean MSE difference (field-level standard error) was −.0104 (.0116) on random masks and −.0571 (.0394) on regional masks. Relative to Poly4 it was −.0034 (.0210) and +.0207 (.0135). Relative to Matérn it was +.0150 (.0163) and +.0363 (.0176). Regional improvements over Poly2 occurred on four of five fields, and over Poly4 on two of five. The unit of replication is the field. Five fields give limited precision, especially for differences between the polynomial variants.

**Where did the regional improvement come from?** All 160 random targets had a training vertex within three hops. Of the 160 regional targets, only six were beyond Poly2's four-hop covariance range. On the 154 covered regional targets, pooled latent RMSE fell from .6312 (Poly2) to .5610 (hybrid). On the six blind targets it rose from .5593 to .7368. A nonzero long-range predictor can be worse than predicting the known mean. The observed aggregate gain came from covered targets. Six targets do not estimate performance deep in a large unobserved region.

## Measured costs

Single CPU thread, arm64, float64. Setup is the median of three in-process graph-specific setups and includes conversion, independent partial/full eigensolves or walk sampling as applicable. Columns for training (both optimization starts and final solve) and prediction (32 means from the fitted weights) are arithmetic means across ten assessment fits. The final columns charge setup once or divide it by ten independent refits on the same graph. Setup was remeasured for each candidate, without sharing even the full basis across heat and Matérn. Times exclude common graph loading, teacher generation, library imports and process startup. Submillisecond differences have limited timing resolution in this pilot.

| Model | Setup ms | Persistent representation KiB | Train ms | Predict ms | Standalone ms | At 10 refits, ms/fit |
|---|---:|---:|---:|---:|---:|---:|
| Poly2 | .089 | 16.45 | 27.80 | .129 | 28.02 | 27.94 |
| Poly4 | .039 | 16.45 | 52.00 | .213 | 52.25 | 52.21 |
| Low rank 4 | 2.766 | 4.53 | 9.11 | .030 | 11.90 | 9.41 |
| Poly2 + rank 4 | 2.732 | 20.98 | 53.61 | .152 | 56.49 | 54.04 |
| Heat | 1.552 | 163.13 | 6.83 | .035 | 8.42 | 7.02 |
| Matérn power 1 | 1.524 | 163.13 | 9.01 | .035 | 10.57 | 9.20 |
| GeneralGRF | 37.706 | 486.00 | 12.27 | .058 | 50.03 | 16.09 |

Standalone and amortized pooled RMSE–time frontiers both contain heat and Matérn. Even with perfect basis reuse, the learned hybrid's mean train-plus-predict time exceeds Poly4's. The hybrid used more likelihood evaluations on average (121 vs 106). For a workload with a single training fit followed by many mean queries the tradeoff differs: the hybrid's measured prediction pass was faster than Poly4's; it remained slower than both exact spectral baselines for this query size. Development search across all candidates took 1.657 s of fitting and prediction plus 0.053 s if one median setup is charged per candidate. The development search cost is separate from the cost of using a selected family.

Representation bytes count numerical payload: COO values and indices for polynomials, eigenvectors and eigenvalues for spectral models, both for the hybrid, and the three dense walk-load arrays used by this small-graph backend for GeneralGRF. This excludes allocator overhead, source graph, solver and autograd workspace. A 48 by 48 dense factor takes 18 KiB; the common implementation also allocates a 144 by 48 right-hand-side matrix (54 KiB). Sparse recurrence and dense sampling conversions have additional temporary arrays. No peak-memory measurement was made. Full spectra scale quadratically in storage and dense diagonalization cubically in time; dense LAPACK happened to beat the partial solver on this graph. The timing ranking cannot be extrapolated to large graphs, sparse-precision implementations, optimized rank-only solves, or cached polynomial training blocks.

## Interpretation and provenance

Low-rank plus local covariance has direct precedent in the full-scale spatial covariance approximation of Sang and Huang. Laplacian eigenbasis GP approximations, learned polynomial graph spectral kernels, graph Matérn covariances and spectrum-adapted polynomial approximation all predate this pilot. The specific cycle certificate motivates an experiment, while the family of covariance decompositions already has an established literature. [Sang and Huang](https://academic.oup.com/jrsssb/article/74/1/111/7074995) · [Solin and Särkkä](https://link.springer.com/article/10.1007/s11222-019-09886-w) · [Zhi et al.](https://web.media.mit.edu/~xdong/paper/tsipn23.pdf) · [Borovitskiy et al.](https://proceedings.mlr.press/v130/borovitskiy21a.html) · [Spectrum-adapted polynomial approximation](https://www.mdpi.com/1999-4893/13/11/295) · [General Graph Random Features](https://proceedings.iclr.cc/paper_files/paper/2024/file/7ae9589ff1a691d09ef0528e4e309b2f-Paper-Conference.pdf)

Repository HEAD b1b129bde5e7a08d62567a8207cf79f1432630ef; pinned sampler checkout 268fff9a3724cdd480dce4b2946068d8211b4f30. From this directory, use the repository containing the saved PR graph and traffic environment (or set GRAPH_GP_REPO to its location). Set OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS and OMP_NUM_THREADS to 1. Run reproduce.py, pilot.py and check.py with the checkout's results/traffic_env/bin/python. The pilot writes results.json. The check uses the saved fitted parameters and reconstructs dense spectral covariances and dense GP predictions for all 70 assessment fits; maximum absolute discrepancy across the noisy and latent MSEs was 2.8×10⁻¹⁴. GRF replay uses the same pinned walk generator. Production code and official baseline artifacts were untouched. [Fit script](pilot.py) · Saved per-fit results and timings in `results.json` ([artifact manifest](../../REPRODUCTION.md)) · [Dense replay and coverage check](check.py)
