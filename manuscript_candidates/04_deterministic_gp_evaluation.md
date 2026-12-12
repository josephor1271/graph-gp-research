# Scalable Learning of Polynomial Spectral Graph Gaussian Processes: A Deterministic Evaluation

## Abstract

A learned polynomial graph covariance can be cheap to apply even when the corresponding Gaussian process is a poor interpolator. We evaluate these two properties separately. We fit squared Chebyshev filters to partially observed graph signals using deterministic sparse products and approximate Gaussian marginal likelihood. A separate sparse factorization supplies a reference for likelihoods and gradients. On synthetic roads with 50,000 vertices, a quadratic root took about 60 seconds for setup, training and mean prediction, compared with about 134 seconds for a Laplacian random feature baseline. A smaller comparison against accuracy-matched shifted features retained a runtime advantage. Changing the model comparison changed the conclusion. Both sparse-precision Matérn baselines improved on the quadratic root in time and prediction error on all six LargeST development splits. On a weather station network, increasing root degree improved pooled error at high observation density but left many clustered targets outside covariance range. These results support deterministic filtering as a practical implementation of an existing family and identify limits to its use for interpolation.

## 1. Introduction

Suppose traffic monitors report a single snapshot and we must estimate flow at unobserved sites. A low-degree spectral filter can learn how rapidly correlations decay near a sensor, but it also fixes a distance beyond which they vanish. A cheaper implementation cannot change that distance. Conversely, long-range correlation need not entail a costly dense solve if the inverse covariance is sparse.

We ask when learning a short polynomial filter is useful under a finite computational budget. We describe a reproducible fitting procedure and numerical checks for the same finite covariance. We then separate the cost of representing that covariance from the cost and predictive quality of choosing it over alternatives. Finally, we examine whether increasing degree repairs poor interpolation under spatially concentrated observations. Each fit sees one field on a fixed graph. Traffic predictions are spatial interpolations within a snapshot.

## 2. Related work

[Zhi, Ng and Dong](https://doi.org/10.1109/TSIPN.2023.3265160) already learn squared polynomial covariances by Gaussian marginal likelihood in a multi-output setting. [Opolka et al.](https://proceedings.mlr.press/v151/opolka22a/opolka22a.pdf) report ChebGP single-signal synthetic node holdouts. Their unrestricted Chebyshev root with identity base gives the same family wherever the root has nonzero response at zero frequency, since the scale can absorb its normalization. Their released full-graph implementation constructs dense matrices. The [source audit](../literature/chebgp_audit/SUMMARY.md) found timing logs in the code and no published quantitative runtime sweep. The exact Figure 12 invocation remains unknown.

We combine established [sparse graph filtering](https://infoscience.epfl.ch/record/142343/files/hammond-vandergheynst-gribonval-acha-2009.pdf) and [matrix-based GP inference](https://arxiv.org/abs/1809.11165). [Zhang et al.](https://arxiv.org/abs/2509.03691) motivate a sampled representation comparator. [Graph Matérn kernels](https://proceedings.mlr.press/v130/borovitskiy21a/borovitskiy21a.pdf) offer a different model with a computationally useful structure. Our contribution is a controlled evaluation of these choices. Priority for the combination of numerical techniques is unresolved.

## 3. Model and numerical workflow

Let $L$ be a symmetric one-hop Laplacian with spectrum in $[0,2]$. Let $S$ and $R$ select observed and held-out vertices. With a zero-mean Gaussian field, independent Gaussian measurement noise of variance $\nu>0$ and signal scale $s>0$, define

$$
q(\lambda)=1+\sum_{j=1}^{d}a_j[T_j(\lambda-1)-(-1)^j],\qquad
K=s q(L)^2,\qquad B=SKS^\top+\nu I.
$$

The first-kind Chebyshev polynomials give $q(0)=1$. Each shape coefficient is free. Squaring gives $v^\top K v=s\|q(L)v\|^2$ even if the root changes sign. Poly2 and Poly4 denote root degrees two and four. Every term in $K$ connects sites at most $2d$ hops apart by the walk expansion of powers of $L$. A target farther than this from every observation has zero posterior mean in standardized coordinates. Inside that radius the inverse observed covariance can mix information from distant sensors.

For training values $y$, solve $B\alpha=y$ and predict $RKS^\top\alpha$. Minimize the negative log marginal likelihood, up to constants,

$$
\mathcal L=\tfrac12(y^\top\alpha+\log\det B),\qquad
\partial_j\mathcal L=\tfrac12\operatorname{tr}[(B^{-1}-\alpha\alpha^\top)\partial_j B].
$$

**Matrix-free fitting.** Expand $q^2$ using $2T_iT_j=T_{i+j}+T_{|i-j|}$. Scatter the input block with $S^\top$, form $V_1=(L-I)V_0$ from the scattered block $V_0$, then accumulate the expansion using $V_{j+1}=2(L-I)V_j-V_{j-1}$. Gather only after filtering to preserve walks through unlabeled vertices. For $b$ columns, the finite covariance action takes $O(db(n+\mathrm{nnz}(L)))$ work given coefficients. Conjugate gradients (CG), stochastic Lanczos quadrature and stochastic trace gradients introduce errors beyond floating-point arithmetic. Conditioning, probes and optimization steps determine training cost.

The [original qualification](../LEARNED_KERNEL_NUMERICAL_LEARNING.md) records 24 rejections among 96 earlier checks. Separate development data and a revised scale-aware comparison against same-kernel Cholesky training supported 32 probes, 16 Lanczos steps and unpreconditioned CG at tolerance $10^{-4}$ with a 1,000-iteration cap. Those checks leave optimizer convergence open.

**Direct reference.** Cache selected Chebyshev matrices through degree $2d$, preserve structural slots even at numerical zeros, reuse symbolic analysis and factor $B$ at each state. Selected inverse entries on the derivative support suffice for the trace. [Independent small dense checks](../literature/graph_gp_solver_comparison/REVIEW.md) passed. A [separate CPU float64 comparison](../literature/graph_gp_solver_comparison/REPORT.md) used one Poly2 initialization, one graph and quarter mask per case, standardized normal labels and three evaluations. This comparison capped unpreconditioned CG at 128 iterations with tolerance $10^{-4}$. The 32-probe arm used 16 Lanczos steps. Relative gradient error divides the Euclidean discrepancy by $\max(0.01,\|g\|_2)$ for direct gradient $g$ in the two shape coefficients and the two variances. At 10,000 vertices median warmed loss and gradient time was 4.62 ms direct versus 285.31 ms with 32 probes on a generated road. On a random 4-regular graph the times were 9,396.82 and 255.77 ms. Worst relative gradient discrepancies for the iterative route were 2.75% and 2.96%, respectively. These measurements neither time full fits nor establish an automatic solver choice.

## 4. What does faster fitting buy?

### 4.1. Synthetic scaling

The [frozen study](../LEARNED_KERNEL_SCALING_FINAL.md) used weighted roads with symmetric normalized Laplacian, disjoint training and test quarters, training-only standardization and raw noise variance 0.1. Three replicates at each of 5K, 10K, 25K and 50K vertices shared graphs, splits and noise across teachers $H=\exp(-1.5L)$ and $M=0.5H+0.5(L/2)^2$. All 72 CPU float64 fits used four threads and 100 AdamW updates. Heat6 approximates heat at degree six with diffusion time in $(0,2)$. GeneralGRF used Laplacian sampling, cutoff three and 1,024 walks.

**Table 1.** Means over three 50K replicates. Standalone seconds include setup, any walk generation, training and cold mean prediction. Shared inputs, diagnostics and posterior variances are excluded. RMSE uses noisy targets in original units.

| Model | H seconds | H RMSE | M seconds | M RMSE |
|---|---:|---:|---:|---:|
| Heat6 | 87.91 | 0.605020 | 88.19 | 0.637018 |
| Poly2 | 60.27 | 0.604998 | 59.65 | 0.634946 |
| GeneralGRF | 133.65 | 0.605613 | 133.97 | 0.634999 |

Poly2 was faster than GeneralGRF in all 24 pairs. Even excluding setup and walks, mean H training took 59.90 versus 103.12 seconds at 50K. Close RMSE values do not establish equivalence.

[Stronger road baselines](../SCALABLE_ROAD_RESULTS.md) included degree-32 heat with time in $(0,12)$ and sparse precisions $c(L+aI)^p$ for $c,a>0$ and $p=1,2$. The latter used exact sparse likelihood and bounded optimization with finite differences. In [confirmation](../CONFIRMATORY_ROAD_RESULTS.md), two additional replicates per size at 5K and 10K had to stay within 1% of the best competitor RMSE in every cell and save at least 20% in geometric mean time against the fastest eligible competitor under both cost definitions. Only H passed. Poly2 was 3.5% slower on M and exceeded the accuracy margin on the longer-range teacher $4\exp(-10L)$.

### 4.2. Traffic and representation controls

On [PEMS-BAY](../HEAT_BASELINE_PROFILE.md), five snapshots shared 250 observed and 75 held-out sensors. Poly4 improved mean RMSE from Poly2's 11.8861 to 11.1937 mph. Exact heat scored 11.1875 with finite diffusion time selected by training likelihood and 10.9243 at the historical time-64 anchor. We retain both references without choosing by test performance. This profile supplies no scalable timing.

On the [8,600-sensor LargeST graph](../LARGEST_PILOT.md), both precision powers beat Poly2 in RMSE and total time on all six development splits. Geographic inverse-distance weighting (IDW) beat Poly2 in RMSE on all six. On regional splits, 567–657 of 1,024 targets lay beyond four hops despite having observations in their components.

The [endpoint audit](../LARGEST_MECHANISM.md) found that exact solves changed saved RMSE by at most 0.00045 flow units, while changing walk banks at fixed parameters could substantially alter predictions. [Sampling $I-L$](../GRF_REPRESENTATION.md) preserves the ideal root after coefficient conversion and reduced approximation error. In a [separate screened comparison](../GRF_BUDGET_RESULTS.md), Poly2 used 28–55% less standalone time than the fastest fitted shifted comparator within 1% median RMSE on four LargeST development splits and 42% less on one 5K H case. Only two fresh banks contributed per split. Both April random-mask 512-walk banks individually missed the symmetric margin in opposite directions. No shifted comparison at 50K follows.

### 4.3. Weather stations

The [fresh USHCN study](../theory/station_fresh/RESULTS.md) used 1,218 stations and four January or July fields from 2012 and 2014. Each mask regime contributed 128 held-out station-months. These fits used exact solves and two bounded optimization starts. At 300 observations, Poly2, Poly4 and Matérn-2 scored 1.933, 1.854 and 1.779 °C pooled RMSE under random masks and 5.101, 5.020 and 4.357 °C under clustering. Doubling degree reduced clustered out-of-range counts from 67 to 52. Matérn-2 also led marginal observation predictive density in both regimes at 300. The masks can hold out different sites. The full record retains a nonconverged Matérn endpoint at 150 clustered observations and two unqualified GRF budgets.

## 5. Discussion and conclusion

A short learned filter is a useful baseline when nearby observations are abundant. Coverage alone cannot certify useful weights. The road comparisons also mix optimizers and numerical budgets, so a faster Matérn fit cannot isolate the effect of covariance choice. Direct polynomial training could change the time comparison. The measured prediction deficits remain a reason to include long-range and geographic alternatives before recommending this workflow.

## References and figure sources

Primary references and original tables are linked inline. Plot paired times and RMSE by teacher from the scaling report's Final comparison, then show missing coverage alongside [station scores by split](../theory/station_fresh/TABLES.md). See the [kernel](../learned_polynomial.py), [operator](../graph_gp.py), [direct reference](../sparse_polynomial_gp.py) and [replay instructions](../REPRODUCTION.md). Raw fit archives are outside the tracked tree.

## Internal author note (not manuscript text)

The covariance and numerical methods have close precedents. This is ready as an empirical technical report. A single paired end-to-end direct versus iterative Poly2 fit on the existing 10K long-range development case, with common initialization and endpoint gradient checks, could clarify how much of the cost deficit survives a change of solver. It would leave transfer to new graphs open.
