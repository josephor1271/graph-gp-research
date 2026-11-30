# Confirmatory road comparison with stronger baselines

[Protocol](CONFIRMATORY_ROAD_PROTOCOL.md) · [Frozen development decision](CONFIRMATORY_ROAD_SELECTION.json) · [PR #27 development](SCALABLE_ROAD_RESULTS.md)

## Preliminary review

All 48 PR #27 endpoint records were decoded using their actual parameter transforms. The covariance scale is the fitted output variance multiplier for heat and polynomial kernels and the prefactor of the inverse shifted Laplacian power for Matérn. The two GRF arms instead have native modulation coefficients with amplitude embedded in the coefficients. Noise is a variance. Its raw-unit value is standardized noise times the training-set variance. Shape coefficients are in the order of the polynomial root coordinates. Factor counts include stored diagonals of both triangular factors.

On the long-range teacher, Heat6 moved to 1.958 at both sizes, close to its ceiling of 2. The wide heat time was 7.672 at 5K and 7.698 at 10K. Six Matérn entries reached log noise −9 (both powers on H and power one on L at both sizes). At 5K on M, power one reached log shift 4 (shift 54.60). A bound hit describes the fitted objective under that parameterization. It does not recover the known measurement-noise variance or establish an unconstrained optimum.

The development continuation kept optimizer state and continued the probe RNG sequence. A larger budget changed some exact likelihoods and test RMSEs. Heat32 on L gained 0.003217 NLL per observation and lowered RMSE by 0.00240, while its score on M worsened despite lower exact NLL. The maximum mean exact NLL improvement across M and L was 0.001957, just below the prespecified 0.002 trigger. The selected 100 updates are a fixed study budget. The long-range heat fit in particular still improved with more updates. Model optimization error is distinct from the difference between the CG/SLQ endpoints and a dense reference for the same fitted covariance.

For wide heat, the rule uses degrees 14, 18, 22 and 27 at the respective diffusion-time ceilings 2, 4, 7 and 12. The implementation keeps the same recurrence and differentiates the selected coefficient function. Degree switches can produce tiny discontinuities. For ceiling u and first omitted order k ≥ u, the absolute Chebyshev tail is bounded by
`2 exp(−u + u²/(4(k+1))) (u/2)^k / (k! (1 − u/(2(k+1))))`.
Doubling that tail covers coefficient aliasing. The derivative bound follows by multiplying the exponential by minus the spectral argument, which only shifts Chebyshev modes by one. The resulting error is below 5e-11 and the response error remains below one tenth of the minimum exact response in each interval. Both polynomials were checked at their common boundary on the spectral grid.

The largest sampled response and time-derivative errors were 1.05e-12 and 1.62e-12, across 65 time points per interval and 2,049 spectral points. The smallest response was 3.71e-11. The largest dense-reference discrepancy for values, posterior means or raw gradients was 1.96e-12. The original two-state, three-seed 32/16 tests passed on 1K. Their worst absolute NLL and normalized mean differences were 0.00832 and 0.000205. Guarded development training/backward and prediction used the original sparse checks for every operator arm.

At 100 updates the cheaper heat rule reduced development training time by 41.0% on M and 29.4% on L. Exact NLL differences from Heat32 were below 2e-14 at the measured 100-update endpoints. The time lookup has no access to outcomes. The same numerical tolerances and stochastic budgets were used across all operator arms. Exact sparse likelihood and L-BFGS-B are retained for Matérn. The gradient cost is included in the comparison and measured below.

## Development continuation

Both checkpoints use dense Cholesky on the same finite covariance and the same training and test data. NLL is per observation. Gradient norms are in raw optimizer coordinates.

| Teacher | Arm | Exact NLL, 100 → 200 | Raw gradient norm, 100 → 200 | Exact-prediction RMSE, 100 → 200 | Training s, 100 → 200 |
|---|---|---|---|---|---|
| M | Poly2 | 1.407986 → 1.408089 | 0.004693 → 0.0121 | 0.60524 → 0.60519 | 2.31 → 4.76 |
| M | J3 | 1.414029 → 1.414075 | 0.008086 → 0.01021 | 0.59910 → 0.59912 | 4.30 → 8.57 |
| M | Heat6 | 1.414993 → 1.414783 | 0.0005755 → 0.0006122 | 0.59953 → 0.59991 | 3.08 → 6.14 |
| M | Heat32 | 1.410744 → 1.410048 | 0.001965 → 0.001062 | 0.60250 → 0.60504 | 13.17 → 26.64 |
| M | HeatWide | 1.410744 → 1.410048 | 0.001965 → 0.001062 | 0.60250 → 0.60504 | 7.77 → 17.30 |
| L | Poly2 | 1.263202 → 1.263056 | 0.05228 → 0.06741 | 0.37998 → 0.38014 | 2.42 → 4.86 |
| L | J3 | 1.318745 → 1.318344 | 0.02417 → 0.02278 | 0.40004 → 0.39786 | 4.26 → 8.48 |
| L | Heat6 | 1.321536 → 1.320534 | 0.002273 → 0.001363 | 0.40213 → 0.40147 | 3.47 → 6.67 |
| L | Heat32 | 1.248467 → 1.245250 | 0.006457 → 0.003727 | 0.36000 → 0.35760 | 13.75 → 27.12 |
| L | HeatWide | 1.248467 → 1.245250 | 0.006457 → 0.003727 | 0.36000 → 0.35760 | 9.70 → 21.26 |

## Sparse Matérn timing audit

Fresh profiling replay of PR #27’s 5K long-range case. Gradient time includes all six perturbed likelihood evaluations per central gradient. LU storage counts nonzeros in both factors, including their diagonals. The prior factors are for the shifted Laplacian and the posterior factors are for the noisy posterior precision.

| Power | Training s | Gradient s | Gradient share | Likelihood evaluations | Prior matrix → LU nonzeros | Posterior precision → LU nonzeros |
|---|---|---|---|---|---|---|
| 1 | 4.666 | 3.996 | 85.6% | 203 | 25,774 → 172,284 | 25,774 → 172,284 |
| 2 | 6.096 | 5.223 | 85.7% | 140 | 25,774 → 172,284 | 67,680 → 544,946 |

## All PR #27 fitted physical parameters

| Case | Arm | Heat time | Shift | Scale | Standardized noise var. | Raw noise var. | Shape or modulation | Bound | Prior LU / A and posterior LU / P |
|---|---|---|---|---|---|---|---|---|---|
| 5K H | Heat32 | 1.70254 | — | 2.40045 | 0.374354 | 0.147548 | — | — | — |
| 5K H | Heat6 | 1.63853 | — | 2.45006 | 0.334986 | 0.132031 | — | — | — |
| 5K H | J3 | — | — | — | 0.486032 | 0.191565 | 1.33993, -0.685104, -0.0464529 | — | — |
| 5K H | J5 | — | — | — | 0.399612 | 0.157503 | 1.40517, -0.576313, -0.146985, -0.00387767, 0.011084 | — | — |
| 5K H | M1 | — | 0.335882 | 1.0948 | 0.00012341 | 4.86408e-05 | — | log noise=-9 | 172,284 / 25,774 · 172,284 / 25,774 |
| 5K H | M2 | — | 1.16285 | 3.88991 | 0.00012341 | 4.86408e-05 | — | log noise=-9 | 172,284 / 25,774 · 544,946 / 67,680 |
| 5K H | Poly2 | — | — | 1.99733 | 0.425746 | 0.167804 | -0.54719, -0.0030744 | — | — |
| 5K H | Poly4 | — | — | 2.89833 | 0.408002 | 0.16081 | -0.411425, 0.0782559, -0.000934026, 0.0863279 | — | — |
| 5K M | Heat32 | 2.57445 | — | 0.288958 | 0.946324 | 0.384264 | — | — | — |
| 5K M | Heat6 | 1.6065 | — | 0.260646 | 0.923507 | 0.375 | — | — | — |
| 5K M | J3 | — | — | — | 0.80108 | 0.325287 | 0.73374, -1.19369, 0.216177 | — | — |
| 5K M | J5 | — | — | — | 0.72498 | 0.294386 | 0.734492, -1.52891, 0.337181, 0.0984802, -0.039692 | — | — |
| 5K M | M1 | — | 54.5982 | 0.254097 | 0.995439 | 0.404208 | — | log shift=4 | 172,284 / 25,774 · 172,284 / 25,774 |
| 5K M | M2 | — | 27.1056 | 0.133332 | 0.999837 | 0.405994 | — | — | 172,284 / 25,774 · 544,946 / 67,680 |
| 5K M | Poly2 | — | — | 0.721269 | 0.781231 | 0.317227 | 0.0940056, 0.39743 | — | — |
| 5K M | Poly4 | — | — | 1.42744 | 0.740307 | 0.300609 | 0.160057, 0.349217, -0.0596257, 0.205886 | — | — |
| 5K L | Heat32 | 7.6723 | — | 11.2433 | 0.41425 | 0.0936715 | — | — | — |
| 5K L | Heat6 | 1.95847 | — | 3.75061 | 0.0765724 | 0.0173148 | — | — | — |
| 5K L | J3 | — | — | — | 0.237249 | 0.0536476 | 1.95671, -1.76998, 0.189869 | — | — |
| 5K L | J5 | — | — | — | 0.296705 | 0.067092 | 2.12353, -2.33247, 0.0471295, 0.238182, 0.0169783 | — | — |
| 5K L | M1 | — | 0.0180372 | 0.498319 | 0.00012341 | 2.79058e-05 | — | log noise=-9 | 172,284 / 25,774 · 172,284 / 25,774 |
| 5K L | M2 | — | 0.0986385 | 0.200115 | 0.272623 | 0.0616464 | — | — | 172,284 / 25,774 · 544,946 / 67,680 |
| 5K L | Poly2 | — | — | 8.57059 | 0.190105 | 0.0429873 | -0.308902, 0.441772 | — | — |
| 5K L | Poly4 | — | — | 11.5665 | 0.347265 | 0.0785248 | -0.385982, 0.296939, -0.162821, 0.0109543 | — | — |
| 10K H | Heat32 | 1.78883 | — | 2.63985 | 0.351242 | 0.134862 | — | — | — |
| 10K H | Heat6 | 1.69979 | — | 2.70174 | 0.306789 | 0.117794 | — | — | — |
| 10K H | J3 | — | — | — | 0.427753 | 0.16424 | 1.35839, -0.52604, -0.184965 | — | — |
| 10K H | J5 | — | — | — | 0.43799 | 0.16817 | 1.43171, -0.712258, -0.112905, 0.0107169, -0.00364982 | — | — |
| 10K H | M1 | — | 0.305115 | 1.04812 | 0.00012341 | 4.73843e-05 | — | log noise=-9 | 406,992 / 51,516 · 406,992 / 51,516 |
| 10K H | M2 | — | 1.05672 | 3.4199 | 0.00012341 | 4.73843e-05 | — | log noise=-9 | 406,992 / 51,516 · 1,385,904 / 135,432 |
| 10K H | Poly2 | — | — | 2.25698 | 0.430561 | 0.165318 | -0.547183, 0.024573 | — | — |
| 10K H | Poly4 | — | — | 2.11017 | 0.474651 | 0.182247 | -0.510621, 0.0771463, 0.0516441, 0.0140759 | — | — |
| 10K M | Heat32 | 1.8909 | — | 0.305778 | 0.938523 | 0.371341 | — | — | — |
| 10K M | Heat6 | 1.52288 | — | 0.306621 | 0.921334 | 0.364539 | — | — | — |
| 10K M | J3 | — | — | — | 0.802167 | 0.317389 | 0.823822, -0.566198, -0.151836 | — | — |
| 10K M | J5 | — | — | — | 0.83397 | 0.329973 | 0.796707, -0.80105, 0.0597402, -0.024258, -0.00933524 | — | — |
| 10K M | M1 | — | 0.152519 | 0.0437787 | 0.947478 | 0.374884 | — | — | 406,992 / 51,516 · 406,992 / 51,516 |
| 10K M | M2 | — | 0.413218 | 0.0468662 | 0.959352 | 0.379582 | — | — | 406,992 / 51,516 · 1,385,904 / 135,432 |
| 10K M | Poly2 | — | — | 0.711234 | 0.7217 | 0.285551 | 0.0620186, 0.301863 | — | — |
| 10K M | Poly4 | — | — | 0.619842 | 0.679931 | 0.269025 | 0.0798779, 0.340571, 0.129009, -0.00262568 | — | — |
| 10K L | Heat32 | 7.69779 | — | 11.5646 | 0.404487 | 0.0962695 | — | — | — |
| 10K L | Heat6 | 1.95777 | — | 3.7376 | 0.0846232 | 0.0201406 | — | — | — |
| 10K L | J3 | — | — | — | 0.202497 | 0.048195 | 2.03147, -2.13859, 0.308589 | — | — |
| 10K L | J5 | — | — | — | 0.19997 | 0.0475937 | 2.18885, -2.52766, 0.133542, 0.174642, 0.022841 | — | — |
| 10K L | M1 | — | 0.0143663 | 0.481602 | 0.00012341 | 2.9372e-05 | — | log noise=-9 | 406,992 / 51,516 · 406,992 / 51,516 |
| 10K L | M2 | — | 0.085299 | 0.168351 | 0.29069 | 0.0691853 | — | — | 406,992 / 51,516 · 1,385,904 / 135,432 |
| 10K L | Poly2 | — | — | 7.99538 | 0.273051 | 0.0649871 | -0.323491, 0.408537 | — | — |
| 10K L | Poly4 | — | — | 11.6341 | 0.399012 | 0.0949663 | -0.301601, 0.274496, -0.147935, 0.037874 | — | — |
