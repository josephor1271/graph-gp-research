# Confirmatory road comparison with stronger baselines

[Protocol](CONFIRMATORY_ROAD_PROTOCOL.md) · [Frozen development decision](CONFIRMATORY_ROAD_SELECTION.json) · [PR #27 development](SCALABLE_ROAD_RESULTS.md)

**Decision.** The paired study does not support a broad larger-scale campaign for Poly2 against the stronger alternatives. H met both practical thresholds and is the only regime that supports a larger test under this design. On M, Poly2 stayed within the accuracy margin but was 3.5% slower in geometric mean time than the fastest eligible comparator. On L, the accuracy margin failed. The result depends on the regime, so a single ranking across teachers would obscure the tradeoff.

## Prespecified decision by teacher

| Teacher | Worst Poly2 RMSE excess | Standalone ratio | Amortized ratio | Criterion |
|---|---|---|---|---|
| H | +0.399% | 0.766 | 0.766 | Pass |
| M | +0.104% | 1.035 | 1.035 | Fail |
| L | +2.044% | 0.853 | 0.853 | Fail |

## Paired results

Cells give noisy-test RMSE in original units / standalone seconds. Split IDs are size, replicate and teacher.

| Split | Outside four hops | Poly2 | J3 | Heat6 | HeatWide | M1 | M2 |
|---|---|---|---|---|---|---|---|
| 5K / 1 / H | 0/1250 | 0.61581 / 5.3 | 0.61480 / 15.5 | 0.61346 / 8.1 | 0.61346 / 15.2 | 0.61358 / 7.1 | 0.61337 / 12.4 |
| 5K / 2 / H | 0/1250 | 0.61622 / 5.2 | 0.61677 / 15.0 | 0.61420 / 7.2 | 0.61444 / 14.9 | 0.61504 / 5.6 | 0.61439 / 11.3 |
| 10K / 1 / H | 0/2500 | 0.60015 / 11.8 | 0.60195 / 31.7 | 0.59996 / 17.0 | 0.60014 / 37.0 | 0.60020 / 18.5 | 0.59987 / 30.5 |
| 10K / 2 / H | 0/2500 | 0.60806 / 12.0 | 0.60864 / 33.5 | 0.60801 / 17.0 | 0.60847 / 47.0 | 0.60925 / 16.8 | 0.60806 / 38.2 |
| 5K / 1 / M | 0/1250 | 0.63758 / 5.3 | 0.63855 / 15.4 | 0.63692 / 7.2 | 0.63695 / 14.8 | 0.63700 / 4.7 | 0.63700 / 7.6 |
| 5K / 2 / M | 0/1250 | 0.64658 / 5.3 | 0.64673 / 15.0 | 0.64777 / 7.1 | 0.64774 / 15.1 | 0.64815 / 3.5 | 0.64806 / 4.5 |
| 10K / 1 / M | 0/2500 | 0.61050 / 11.8 | 0.61138 / 31.5 | 0.61315 / 17.0 | 0.61298 / 40.6 | 0.61281 / 12.5 | 0.61281 / 19.9 |
| 10K / 2 / M | 0/2500 | 0.63286 / 12.0 | 0.63282 / 33.9 | 0.63575 / 17.0 | 0.63552 / 41.0 | 0.63551 / 21.1 | 0.63551 / 23.6 |
| 5K / 1 / L | 0/1250 | 0.38926 / 5.4 | 0.40400 / 15.4 | 0.41110 / 7.1 | 0.38147 / 22.4 | 0.38826 / 6.3 | 0.38385 / 7.6 |
| 5K / 2 / L | 0/1250 | 0.39939 / 5.4 | 0.43338 / 15.0 | 0.43379 / 7.2 | 0.39336 / 21.5 | 0.39662 / 5.2 | 0.39218 / 6.1 |
| 10K / 1 / L | 0/2500 | 0.38152 / 12.5 | 0.41095 / 35.2 | 0.41029 / 17.8 | 0.37391 / 59.0 | 0.37761 / 14.3 | 0.37393 / 19.1 |
| 10K / 2 / L | 0/2500 | 0.39128 / 12.5 | 0.40712 / 33.7 | 0.40992 / 17.2 | 0.38451 / 59.4 | 0.38748 / 12.6 | 0.38462 / 17.8 |

## Regional holdout

The band contains 600 targets, including 271 outside four hops. The training-mean RMSE is 0.50711 on those targets.

| Arm | Overall RMSE | Covered (329) | Out of range (271) | Standalone s |
|---|---|---|---|---|
| Poly2 | 0.45820 | 0.41359 | 0.50711 | 5.6 |
| HeatWide | 0.45380 | 0.40819 | 0.50365 | 23.0 |
| M1 | 0.45778 | 0.42275 | 0.49700 | 6.4 |
| M2 | 0.45291 | 0.41363 | 0.49643 | 6.7 |


All 7,500 random-split targets were within four hops on their respective graph splits. The total counts each size and replicate once. H, M and L each reuse those target sets. Poly2's 1.76–2.04% longer-range RMSE excess therefore occurs with full geometric coverage, which leaves room for differences in covariance shape and fitted weights. In the regional band, the 271 out-of-range Poly2 means equaled the training mean to within 1e-12 in standardized units. Matérn-2 lowered RMSE from 0.50711 to 0.49643 in that stratum. This is one fixed mask, and its empirical noisy-target residuals do not estimate the Task B population risk identity.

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

At the PR #27 initial state, factor fill on 5K matched the 5K counts below for the replayed L endpoints. On 10K, the shift and power-one posterior each expanded from 51,516 matrix nonzeros to 406,992 factor nonzeros. The power-two posterior expanded from 135,432 to 1,385,904. Finite-difference time accounted for 85.45–85.81% across all 26 new Matérn fits. These timings include that expense and use the established exact sparse objective with a distinct optimizer budget. More efficient gradient computation could change the measured cost comparison.

## Limitations and validation

There are four independent graph/field/split draws for each teacher, with two at each size. Teachers share noise and masks, and H and M also share latent signal. The protocol compares one official J3 bank per graph and single-worker timings on one machine. Variation with machine load, graph family, observation design, optimizer choice and factor ordering remains open. Fresh timings include bank deserialization in setup and charge sampler time in standalone totals. Peak parent RSS excludes concurrent sampler children. The largest parent peak was 633.1 MiB.

All 72 random-split and four regional fits completed within the original residual gate (worst relative residual 9.87e-5). Historical 100-update raw fit coordinates matched in all 24 fresh H/M replay cases to within 6.61e-15. An independent Boolean four-hop expansion matched every distinct split count. All nine repository tests passed in both environments. Existing strict-CG test warnings and upstream sparse warnings are retained in the local logs.

The ignored archive `results/confirmatory_road/handoff.tar.gz` contains 276 checksummed files, including fresh measurements, all endpoint audit inputs, qualification data, test logs, and the serial launch and reporting scripts. SHA-256 of the archive is `dbf1274be89309d1e2fdbfed3ecb29b42857d4a4a9546c2a0103e2a469660630`. Extract to a scratch directory, then run `shasum -a 256 -c SHA256SUMS` there. The manifest SHA-256 is `1691006b9aad0a7034dc76d33b557e9ed424d47370f9146ccacea516e2b21d72`. For a clean repetition, copy the PR #27 files under `results/scalable_road` and the confirmatory `launch.sh` into their respective ignored output directories. Set `ROAD_ARCHIVE` to the extracted `archive` directory and follow the protocol. The full comparison is reviewable directly in this report.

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

## Per-comparator accuracy differences and time ratios

Positive RMSE differences favor the comparator. Ratios below one favor Poly2.

| Split | Comparator | Poly2 ΔRMSE | Relative Δ | Standalone ratio | Amortized ratio |
|---|---|---|---|---|---|
| 5K / 1 / H | J3 | +0.00101 | +0.17% | 0.343 | 0.422 |
| 5K / 1 / H | Heat6 | +0.00235 | +0.38% | 0.657 | 0.657 |
| 5K / 1 / H | HeatWide | +0.00236 | +0.38% | 0.350 | 0.350 |
| 5K / 1 / H | M1 | +0.00223 | +0.36% | 0.747 | 0.747 |
| 5K / 1 / H | M2 | +0.00245 | +0.40% | 0.429 | 0.429 |
| 5K / 2 / H | J3 | -0.00055 | -0.09% | 0.345 | 0.417 |
| 5K / 2 / H | Heat6 | +0.00202 | +0.33% | 0.720 | 0.720 |
| 5K / 2 / H | HeatWide | +0.00178 | +0.29% | 0.347 | 0.347 |
| 5K / 2 / H | M1 | +0.00118 | +0.19% | 0.925 | 0.925 |
| 5K / 2 / H | M2 | +0.00183 | +0.30% | 0.458 | 0.458 |
| 10K / 1 / H | J3 | -0.00180 | -0.30% | 0.371 | 0.446 |
| 10K / 1 / H | Heat6 | +0.00019 | +0.03% | 0.695 | 0.695 |
| 10K / 1 / H | HeatWide | +0.00001 | +0.00% | 0.318 | 0.318 |
| 10K / 1 / H | M1 | -0.00005 | -0.01% | 0.636 | 0.636 |
| 10K / 1 / H | M2 | +0.00028 | +0.05% | 0.385 | 0.385 |
| 10K / 2 / H | J3 | -0.00058 | -0.10% | 0.359 | 0.452 |
| 10K / 2 / H | Heat6 | +0.00004 | +0.01% | 0.709 | 0.709 |
| 10K / 2 / H | HeatWide | -0.00041 | -0.07% | 0.256 | 0.256 |
| 10K / 2 / H | M1 | -0.00119 | -0.20% | 0.717 | 0.717 |
| 10K / 2 / H | M2 | +0.00000 | +0.00% | 0.315 | 0.315 |
| 5K / 1 / M | J3 | -0.00097 | -0.15% | 0.344 | 0.423 |
| 5K / 1 / M | Heat6 | +0.00066 | +0.10% | 0.738 | 0.738 |
| 5K / 1 / M | HeatWide | +0.00063 | +0.10% | 0.358 | 0.358 |
| 5K / 1 / M | M1 | +0.00058 | +0.09% | 1.132 | 1.132 |
| 5K / 1 / M | M2 | +0.00058 | +0.09% | 0.694 | 0.694 |
| 5K / 2 / M | J3 | -0.00015 | -0.02% | 0.350 | 0.423 |
| 5K / 2 / M | Heat6 | -0.00119 | -0.18% | 0.742 | 0.742 |
| 5K / 2 / M | HeatWide | -0.00116 | -0.18% | 0.349 | 0.349 |
| 5K / 2 / M | M1 | -0.00157 | -0.24% | 1.519 | 1.519 |
| 5K / 2 / M | M2 | -0.00148 | -0.23% | 1.163 | 1.163 |
| 10K / 1 / M | J3 | -0.00088 | -0.14% | 0.374 | 0.449 |
| 10K / 1 / M | Heat6 | -0.00265 | -0.43% | 0.694 | 0.694 |
| 10K / 1 / M | HeatWide | -0.00247 | -0.40% | 0.290 | 0.290 |
| 10K / 1 / M | M1 | -0.00231 | -0.38% | 0.945 | 0.945 |
| 10K / 1 / M | M2 | -0.00231 | -0.38% | 0.593 | 0.593 |
| 10K / 2 / M | J3 | +0.00004 | +0.01% | 0.355 | 0.446 |
| 10K / 2 / M | Heat6 | -0.00288 | -0.45% | 0.707 | 0.707 |
| 10K / 2 / M | HeatWide | -0.00265 | -0.42% | 0.293 | 0.293 |
| 10K / 2 / M | M1 | -0.00265 | -0.42% | 0.570 | 0.570 |
| 10K / 2 / M | M2 | -0.00265 | -0.42% | 0.510 | 0.510 |
| 5K / 1 / L | J3 | -0.01474 | -3.65% | 0.347 | 0.427 |
| 5K / 1 / L | Heat6 | -0.02183 | -5.31% | 0.752 | 0.752 |
| 5K / 1 / L | HeatWide | +0.00780 | +2.04% | 0.239 | 0.239 |
| 5K / 1 / L | M1 | +0.00101 | +0.26% | 0.852 | 0.852 |
| 5K / 1 / L | M2 | +0.00541 | +1.41% | 0.700 | 0.700 |
| 5K / 2 / L | J3 | -0.03398 | -7.84% | 0.358 | 0.433 |
| 5K / 2 / L | Heat6 | -0.03440 | -7.93% | 0.750 | 0.750 |
| 5K / 2 / L | HeatWide | +0.00604 | +1.53% | 0.250 | 0.250 |
| 5K / 2 / L | M1 | +0.00277 | +0.70% | 1.024 | 1.024 |
| 5K / 2 / L | M2 | +0.00721 | +1.84% | 0.874 | 0.874 |
| 10K / 1 / L | J3 | -0.02943 | -7.16% | 0.354 | 0.417 |
| 10K / 1 / L | Heat6 | -0.02877 | -7.01% | 0.702 | 0.702 |
| 10K / 1 / L | HeatWide | +0.00761 | +2.03% | 0.212 | 0.212 |
| 10K / 1 / L | M1 | +0.00390 | +1.03% | 0.874 | 0.874 |
| 10K / 1 / L | M2 | +0.00758 | +2.03% | 0.654 | 0.654 |
| 10K / 2 / L | J3 | -0.01584 | -3.89% | 0.371 | 0.467 |
| 10K / 2 / L | Heat6 | -0.01864 | -4.55% | 0.725 | 0.725 |
| 10K / 2 / L | HeatWide | +0.00678 | +1.76% | 0.210 | 0.210 |
| 10K / 2 / L | M1 | +0.00380 | +0.98% | 0.990 | 0.990 |
| 10K / 2 / L | M2 | +0.00666 | +1.73% | 0.703 | 0.703 |

## Cost and numerical ledger

Time is seconds. The setup column includes bank loading if applicable. Gradient share is only for precision fits. CG counts give the range over training solves and the cold prediction iteration count.

| Split | Arm | NLL | Residual | Input | Setup | Bank | Learn | Predict | Amortized | Peak parent MiB | CG | FD share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5K / 1 / H | Poly2 | 1.40280 | 4.0e-06 | 0.0087 | 0.3904 | 0.0000 | 4.9084 | 0.0104 | 5.3093 | 475 | 17–17 / 11 | — |
| 5K / 1 / H | J3 | 1.40514 | 8.2e-06 | 0.0086 | 0.3902 | 2.8892 | 12.1476 | 0.0347 | 12.5726 | 522 | 17–17 / 11 | — |
| 5K / 1 / H | Heat6 | 1.40626 | 5.6e-06 | 0.0089 | 0.4107 | 0.0000 | 7.6579 | 0.0162 | 8.0849 | 515 | 17–17 / 11 | — |
| 5K / 1 / H | HeatWide | 1.40622 | 4.9e-06 | 0.0087 | 0.3749 | 0.0000 | 14.7673 | 0.0366 | 15.1788 | 519 | 17–17 / 11 | — |
| 5K / 1 / H | M1 | 1.40714 | 1.9e-12 | 0.0083 | 0.0000 | 0.0000 | 7.0988 | 0.0131 | 7.1119 | 498 | direct | 85.7% |
| 5K / 1 / H | M2 | 1.40582 | 2.7e-12 | 0.0086 | 0.0000 | 0.0000 | 12.3516 | 0.0293 | 12.3810 | 580 | direct | 85.8% |
| 5K / 2 / H | Poly2 | 1.39588 | 3.7e-06 | 0.0087 | 0.3842 | 0.0000 | 4.7793 | 0.0106 | 5.1741 | 476 | 17–17 / 11 | — |
| 5K / 2 / H | J3 | 1.39970 | 6.8e-06 | 0.0088 | 0.3946 | 2.5985 | 11.9812 | 0.0352 | 12.4109 | 498 | 17–17 / 11 | — |
| 5K / 2 / H | Heat6 | 1.39731 | 3.5e-06 | 0.0086 | 0.3853 | 0.0000 | 6.7826 | 0.0166 | 7.1846 | 512 | 17–17 / 11 | — |
| 5K / 2 / H | HeatWide | 1.39737 | 7.9e-06 | 0.0088 | 0.3872 | 0.0000 | 14.5011 | 0.0341 | 14.9223 | 494 | 17–17 / 11 | — |
| 5K / 2 / H | M1 | 1.40098 | 1.8e-12 | 0.0088 | 0.0000 | 0.0000 | 5.5807 | 0.0110 | 5.5917 | 495 | direct | 85.7% |
| 5K / 2 / H | M2 | 1.39950 | 2.7e-12 | 0.0089 | 0.0000 | 0.0000 | 11.2671 | 0.0317 | 11.2989 | 574 | direct | 85.7% |
| 10K / 1 / H | Poly2 | 1.40874 | 7.1e-06 | 0.0140 | 0.3913 | 0.0000 | 11.3643 | 0.0184 | 11.7740 | 519 | 17–17 / 11 | — |
| 10K / 1 / H | J3 | 1.41051 | 3.8e-06 | 0.0133 | 0.3865 | 5.2828 | 25.9612 | 0.0664 | 26.4141 | 586 | 17–17 / 11 | — |
| 10K / 1 / H | Heat6 | 1.40869 | 9.3e-06 | 0.0135 | 0.3881 | 0.0000 | 16.5273 | 0.0355 | 16.9509 | 533 | 17–17 / 11 | — |
| 10K / 1 / H | HeatWide | 1.40874 | 8.2e-06 | 0.0132 | 0.3876 | 0.0000 | 36.5757 | 0.0810 | 37.0444 | 603 | 17–17 / 11 | — |
| 10K / 1 / H | M1 | 1.40830 | 1.8e-12 | 0.0132 | 0.0000 | 0.0000 | 18.4912 | 0.0288 | 18.5199 | 582 | direct | 85.7% |
| 10K / 1 / H | M2 | 1.40824 | 3.0e-15 | 0.0134 | 0.0000 | 0.0000 | 30.4645 | 0.0812 | 30.5457 | 556 | direct | 85.7% |
| 10K / 2 / H | Poly2 | 1.40025 | 4.8e-06 | 0.0136 | 0.5136 | 0.0000 | 11.4934 | 0.0225 | 12.0294 | 518 | 17–17 / 11 | — |
| 10K / 2 / H | J3 | 1.40078 | 3.1e-06 | 0.0133 | 0.3944 | 6.9632 | 26.1246 | 0.0661 | 26.5850 | 590 | 17–17 / 11 | — |
| 10K / 2 / H | Heat6 | 1.40022 | 6.7e-06 | 0.0135 | 0.3861 | 0.0000 | 16.5555 | 0.0371 | 16.9787 | 528 | 17–17 / 11 | — |
| 10K / 2 / H | HeatWide | 1.40026 | 4.9e-06 | 0.0134 | 0.5203 | 0.0000 | 46.3836 | 0.0663 | 46.9702 | 616 | 17–17 / 11 | — |
| 10K / 2 / H | M1 | 1.39975 | 1.8e-12 | 0.0136 | 0.0000 | 0.0000 | 16.7559 | 0.0257 | 16.7816 | 626 | direct | 85.8% |
| 10K / 2 / H | M2 | 1.39940 | 2.2e-14 | 0.0169 | 0.0000 | 0.0000 | 38.0990 | 0.0811 | 38.1802 | 566 | direct | 85.7% |
| 5K / 1 / M | Poly2 | 1.41754 | 6.4e-07 | 0.0087 | 0.3839 | 0.0000 | 4.9150 | 0.0105 | 5.3094 | 478 | 17–17 / 11 | — |
| 5K / 1 / M | J3 | 1.41660 | 2.6e-06 | 0.0088 | 0.3891 | 2.8892 | 12.1209 | 0.0358 | 12.5458 | 525 | 17–17 / 11 | — |
| 5K / 1 / M | Heat6 | 1.41953 | 2.6e-06 | 0.0084 | 0.3861 | 0.0000 | 6.7889 | 0.0149 | 7.1899 | 481 | 17–17 / 11 | — |
| 5K / 1 / M | HeatWide | 1.41949 | 2.2e-06 | 0.0084 | 0.3863 | 0.0000 | 14.4276 | 0.0325 | 14.8463 | 494 | 17–17 / 11 | — |
| 5K / 1 / M | M1 | 1.41894 | 2.7e-17 | 0.0085 | 0.0000 | 0.0000 | 4.6786 | 0.0136 | 4.6922 | 499 | direct | 85.7% |
| 5K / 1 / M | M2 | 1.41894 | 0.0e+00 | 0.0087 | 0.0000 | 0.0000 | 7.6198 | 0.0298 | 7.6495 | 554 | direct | 85.7% |
| 5K / 2 / M | Poly2 | 1.41870 | 4.1e-06 | 0.0087 | 0.3877 | 0.0000 | 4.8559 | 0.0100 | 5.2535 | 477 | 17–17 / 11 | — |
| 5K / 2 / M | J3 | 1.41919 | 2.7e-06 | 0.0083 | 0.3951 | 2.5985 | 11.9834 | 0.0347 | 12.4131 | 490 | 17–17 / 11 | — |
| 5K / 2 / M | Heat6 | 1.41878 | 2.7e-06 | 0.0086 | 0.3836 | 0.0000 | 6.6781 | 0.0154 | 7.0772 | 478 | 17–17 / 11 | — |
| 5K / 2 / M | HeatWide | 1.41878 | 2.4e-06 | 0.0089 | 0.3900 | 0.0000 | 14.6367 | 0.0355 | 15.0622 | 522 | 17–17 / 11 | — |
| 5K / 2 / M | M1 | 1.41892 | 9.1e-17 | 0.0087 | 0.0000 | 0.0000 | 3.4475 | 0.0110 | 3.4585 | 499 | direct | 85.7% |
| 5K / 2 / M | M2 | 1.41891 | 7.9e-17 | 0.0087 | 0.0000 | 0.0000 | 4.4867 | 0.0325 | 4.5191 | 541 | direct | 85.7% |
| 10K / 1 / M | Poly2 | 1.41579 | 1.3e-06 | 0.0131 | 0.3925 | 0.0000 | 11.3710 | 0.0219 | 11.7854 | 517 | 17–17 / 11 | — |
| 10K / 1 / M | J3 | 1.41571 | 1.8e-06 | 0.0138 | 0.3844 | 5.2828 | 25.8159 | 0.0653 | 26.2656 | 537 | 17–17 / 11 | — |
| 10K / 1 / M | Heat6 | 1.41932 | 5.4e-07 | 0.0135 | 0.3932 | 0.0000 | 16.5539 | 0.0336 | 16.9807 | 524 | 17–17 / 11 | — |
| 10K / 1 / M | HeatWide | 1.41915 | 5.7e-07 | 0.0140 | 0.3939 | 0.0000 | 40.1460 | 0.0905 | 40.6304 | 565 | 17–17 / 11 | — |
| 10K / 1 / M | M1 | 1.41894 | 1.6e-17 | 0.0134 | 0.0000 | 0.0000 | 12.4425 | 0.0292 | 12.4717 | 557 | direct | 85.7% |
| 10K / 1 / M | M2 | 1.41894 | 0.0e+00 | 0.0133 | 0.0000 | 0.0000 | 19.7893 | 0.0817 | 19.8710 | 562 | direct | 85.7% |
| 10K / 2 / M | Poly2 | 1.41697 | 1.2e-06 | 0.0135 | 0.3877 | 0.0000 | 11.6335 | 0.0197 | 12.0409 | 530 | 17–17 / 11 | — |
| 10K / 2 / M | J3 | 1.41678 | 1.7e-06 | 0.0135 | 0.3916 | 6.9632 | 26.5287 | 0.0660 | 26.9863 | 551 | 17–17 / 11 | — |
| 10K / 2 / M | Heat6 | 1.41891 | 5.4e-06 | 0.0133 | 0.3881 | 0.0000 | 16.6199 | 0.0316 | 17.0396 | 524 | 17–17 / 11 | — |
| 10K / 2 / M | HeatWide | 1.41865 | 6.1e-06 | 0.0134 | 0.3884 | 0.0000 | 40.5359 | 0.1029 | 41.0272 | 609 | 17–17 / 11 | — |
| 10K / 2 / M | M1 | 1.41840 | 1.0e-16 | 0.0134 | 0.0000 | 0.0000 | 21.1076 | 0.0286 | 21.1362 | 573 | direct | 85.7% |
| 10K / 2 / M | M2 | 1.41827 | 1.2e-16 | 0.0133 | 0.0000 | 0.0000 | 23.5410 | 0.0811 | 23.6221 | 564 | direct | 85.7% |
| 5K / 1 / L | Poly2 | 1.28577 | 5.8e-05 | 0.0087 | 0.3862 | 0.0000 | 4.9527 | 0.0150 | 5.3539 | 475 | 17–17 / 17 | — |
| 5K / 1 / L | J3 | 1.33599 | 8.0e-05 | 0.0089 | 0.3912 | 2.8892 | 12.1175 | 0.0387 | 12.5474 | 498 | 17–17 / 13 | — |
| 5K / 1 / L | Heat6 | 1.33011 | 6.0e-05 | 0.0088 | 0.3927 | 0.0000 | 6.7126 | 0.0168 | 7.1221 | 478 | 17–17 / 13 | — |
| 5K / 1 / L | HeatWide | 1.28075 | 8.2e-05 | 0.0086 | 0.3860 | 0.0000 | 21.9527 | 0.0925 | 22.4311 | 516 | 17–17 / 16 | — |
| 5K / 1 / L | M1 | 1.28464 | 3.3e-12 | 0.0090 | 0.0000 | 0.0000 | 6.2720 | 0.0129 | 6.2849 | 507 | direct | 85.7% |
| 5K / 1 / L | M2 | 1.28008 | 2.8e-15 | 0.0088 | 0.0000 | 0.0000 | 7.6172 | 0.0296 | 7.6468 | 532 | direct | 85.7% |
| 5K / 2 / L | Poly2 | 1.28199 | 6.0e-05 | 0.0086 | 0.3890 | 0.0000 | 4.9663 | 0.0143 | 5.3696 | 480 | 17–17 / 17 | — |
| 5K / 2 / L | J3 | 1.33241 | 6.0e-05 | 0.0084 | 0.3928 | 2.5985 | 11.9567 | 0.0409 | 12.3903 | 493 | 17–17 / 14 | — |
| 5K / 2 / L | Heat6 | 1.31780 | 8.7e-05 | 0.0087 | 0.3840 | 0.0000 | 6.7576 | 0.0191 | 7.1606 | 481 | 17–17 / 13 | — |
| 5K / 2 / L | HeatWide | 1.27612 | 7.2e-05 | 0.0091 | 0.3929 | 0.0000 | 21.0040 | 0.0958 | 21.4928 | 508 | 17–17 / 16 | — |
| 5K / 2 / L | M1 | 1.28214 | 2.7e-12 | 0.0088 | 0.0000 | 0.0000 | 5.2312 | 0.0114 | 5.2426 | 488 | direct | 85.7% |
| 5K / 2 / L | M2 | 1.27791 | 2.9e-15 | 0.0089 | 0.0000 | 0.0000 | 6.1137 | 0.0317 | 6.1454 | 555 | direct | 85.6% |
| 10K / 1 / L | Poly2 | 1.27748 | 6.1e-05 | 0.0134 | 0.3837 | 0.0000 | 12.0641 | 0.0336 | 12.4814 | 550 | 17–17 / 17 | — |
| 10K / 1 / L | J3 | 1.33135 | 4.8e-05 | 0.0132 | 0.4044 | 5.2828 | 29.4582 | 0.0918 | 29.9544 | 619 | 17–17 / 14 | — |
| 10K / 1 / L | Heat6 | 1.32722 | 6.7e-05 | 0.0139 | 0.3959 | 0.0000 | 17.3438 | 0.0436 | 17.7833 | 561 | 17–17 / 13 | — |
| 10K / 1 / L | HeatWide | 1.26610 | 6.9e-05 | 0.0145 | 0.3803 | 0.0000 | 58.4404 | 0.1873 | 59.0079 | 621 | 17–17 / 17 | — |
| 10K / 1 / L | M1 | 1.27345 | 4.2e-14 | 0.0135 | 0.0000 | 0.0000 | 14.2497 | 0.0295 | 14.2792 | 578 | direct | 85.7% |
| 10K / 1 / L | M2 | 1.26532 | 4.2e-15 | 0.0135 | 0.0000 | 0.0000 | 18.9902 | 0.0808 | 19.0711 | 559 | direct | 85.7% |
| 10K / 2 / L | Poly2 | 1.26743 | 9.2e-05 | 0.0138 | 0.3931 | 0.0000 | 12.0601 | 0.0331 | 12.4863 | 528 | 17–19 / 18 | — |
| 10K / 2 / L | J3 | 1.32702 | 6.2e-05 | 0.0134 | 0.3871 | 6.9632 | 26.2651 | 0.0751 | 26.7272 | 572 | 17–17 / 13 | — |
| 10K / 2 / L | Heat6 | 1.32069 | 8.2e-05 | 0.0134 | 0.3860 | 0.0000 | 16.7999 | 0.0368 | 17.2227 | 521 | 17–17 / 13 | — |
| 10K / 2 / L | HeatWide | 1.26134 | 8.1e-05 | 0.0136 | 0.3894 | 0.0000 | 58.7649 | 0.2174 | 59.3717 | 633 | 17–17 / 17 | — |
| 10K / 2 / L | M1 | 1.27348 | 2.8e-12 | 0.0139 | 0.0000 | 0.0000 | 12.5845 | 0.0285 | 12.6130 | 545 | direct | 85.5% |
| 10K / 2 / L | M2 | 1.26471 | 3.9e-15 | 0.0134 | 0.0000 | 0.0000 | 17.6888 | 0.0795 | 17.7683 | 546 | direct | 85.7% |
| 5K / 1 / regional | Poly2 | 1.27717 | 8.3e-05 | 0.0116 | 0.3933 | 0.0000 | 5.2212 | 0.0151 | 5.6296 | 487 | 17–17 / 17 | — |
| 5K / 1 / regional | HeatWide | 1.26933 | 9.9e-05 | 0.0085 | 0.3955 | 0.0000 | 22.5331 | 0.0986 | 23.0273 | 544 | 17–17 / 16 | — |
| 5K / 1 / regional | M1 | 1.27531 | 1.8e-14 | 0.0088 | 0.0000 | 0.0000 | 6.4284 | 0.0134 | 6.4418 | 482 | direct | 85.7% |
| 5K / 1 / regional | M2 | 1.26988 | 3.9e-15 | 0.0086 | 0.0000 | 0.0000 | 6.7135 | 0.0298 | 6.7433 | 547 | direct | 85.6% |
