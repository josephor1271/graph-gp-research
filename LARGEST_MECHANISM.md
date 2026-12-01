# What separates Poly2 and J3 on LargeST?

[Protocol](LARGEST_MECHANISM_PROTOCOL.md) · [Original LargeST pilot](LARGEST_PILOT.md) · [Consolidated research status](RESEARCH_STATUS.md)

## Endpoint evidence

**The fixed-parameter walk approximation materially changes predictions.** Exact Cholesky reduced the PR #29 endpoint audit to two measured differences. Removing the iterative solve changed each saved RMSE by at most 0.00045 flow units. Replacing exact features at Poly2's fitted parameters with any one of three independent-seed walk banks made RMSE worse on all six splits. For the January random split, exact Poly2 scored 136.409, the ideal expected Gram scored 164.448, and the three realized banks scored 169.962–180.477. J3's fitted coordinates on the same split gave 148.994 with exact features and 152.495–152.978 across the same banks.

The original likelihood estimator's absolute discrepancy was at most 0.00674 per standardized observation. The held-out mean discrepancy was at most 0.000643 standardized units. Raw gradient discrepancies were sometimes comparable to the size of J3's exact gradient, so numerical error in *learning* could matter even though the endpoint prediction solver discrepancy was small. The exact gradients and continuation measure observed-block stationarity and improvement. They do not measure the distance to a global optimum. The fit coordinates and optimizer histories differ between the two arms.

All three random splits illustrate why the finite-walk and parameter effects must be compared jointly. At the Poly2 parameters, the sampled training solve with exact test features already worsened the score. Using the sampled test row as well worsened it further for all nine realized random bank comparisons. At the J3 parameters, walk sensitivity was smaller. In the January random split, changing features first added 11,893 squared-flow units and then changing to J3's fitted parameters recovered 7,098. Changing parameters first added 3,592, after which substituting the official bank added 1,203. Both paths give the same total increase of 4,795. Across the overnight random banks, merely changing the bank with J3's fitted parameters flipped its ranking against exact Poly2. The contrast bundles fitted root and observation noise, so the interaction cannot be attributed to one specific optimizer coordinate or to the diagonal correction alone.

## What the extra updates changed

Both models reached lower exact NLLs after the bounded continuation. The largest improvement was 0.003125 per observation for regional Poly2. The January random RMSE gap narrowed from 16.57 to 15.60, while the regional gap widened slightly from 5.20 to 5.28. The random Poly2 likelihood improved while RMSE rose from 136.409 to 137.065. The raw gradient norms were nonmonotone in both Poly2 runs. A small restart and lower learning rate therefore leave the original predictive contrast in place on these two splits, while demonstrating remaining optimization sensitivity. This check uses the archived bank, one optimizer restart and the original coordinates of each implementation. It leaves open what coordinate-matched optimization, a different objective or retraining on other banks would do.

## Task A and covariance expressivity

The deterministic feature root is F = b₀I + b₁L + b₂L². The Poly2 chart sets b = √s (1, a₁−4a₂, 2a₂). For b₀ ≠ 0 the inverse uses s = b₀², a₂ = b₂/(2b₀) and a₁ = (b₁+2b₂)/b₀. A global sign flip leaves K = FFᵀ unchanged. Every fitted J3 endpoint here has b₀ > 0. The two fitted roots therefore lie in the same deterministic degree-two family. A root with b₀ = 0 and other coefficients nonzero sits outside the finite Poly2 chart and can occur as a limit. The realized sampled Gram generally differs from any stationary polynomial in L because the drawn rows vary by vertex. Its support still obeys the four-hop radius. This finite-bank expressivity can alter fitted covariance shapes, but the paired results provide no evidence that it produces a systematic predictive advantage.

Under Task A's ideal independent-row walk law, use Z for the sampled training rows and F for the deterministic features. The expected observed covariance is K + diag(D)/W, where Dᵢ is the trace of the single-walk row covariance. Its held-out cross block is the exact cross block. The exact-test-feature comparison instead uses ZZᵀ for training and F_test Zᵀ for the cross block. Conditional on the trained rows and fixed parameters, that predictor is the mean over fresh held-out walks. The held-out sampling variance involves the full single-walk covariance Cᵢ contracted against the solved feature weights. It cannot be recovered from Dᵢ alone. In this real-data audit the expected Gram, exact-test predictor, and realized predictions are counterfactual scores on fixed labels. Their differences are not estimates of teacher Bayes excess risk or a population average over fitted banks. [Task A derivation](theory/task_a/PREDICTIVE_RISK.md) · [Predictive-risk review](theory/task_a/PREDICTIVE_RISK_REVIEW.md)

The ideal mean diagonal shift at the Poly2 parameters was 6.95–1,529 times the fitted observation noise across these splits. At the trained J3 parameters it was 0.035–2.79 times noise. The sampler chooses uniformly among stored Laplacian slots, including the unit diagonal at nonisolated nodes. A high-degree row makes a self-transition less probable and increases its importance weight. The squared-weight operator in the moment calculation multiplies Lᵢⱼ² by twice the number of slots in row i. In the January random Poly2 case, the median shift was 0.987 at ≤10 slots and 53.1 at ≥50 slots. Slot-count and shift Spearman correlation ranged from 0.99965 to 0.99977 across the 12 endpoints. Independent enumeration at isolated, middle and high-slot training vertices agreed with the moment calculation. These numbers characterize this graph, sampler, and root range. Budget and mask both change between the random and regional cases.

## Matérn, sparsity, and runtime

Poly2's recurrence uses the sparse full graph for each action, so the extra nonzeros of the real graph increase work even though there are only 512 observations. LargeST averages 28.32 off-diagonal neighbors (median 26, 90th percentile 51, max 94). A representative 10K road replicate averages 4.16 (median 4, 90th percentile 5, max 6). LargeST decomposes into 181 connected components, with the largest at 3,655 vertices. The connected synthetic road has one 10K component. Shift, squaring, and observation noise preserve component separation in the precision matrices, so elimination introduces no cross-component fill. Internal topology, ordering and numeric pivots still govern fill within a component.

| Graph and power | Posterior precision nonzeros | Posterior LU nonzeros |
|---|---:|---:|
| LargeST M1 | 252,118 | 471,558–471,568 |
| LargeST M2 | 577,324 | 1,070,221–1,158,458 |
| 10K confirmatory road M1 | 51,562–51,566 | 398,792–404,608 |
| 10K confirmatory road M2 | 135,590–135,606 | 1,382,248–1,435,898 |

At power one, LargeST had almost five times the input nonzeros but only about 1.17–1.18 times the stored LU nonzeros. At power two it had over four times the input nonzeros and fewer LU nonzeros. Higher degree, connected component size, ordering and fill affect each method differently. The existing measurements do not isolate a component effect on wall time, and estimation budgets and mask sizes differ across the datasets. On LargeST, both precision powers nevertheless beat Poly2 on every split in measured RMSE and total time, even though finite differences took roughly 86% of Matérn training. Geographic IDW also beat Poly2 in all six and led every regional split. This rules out using the J3 runtime result alone to justify a broader Poly2 campaign. [LargeST costs](LARGEST_PILOT.md) · [Confirmatory road costs](CONFIRMATORY_ROAD_RESULTS.md)

## Publication assessment

- **Established contribution.** A full-graph, matched-root empirical audit separates errors in an applied covariance, the prediction solve, and the choice of fitted parameters. It shows that a real-data runtime advantage against J3 can coexist with slower and less accurate predictions than stronger precision and geographic alternatives.
- **Supporting analysis.** Task A's signed-walk moment assembly and full held-out covariance contraction specialize established GRF and random-feature ideas. GRF and generalized GRF construction, same-Gram diagonal bias, random-feature conditional prediction, and walk couplings all have precedents. The project evidence supports the implementation-specific mechanism. It does not settle priority for the fourth-order assembly or a new general risk theorem. [Choromanski, ICML 2023](https://proceedings.mlr.press/v202/choromanski23a.html) · [Reid et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7ae9589ff1a691d09ef0528e4e309b2f-Abstract-Conference.html) · [Jacot et al., ICML 2020](https://proceedings.mlr.press/v119/jacot20a.html) · [Reid et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3764a9c8abc84c7482f778fefc24f10b-Abstract-Conference.html) · [Zhang et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4adebeea163491039fe24b7af30c981e-Abstract-Conference.html)
- **Potential theory headline.** Task B's design-uniform degree result for a cycle remains the clearest candidate. Its known Gaussian teacher, noise conditions and arithmetic comparison delimit the claim. Graph Matérn models are established prior work. The result needs priority review and an explicit account of how far it transfers beyond the theorem. [Task B review](theory/task_b/REVIEW.md) · [Graph Matérn GP, AISTATS 2021](https://proceedings.mlr.press/v130/borovitskiy21a.html)
- **Negative evidence and remaining gaps.** Carry forward the additive hybrid result, the limits of coverage-only selection, the unqualified full-station walk comparators, the strong long-range synthetic baselines, and the LargeST IDW and Matérn results. A generalizable methods claim needs fresh comparisons with a frozen margin, repeated masks and banks, matched initialization and parameter coordinates, stronger geographic and precision alternatives, and repeated runtimes that measure sensitivity to graph structure. Current data support a scoped mechanism finding and a conditional runtime comparison.

## Reproduction

Use the existing LargeST development outputs and pinned environment from [PR #29](LARGEST_PILOT.md), including `development.npz`, `laplacian.npz`, the PR #29 `SHA256SUMS`, the twelve saved endpoint JSON files, and the official banks for seeds 31 and 32. The mechanism script generates seed 33 only if absent. The saved observation matrices are noise-free. The likelihood audit adds the fitted observation-noise variance. Arrays, predicted-score records, and timing logs go under the ignored `results/largest_mechanism` directory.

```sh
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
py=results/traffic_env/bin/python
for index in 0 1 2; do
  for kind in random regional; do
    "$py" -B experiment_largest_mechanism.py endpoint "$index" "$kind"
  done
done
for kind in random regional; do
  "$py" -B experiment_largest_mechanism.py continue "$kind"
done
"$py" -B theory/task_a/verify_moments.py
"$py" -B theory/task_a/verify_risk.py
"$py" -B -m unittest discover -s tests -v
```

## Verification and local handoff

All 12 exact observed covariance blocks matched guarded sparse actions and had positive definite noisy systems. Both Task A verification programs passed, including 9,288 exact coordinate moment checks through fourth order. All nine tests passed in the traffic and project environments. The first continuation launch passed NumPy vertex IDs to the Torch training entry point and failed before an update. The corrected launch used Torch IDs and kept the frozen settings and original failure log. The archived PR #29 endpoints and production fitting code retain their original content.

The ignored `results/largest_mechanism/handoff.tar.gz` contains 34 checksummed files including the twelve covariance blocks, the numerical and paired score records, and the logs and audit scripts. SHA-256 is `d9f082dc6923758a5e5e677dc8368a1ee42cb5fe51a0f8943f4285aa5075952b`. Verify the extracted files with `shasum -a 256 -c SHA256SUMS`. The audit accessed only the three prepared LargeST development snapshots and used historical compute records for the graph comparison.

## Exact endpoint audit

NLL is per standardized observation. Gradients use each implementation’s fitted raw coordinates. Norms can be compared across updates within one arm. The NLL and gradient errors compare the replayed 32/16 estimate to the dense reference. Maximum mean error is in standardized units.

| Split | Endpoint | Exact NLL | SLQ − exact NLL | Exact gradient norm | Gradient error norm | Max mean error | Exact − saved RMSE |
|---|---|---|---|---|---|---|---|
| 1 random | Poly2 | 1.313751 | -0.004942 | 0.268873 | 0.019464 | 3.67e-04 | +0.000001 |
| 1 random | J3 | 1.381039 | 0.001247 | 0.029572 | 0.021544 | 6.07e-05 | +0.000010 |
| 1 regional | Poly2 | 1.319149 | -0.006732 | 0.085954 | 0.035782 | 7.10e-05 | +0.000139 |
| 1 regional | J3 | 1.417948 | 0.001075 | 0.006037 | 0.012913 | 1.86e-07 | -0.000000 |
| 2 random | Poly2 | 1.404578 | 0.000759 | 0.027259 | 0.011303 | 1.84e-04 | -0.000012 |
| 2 random | J3 | 1.269613 | 0.003144 | 0.039008 | 0.019920 | 1.57e-04 | -0.000036 |
| 2 regional | Poly2 | 1.384653 | -0.002681 | 0.047721 | 0.001176 | 5.16e-05 | +0.000003 |
| 2 regional | J3 | 1.412145 | 0.000322 | 0.070214 | 0.011081 | 9.83e-07 | +0.000000 |
| 3 random | Poly2 | 1.310199 | -0.004580 | 0.158517 | 0.009350 | 6.42e-04 | +0.000442 |
| 3 random | J3 | 1.379223 | 0.001428 | 0.009498 | 0.011269 | 9.21e-05 | -0.000114 |
| 3 regional | Poly2 | 1.310010 | 0.002598 | 0.073883 | 0.030408 | 3.34e-05 | -0.000135 |
| 3 regional | J3 | 1.418378 | 0.000353 | 0.025264 | 0.027239 | 1.56e-08 | -0.000000 |

## Fixed-coordinate predictions

Flow RMSE is in original units. Noise and ratio are in standardized units. Values within each bank column are in seed order 31, 32, 33. All predictors in one row use the same physical parameters.

| Split | Endpoint parameters | Root b | Noise variance | Mean D/W over noise | Exact | Expected Gram | Exact-test RMSE | Full GRF RMSE |
|---|---|---|---|---|---|---|---|---|
| 1 random | Poly2 | 3.7332, -5.4337, 1.9790 | 0.2585 | 78.9 | 136.409 | 164.448 | 158.738 / 159.542 / 158.802 | 174.643 / 169.962 / 180.477 |
| 1 random | J3 | 2.0343, -1.8128, 0.0489 | 0.4702 | 0.429 | 148.994 | 152.580 | 152.234 / 152.383 / 151.964 | 152.978 / 152.547 / 152.495 |
| 1 regional | Poly2 | 3.7925, -7.6368, 3.4724 | 0.2972 | 1.53e+03 | 232.221 | 237.424 | 236.960 / 236.704 / 237.001 | 237.664 / 237.038 / 240.974 |
| 1 regional | J3 | 0.2649, -0.3754, 0.0209 | 0.9208 | 0.0811 | 237.408 | 237.411 | 237.404 / 237.403 / 237.422 | 237.417 / 237.394 / 237.413 |
| 2 random | Poly2 | 2.4515, -2.7443, 0.7967 | 0.4820 | 6.95 | 35.163 | 37.767 | 36.605 / 37.012 / 36.346 | 38.509 / 37.911 / 38.801 |
| 2 random | J3 | 2.6183, -2.1629, -0.0618 | 0.1146 | 2.79 | 33.956 | 34.842 | 34.636 / 35.632 / 35.018 | 34.872 / 36.010 / 35.265 |
| 2 regional | Poly2 | 3.0080, -3.8014, 1.2340 | 0.4089 | 146 | 70.114 | 70.416 | 70.390 / 70.360 / 70.396 | 70.418 / 70.485 / 70.499 |
| 2 regional | J3 | 0.6732, -0.6113, -0.0039 | 0.7845 | 0.226 | 70.399 | 70.404 | 70.409 / 70.408 / 70.408 | 70.406 / 70.414 / 70.408 |
| 3 random | Poly2 | 3.7788, -5.9130, 2.3080 | 0.2884 | 89.4 | 122.318 | 151.068 | 146.301 / 147.301 / 146.010 | 162.669 / 171.349 / 160.885 |
| 3 random | J3 | 2.2106, -1.9516, -0.0403 | 0.4005 | 0.602 | 133.133 | 137.702 | 136.675 / 137.002 / 137.085 | 137.410 / 137.434 / 138.107 |
| 3 regional | Poly2 | 3.6756, -5.5917, 2.1763 | 0.3044 | 561 | 185.237 | 187.800 | 187.449 / 187.468 / 187.706 | 187.734 / 194.391 / 188.055 |
| 3 regional | J3 | 0.2054, -0.2656, 0.0105 | 0.9608 | 0.0346 | 187.811 | 187.811 | 187.809 / 187.809 / 187.813 | 187.813 / 187.808 / 187.813 |

## Two paths through the bank-31 MSE contrast

Positive values increase squared error. The total changes from exact at Poly2 parameters to sampled at J3 parameters. The interaction is the change in the sampling effect between the two parameter vectors.

| Split | Change parameters first | Then change features | Change features first | Then change parameters | Total | Interaction |
|---|---|---|---|---|---|---|
| 1 random | +3591.66 | +1203.34 | +11892.91 | -7097.92 | +4795.00 | -10689.58 |
| 1 regional | +2436.21 | +4.08 | +2557.66 | -117.36 | +2440.30 | -2553.57 |
| 2 random | -83.44 | +63.10 | +246.49 | -266.83 | -20.34 | -183.39 |
| 2 regional | +40.12 | +0.98 | +42.79 | -1.69 | +41.10 | -41.81 |
| 3 random | +2762.61 | +1157.23 | +11499.65 | -7579.81 | +3919.84 | -10342.42 |
| 3 regional | +960.30 | +0.64 | +931.32 | +29.63 | +960.95 | -930.67 |

## Bounded continuation

Entries show steps 0 → 50 → 100. The optimizer restarts at step 0 using the published weights. NLL and test RMSE use the exact covariance of the model at each checkpoint. Steps 1–100 use sparse CG and SLQ. Sparse seconds exclude all reference work.

| Split | Arm | Exact NLL | Exact raw gradient norm | Exact RMSE | Sparse training s |
|---|---|---|---|---|---|
| 1 random | Poly2 | 1.313751 → 1.312192 → 1.311828 | 0.2689 → 0.0620 → 0.2232 | 136.409 → 136.806 → 137.065 | 35.62 |
| 1 random | J3 | 1.381039 → 1.380951 → 1.380927 | 0.0296 → 0.0203 → 0.0066 | 152.978 → 152.849 → 152.664 | 59.82 |
| 1 regional | Poly2 | 1.319149 → 1.317562 → 1.316024 | 0.0860 → 0.1751 → 0.0836 | 232.221 → 232.196 → 232.145 | 35.10 |
| 1 regional | J3 | 1.417948 → 1.417975 → 1.417941 | 0.0060 → 0.0172 → 0.0032 | 237.417 → 237.412 → 237.422 | 36.11 |
