# Representation dependence of degree-two graph random features

[Protocol](GRF_REPRESENTATION_PROTOCOL.md) · [Task A moments](theory/task_a/DERIVATIONS.md) · [Previous LargeST mechanism audit](LARGEST_MECHANISM.md)

## Outcome

On the LargeST development splits, changing the sampling operator from L to I−L removed most of the observed covariance approximation error at fixed fitted parameters. In the coordinate-matched learning diagnostic, shifted GRF came within **0.41% RMSE** of Poly2 on both masks. Poly2 remained faster. The measured shifted-GRF standalone time was **2.51×** Poly2 on the January random split and **1.42×** on the January regional split. The evidence supports a scoped deterministic runtime advantage under these budgets. It substantially weakens the historical predictive advantage against the Laplacian-sampled baseline.

## Derivation

Use a length-two capped walk with survival probability q in (0,1), uniform over the nonzero stored slots of a row of M. Let X₁ and X₂ be its length-one and length-two weighted deposits at their respective endpoints, zero if terminated. If row i has mᵢ slots, selecting a transition i→j with survival has probability q/mᵢ and multiplies the load by mᵢMᵢⱼ/q. Therefore E[X₁] is row i of M and E[X₂] is row i of M². Length zero is deterministic and contributes no centered variance.

Squaring the load before averaging gives Hᵢⱼ=mᵢMᵢⱼ²/q. Summation over paths gives E‖X₁‖²=(H1)ᵢ and E‖X₂‖²=(H²1)ᵢ. The two deposits overlap only when the second transition stays at the endpoint of the first. Conditioning on that first step gives E⟨X₁,X₂⟩=(H diag M)ᵢ. Thus the trace of the single-walk covariance at i is

```text
V₁ᵢ  = (H1)ᵢ − ‖Mᵢ,:‖²
V₁₂ᵢ = (H diag M)ᵢ − ⟨Mᵢ,:, (M²)ᵢ,:⟩
V₂ᵢ  = (H²1)ᵢ − ‖(M²)ᵢ,:‖²
Dᵢ   = α₁² V₁ᵢ + 2 α₁α₂ V₁₂ᵢ + α₂² V₂ᵢ.
```

This is a direct derivation of the Task A second-moment result in the length-two case. It holds on weighted irregular graphs with the pinned proposal. The expected same-feature Gram bias at independent rows is diag(D)/W and is positive semidefinite. The off-diagonal bias vanishes under the ideal independent-row law. The full row covariance, rather than its trace alone, still determines the held-out feature variance in prediction.

### Unweighted d-regular graph

On a simple d-regular graph with d≥1, normalized adjacency A has d weights 1/d and no self-loop. Write τᵢ=(A³)ᵢᵢ and κᵢ=(A⁴)ᵢᵢ, which capture triangles and four-step closed walks. The row sum of H for A is 1/q and the mixed uncentered moment vanishes. For L=I−A there are d+1 slots including the unit diagonal. The row sum of H is t=(d+1)²/(dq) and the mixed uncentered moment is t. By symmetry, the centered moments subtract the corresponding diagonal of M², M³ and M⁴.

| Walk operator | V₁ᵢ | V₁₂ᵢ | V₂ᵢ |
|---|---:|---:|---:|
| A | 1/q − 1/d | −τᵢ | 1/q² − κᵢ |
| L | t − 1 − 1/d | t − 1 − 3/d + τᵢ | t² − 1 − 6/d + 4τᵢ − κᵢ |

The coefficients in the table are c=(b₀+b₁+b₂, −b₁−2b₂, b₂) for A and b for L. For fixed coefficients and q, |τᵢ| and κᵢ are bounded by 1/d, since ‖A‖₂≤1 and (A²)ᵢᵢ=1/d. As d increases, the L row variance grows as Θ(d²) for b₂≠0, or Θ(d) for b₂=0 and b₁≠0. The A variance is bounded, with limit c₁²/q+c₂²/q². A constant root has zero variance on either graph. This comparison is about the ideal row trace of the stated finite walk estimator, with coefficients held fixed. It assumes simple regular inputs and uniform slot sampling. Weighted irregular rows can have very different squared weights even at identical degree. Their calculation uses the full H operator above.

For an isolated sensor the released LargeST L has a zero row and the literal shift has Aᵢᵢ=1. Both exact roots equal b₀eᵢ. The pinned L sampler returns the deterministic root there. With A, the two stochastic deposits stay at the isolated vertex. At q=1/2 the trace adds c₁²+2c₁c₂+3c₂², divided by W in the expected Gram. No off-diagonal link is created. The comparison retains this isolated-row penalty and reports it separately.

## Related work and interpretation

Adjacency-based GRF formulations precede this study. Choromanski uses adjacency walk features for regularized Laplacian kernels. Reid et al. generalize the modulation series on a weighted adjacency, and Zhang et al. describe the adjacency-based sparse GP construction and explicitly note the same-feature diagonal bias. The latter's concentration bound already depends on a degree-weighted transition-load bound, which can grow when a unit diagonal is sampled uniformly over many slots. Substituting I−L is an algebraic change of coordinates rather than a new kernel. The contribution to assess here is the measured scale of this choice for the pinned implementation and learned degree-two roots. [Choromanski, ICML 2023](https://proceedings.mlr.press/v202/choromanski23a.html) · [Reid et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7ae9589ff1a691d09ef0528e4e309b2f-Abstract-Conference.html) · [Zhang et al., ICLR 2026](https://openreview.net/pdf?id=89SQfLguNn)

Antithetic termination, repelling directions and optimal-transport walk-length coupling change the joint sampling law and can reduce variance. The comparison here changes the input operator and modulation while keeping the same proposal design, independent-pseudorandom bank construction and walk count. Those established variance-reduction methods could be combined with a shift, but this study does not measure them or establish theoretical priority for operator-dependent variance. [Antithetic walks, NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/2f9b3ee2bcea04b327c09d7e3145bd1e-Abstract-Conference.html) · [Repelling Random Walks, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/75c2ec5f98d7b2f50ad68033d2c07086-Paper-Conference.pdf) · [Variance-Reducing Couplings, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3764a9c8abc84c7482f778fefc24f10b-Abstract-Conference.html)

## Fixed-coordinate LargeST comparison

**The Laplacian representation accounts for most of the observed Gram error in this controlled comparison.** With the fitted Poly2 roots and noises held fixed, the shifted-to-Laplacian median relative Gram-error ratio was 0.00135 on random masks and 0.000491 on regional masks. Those are roughly 740-fold and 2,040-fold reductions. All 36 paired realized Gram errors fell, including the J3-fitted roots. The largest shifted prediction deviation from exact-polynomial RMSE at Poly2's coordinates was 0.80 flow units on random masks and 1.58 on regional masks. Every one of the 18 corresponding Laplacian-walk scores was worse than its shifted counterpart. The shifts did not remove all approximation error. For example, the January regional Poly2 root still had median relative Gram error 0.546 at 128 walks.

The ideal mean bias and realized diagonal errors both shrank markedly. January random Poly2's ideal shift fell from 20.41 to 0.03366 in standardized variance units, while January regional fell from 454.3 to 0.6984. At the 73 isolated sensors, L has exactly zero row-sampling bias. For the shifted operator at Poly2 endpoints, the corresponding isolated bias ranged from 0.00494 to 0.02310 at 1,024 walks, and 0.0753 to 0.3239 at 128 walks. The exact root equality was checked over every graph row using sparse products and also verified by enumerating the small regular, weighted and isolated examples. The six regenerated L banks agreed entrywise with the archived official banks. The largest guarded fixed-parameter relative solve residual was 9.96e-5.

The shift is one controlled change to the input of the same sampler. It removes the costly unit self-loop at every nonisolated sensor and changes the modulation to the algebraically equivalent coefficients. Other properties of a finite feature Gram can still differ, including off-diagonal noise. The observed comparison isolates this representation choice at the tested fixed roots. It does not identify the separate contributions of degree, weights and cap length in an arbitrary graph.

## Cost at fixed parameters

Bank construction cost stayed similar for both representations. At W=1024, median sampling took 5.01 seconds for L and 5.09 seconds for A. Their three stored feature matrices had 719,071 and 714,340 nonzeros respectively. At W=128 the bank times were 0.99 and 1.01 seconds and the nonzero counts were 396,464 and 391,849. Median cold sparse mean time fell from 427 to 286 ms on the random masks and from 371 to 142 ms on the regional masks, with scores and numerical residuals audited separately under the sparse guard. The rerun moved the timing outside guard instrumentation and reproduced every paired statistical and numerical record exactly. This fixed-parameter result does not imply a faster fitted training path.

## Coordinate-matched learning interpretation

The preregistered gate triggered on both masks. Each arm used the same observation-noise transform, scale and shape coordinates, physical initial root, trace seed and 100-update sparse AdamW schedule. The exact chart reproduction matched the archived Poly2 endpoints. Exact-reference RMSE on the January random split was 136.409 for Poly2, 153.078 for matched L features and 136.960 for matched A features. On the regional split it was 232.221, 237.469 and 233.030. The exact-root predictions at the A fits were 136.657 and 232.712, close to the original Poly2 scores. The remaining difference contains both finite-bank error and the change in fitted parameters.

The shifted arm's standalone times were 72.35 and 40.90 seconds, compared with 28.86 and 28.85 for Poly2. Omitting bank construction gives ratios of 2.34 and 1.38. In this pilot, the shifted arm improved accuracy greatly while its end-to-end learning time was slightly higher than the matched Laplacian arm on both masks. Comparing fixed-parameter solves alone would miss this outcome. The January random shifted fit used 25 CG iterations for the cold mean, compared with 14 for the matched Laplacian fit. The stochastic gradient discrepancy at the shifted random endpoint was comparable to its exact gradient norm. Neither the finite time budget nor the fitted NLLs establish that these endpoints are converged.

These are single-host timings and one training snapshot with one bank per mask. The evidence does not establish predictive equivalence, a universal variance reduction, or a scaling law. Smaller shifted walk counts, coupled proposals, and independent shifted-bank refits could change the cost comparison. The prior LargeST Matérn and IDW findings stand as separate negative results for Poly2. This diagnostic did not revisit those fits.

## Reproduction

Use the existing pinned CPU float64 traffic environment and the prepared LargeST files and PR #30 endpoint records and banks. Run from the repository root. The script checks fresh L banks against the archived records and stores both new sets of banks under ignored `results/grf_representation`. The frozen learning gate is read from the fixed-coordinate record. Run learning in fresh processes for timing.

```sh
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
py=results/traffic_env/bin/python
"$py" -B experiment_grf_representation.py fixed
for kind in random regional; do
  for arm in Poly2 L A; do
    "$py" -B experiment_grf_representation.py learn "$arm" "$kind"
  done
done
"$py" -B -m unittest discover -s tests -v
```

## Validation and local handoff

PR #30 was merged after the existing tests passed and the merged tree matched the tested tree. The final branch passed all nine tests in both environments, independent regular and irregular prefix enumeration, and the original Task A moment verification. The offline audit checked 36 fixed pairs and all six learned fits. The source experiment changes are confined to the new root script. Only the existing LargeST development snapshots were used.

The ignored archive `results/grf_representation/handoff.tar.gz` contains 23 checksummed measurement, table and log files. Its SHA-256 is `35e0512c33586742da65fbacc833d3fb266040b8f2a06a8ab0d2e70768cf9714`. Verify its extracted contents with `shasum -a 256 -c SHA256SUMS`.

## Fixed-coordinate results

Bias is the ideal mean diagonal shift in standardized units. The realized diagonal RMS and normalized Frobenius error summarize three banks by their median. L / A order applies where both operators appear in one column. RMSE entries list seeds 31, 32 and 33.

| Split | Endpoint | Exact RMSE | Bias L / A | Diagonal RMS L / A | Relative Gram error L / A | L bank RMSE | A bank RMSE |
|---|---|---|---|---|---|---|---|
| 1 random | Poly2 | 136.409 | 20.41 / 0.03366 | 123 / 0.1554 | 65.8 / 0.08746 | 174.643 / 169.962 / 180.477 | 136.703 / 136.935 / 136.996 |
| 1 random | J3 | 148.994 | 0.2017 / 0.007533 | 0.4 / 0.04531 | 0.5964 / 0.0695 | 152.978 / 152.547 / 152.495 | 149.235 / 149.116 / 149.085 |
| 2 random | Poly2 | 35.163 | 3.349 / 0.007839 | 16.62 / 0.05538 | 17.22 / 0.06255 | 38.509 / 37.911 / 38.801 | 35.153 / 35.223 / 35.202 |
| 2 random | J3 | 33.956 | 0.3198 / 0.01326 | 0.7255 / 0.07227 | 0.6105 / 0.06324 | 34.872 / 36.010 / 35.265 | 34.027 / 34.122 / 33.900 |
| 3 random | Poly2 | 122.318 | 25.77 / 0.04241 | 127.2 / 0.167 | 67.34 / 0.09365 | 162.669 / 171.349 / 160.885 | 123.118 / 122.672 / 123.088 |
| 3 random | J3 | 133.133 | 0.2409 / 0.01053 | 0.4852 / 0.05149 | 0.6191 / 0.06781 | 137.410 / 137.434 / 138.107 | 133.336 / 133.414 / 133.323 |
| 1 regional | Poly2 | 232.221 | 454.3 / 0.6984 | 1612 / 1.126 | 744.2 / 0.5456 | 237.664 / 237.038 / 240.974 | 232.984 / 233.798 / 233.522 |
| 1 regional | J3 | 237.408 | 0.07469 / 0.00228 | 0.1715 / 0.005593 | 6.818 / 0.2402 | 237.417 / 237.394 / 237.413 | 237.407 / 237.411 / 237.408 |
| 2 regional | Poly2 | 70.114 | 59.63 / 0.1221 | 171.8 / 0.3611 | 110.1 / 0.2401 | 70.418 / 70.485 / 70.499 | 70.178 / 70.176 / 70.136 |
| 2 regional | J3 | 70.399 | 0.177 / 0.007726 | 0.4043 / 0.02031 | 4.57 / 0.2352 | 70.406 / 70.414 / 70.408 | 70.400 / 70.400 / 70.398 |
| 3 regional | Poly2 | 185.237 | 170.6 / 0.3018 | 1443 / 0.6816 | 749.3 / 0.3651 | 187.734 / 194.391 / 188.055 | 185.251 / 185.509 / 185.744 |
| 3 regional | J3 | 187.811 | 0.03326 / 0.001221 | 0.09448 / 0.002544 | 8.417 / 0.2404 | 187.813 / 187.808 / 187.813 | 187.810 / 187.811 / 187.809 |

## Sparse fixed-coordinate costs

Bank time and feature storage are medians across the three seeds. Prediction time is the median across splits, endpoints and seeds of the median of three cold solves.

| Mask | Operator | Sampler s | Stored feature nonzeros | Cold mean ms |
|---|---|---|---|---|
| random | L | 5.008 | 719,071 | 426.73 |
| random | A | 5.092 | 714,340 | 286.36 |
| regional | L | 0.988 | 396,464 | 371.30 |
| regional | A | 1.006 | 391,849 | 142.38 |

## Coordinate-matched learning

All fits start at the same physical root and noise. A finite-kernel RMSE uses exact conditioning on the fitted finite covariance. The transported RMSE applies its fitted parameters to the exact polynomial. Times are sparse measured seconds.

| Mask | Arm | Walks | Finite RMSE | Transported RMSE | Exact finite NLL | Train | Predict | Standalone | Amortized |
|---|---|---|---|---|---|---|---|---|---|
| random | Poly2 | 0 | 136.4090 | 136.4090 | 1.313751 | 28.72 | 0.1430 | 28.86 | 28.86 |
| random | L | 1024 | 153.0784 | 148.7520 | 1.381060 | 61.76 | 0.2288 | 66.63 | 61.99 |
| random | A | 1024 | 136.9595 | 136.6575 | 1.318567 | 67.06 | 0.3368 | 72.35 | 67.40 |
| regional | Poly2 | 0 | 232.2208 | 232.2208 | 1.319149 | 28.71 | 0.1351 | 28.85 | 28.85 |
| regional | L | 128 | 237.4688 | 237.4769 | 1.418251 | 38.60 | 0.1160 | 39.70 | 38.72 |
| regional | A | 128 | 233.0303 | 232.7123 | 1.351191 | 39.73 | 0.1794 | 40.90 | 39.92 |

## Numerical audit of learning endpoints

NLL and gradient errors compare 32/16 to exact observed-block references. Prediction mean error is in standardized units.

| Mask | Arm | State | SLQ − exact NLL | Exact gradient norm | Gradient error norm | Residual | Max mean error |
|---|---|---|---|---|---|---|---|
| random | Poly2 | initial | -0.00032 | 0.43377 | 0.00297 | 4.90e-06 | 2.66e-06 |
| random | Poly2 | finite | -0.00494 | 0.26887 | 0.01946 | 7.32e-05 | 3.67e-04 |
| random | L | initial | +0.00224 | 0.19991 | 0.00986 | 9.07e-05 | 1.24e-04 |
| random | L | finite | +0.00120 | 0.13195 | 0.01599 | 5.43e-05 | 6.03e-05 |
| random | A | initial | -0.00047 | 0.43211 | 0.00244 | 4.45e-06 | 2.12e-06 |
| random | A | finite | -0.00572 | 0.01785 | 0.01980 | 9.85e-05 | 3.15e-04 |
| regional | Poly2 | initial | -0.00056 | 0.42853 | 0.00219 | 5.44e-06 | 8.26e-07 |
| regional | Poly2 | finite | -0.00673 | 0.08595 | 0.03578 | 6.55e-05 | 7.10e-05 |
| regional | L | initial | +0.01030 | 0.57628 | 0.07354 | 7.03e-05 | 1.51e-05 |
| regional | L | finite | -0.00005 | 0.02898 | 0.02177 | 2.07e-06 | 7.94e-08 |
| regional | A | initial | -0.00037 | 0.40689 | 0.00259 | 3.08e-06 | 4.66e-07 |
| regional | A | finite | -0.00422 | 0.13470 | 0.01287 | 9.75e-05 | 9.45e-05 |
