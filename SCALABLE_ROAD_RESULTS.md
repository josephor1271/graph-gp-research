# Learned polynomial and sparse-precision GPs on paired road graphs

**Recommendation.** A targeted replication of Poly2 at 5K–10K is justified. A broad 50K campaign would be premature. Compare independent graph/field replicates with the wider heat and both precision baselines before investing in higher degree. The reason is visible in paired outcomes:

- On H, Poly2 took 5.2 and 11.8 seconds. Its RMSE was within 0.00036 of the best of all eight methods at each size. The run measures a cost advantage at close observed scores. Formal equivalence would require a prespecified margin and independent replications.
- On M at 5K, J3 improved RMSE on Poly2 by 0.00065 at 14.8 versus 5.2 seconds standalone. At 10K, Poly2 had the lowest RMSE (0.62299) and took 11.6 seconds. These two outcomes illustrate the dependence on the sampled field and graph.
- On L, widening the heat range changed the comparison. Heat6 scored 0.42058 and 0.41469 at 5K and 10K. Heat32 scored 0.39193 and 0.39088. At 10K, Matérn-1 improved on Poly2 in both RMSE (0.39443 versus 0.39697) and standalone time (15.8 versus 18.8 seconds). Matérn-2 reached 0.39158 in 18.9 seconds, close to wider heat's 0.39088 in 102.1 seconds. Poly4 reached 0.39072 at 10K in 109.8 seconds, slightly improving on both wider heat and Matérn-2. At 5K, Matérn-2 beat Poly4 on both axes (0.39421 in 5.9 seconds versus 0.39446 in 49.4 seconds). The teacher is itself a long-time heat process.
- The same-budget comparisons are Poly2/Heat6/J3 and the newly qualified Heat32 at 32/16, and Poly4/J5 at 128/24. Probe and recurrence costs differ per update. Matérn uses exact sparse likelihood and a native bounded optimizer. Its results measure the implemented alternative, including finite-difference gradient costs. Several H fits reached the noise lower bound, and the 5K M power-one fit reached the shift upper bound. Optimizer convergence is conditional on these frozen bounds.

The comparison covers one replicate at each size, one random observation design, one GRF bank per size and degree, and one timing per fit. Six paired cells are dependent through shared graphs, signals, noise or masks. Timing order, machine load and differences between archived and fresh runs can affect ratios. The relative cost of direct precision depends on sparse factor fill. The results support a teacher-specific accuracy–runtime tradeoff for Poly2.

## Paired held-out results

Each cell gives original-scale RMSE / standalone seconds. Each row uses one shared graph, field and split.

| Size and teacher | Poly2 | Poly4 | J3 | J5 | Heat6 | Heat32 | M1 | M2 |
|---|---|---|---|---|---|---|---|---|
| 5K H | 0.61507 / 5.2 | 0.61672 / 104.9 | 0.61510 / 14.8 | 0.61584 / 225.3 | 0.61489 / 7.4 | 0.61486 / 32.6 | 0.61540 / 5.9 | 0.61496 / 12.1 |
| 5K M | 0.64846 / 5.2 | 0.65089 / 78.2 | 0.64781 / 14.8 | 0.64997 / 224.1 | 0.65124 / 7.0 | 0.65097 / 33.0 | 0.65098 / 4.9 | 0.65098 / 7.6 |
| 5K L | 0.39699 / 5.0 | 0.39446 / 49.4 | 0.41775 / 14.4 | 0.41210 / 131.4 | 0.42058 / 6.7 | 0.39193 / 32.7 | 0.39916 / 4.4 | 0.39421 / 5.9 |
| 10K H | 0.61586 / 11.8 | 0.61606 / 113.4 | 0.61668 / 31.2 | 0.61623 / 269.6 | 0.61569 / 16.6 | 0.61570 / 85.6 | 0.61587 / 18.5 | 0.61551 / 41.9 |
| 10K M | 0.62299 / 11.6 | 0.62444 / 115.0 | 0.62429 / 31.6 | 0.62365 / 269.4 | 0.62487 / 16.6 | 0.62472 / 94.5 | 0.62440 / 28.7 | 0.62437 / 26.0 |
| 10K L | 0.39697 / 18.8 | 0.39072 / 109.8 | 0.41383 / 37.2 | 0.40847 / 266.7 | 0.41469 / 23.0 | 0.39088 / 102.1 | 0.39443 / 15.8 | 0.39158 / 18.9 |


## Implementation and data provenance

The starting tree is main at `5a2b090`. PR #26 was stacked on #25. The combined tree passed all nine repository tests before the two merge commits, and the merged tree matched the tested tree. The road comparison uses the synthetic weighted normalized graph from PR #17. The USHCN and theory code is outside its execution path. [#25](https://github.com/josephor1271/graph-gp-research/pull/25) · [#26](https://github.com/josephor1271/graph-gp-research/pull/26) · [Frozen protocol](SCALABLE_ROAD_PROTOCOL.md)

| Component | Implementation in this comparison |
|---|---|
| Data and scoring | `experiment_grf_large_synthetic.graph_data` and `experiment_learned_kernel_scaling.inputs` generate H/M, the quarter splits, the weighted symmetric normalized Laplacian and train-only normalization. `experiment_scalable_road` adds the L field using SciPy's exponential action on the original saved vector. RMSE is against noisy held-out observations in the original units. |
| Historical model and learning | `experiment_learned_polynomial_traffic.model_for`, the original ExactGP, learned squared root in `learned_polynomial.py`, sparse operator in `graph_gp.py`, `experiment_speed_accuracy.controls`, and `experiment_learned_kernel_numerical_learning.inference`. New fits follow PR #17's optimizer loop, seed and mean-only prediction conventions. |
| Higher degree and walks | Exact PR #22 driver bytes from commit `ad9f8c7` supply `model4` and `walks`. The degree-four polynomial comes from `experiment_spectral_expressivity.Poly4`. J3 and J5 use the official sparse GRF sampler, CSR feature actions and native modulation coordinates. Pinned core `268fff9`, experiments `274b7ee`. No copy of the PR #22 implementation is tracked on this branch. |
| Fixed and fitted solves | Counts follow PR #23's batched CG instrumentation: count matrix-product calls inside one CG solve and subtract its initial residual product. One block iteration advances multiple right-hand sides. `experiment_poly_posterior.sparse` enforces the original guarded smoke check. |
| Wider heat | The existing coefficient quadrature, sparse three-term Chebyshev recurrence, ScaleKernel and likelihood are reused. Only the degree and time constraint change. The initial physical time and signal and noise scales match Heat6. |
| Integer Matérn | The existing SciPy dependency supplies sparse CSC SuperLU. For prior precision Q and training selector S, factor the shifted Laplacian and posterior precision P = Q + SᵀS/ν. The observed covariance log determinant is m log ν + log det P − log det Q. Evaluate the quadratic at the posterior mean; prediction needs only P. For power two the prior determinant uses twice the log determinant of the shift. Factors and right-hand sides remain sparse or vector-sized as appropriate. |

The tested Matérn parameterization absorbs the graph Matérn normalization constant into the fitted positive scale. Integer powers permit exact sparse precision inference. Factor fill depends on the graph and ordering. Centered differences cost six extra exact likelihood evaluations per gradient. These choices affect where precision appears on the cost frontier. [Graph Matérn construction](https://proceedings.mlr.press/v130/borovitskiy21a.html) · [Latent Gaussian precision methods](https://doi.org/10.1111/j.1467-9868.2008.00700.x) · [SciPy sparse LU](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html)

### Historical continuity

All 21 PR #17 source hashes and all 27 PR #22 source hashes matched, including the pinned higher-degree driver. The three additional entries in #22's freeze identify its original order, environment and prior manifest. The #17 graph/targets/split fingerprint matched on the 5K replay. The following predictions matched every archived mean element exactly before the extension ran.

| 5K H checkpoint | Archived and replayed RMSE | Relative residual |
|---|---:|---:|
| Poly2 | 0.615071591 | 8.95e-6 |
| Poly4 | 0.616724803 | 6.01e-6 |
| Official J5 W4096 | 0.615839106 | 5.34e-6 |

### Qualification

Degree 32 on [0,12] had maximum absolute heat-response error 2.89e-15 and time-derivative error 2.45e-15 on the 129 × 2,049 grid. Its smallest sampled response was 3.77526e-11. In exact arithmetic the absolute Chebyshev tail is bounded by 2.366e-16 using the modified-Bessel series and a geometric majorant from order 33. Aliasing in the 128-node cosine transform contributes at most the same tail to the retained low orders. Twice the bound is below exp(−24). The sampled float64 check covers rounding on the tested implementation. No eigenvalue clipping was used.

On the 36-node development graph, the largest wide-heat discrepancies versus the matrix exponential were 1.25e-14 for per-observation NLL, 1.23e-14 for means and 1.87e-14 for gradients. For both precision powers and both states, dense covariance Cholesky and autograd gave maximum discrepancies of 4.45e-16, 2.89e-15 and 4.03e-11 respectively. On the 1K graph, Heat32 passed the historical two-state and three-seed fixed-kernel gates at 32/16. Worst NLL error was 0.00832 per observation, normalized mean error 0.000205 and solve residual 0.0000934. The sparse initial objective, backward and prediction smoke check passed. These checks qualify numerical inference at the tested states. Optimization error after 100 updates remains unmeasured.

Shared graph preparation on a separate replay took 2.3 ms at 5K and 3.0 ms at 10K. The full H/M input regeneration and archive verification took 8.2 and 9.1 ms, plus 1.5 and 2.3 ms for the long-range field. These shared costs are excluded from method totals. Each bank's measured generation time is charged in full in standalone comparisons, including on reuse. The new 10K J5 bank took 33.2 seconds. Its largest child process reached 173.8 MiB. Concurrent group memory is unavailable. Peak measured parent-process RSS across all cases was 769.0 MiB.

## Reproduction

Use the repository's pinned traffic environment and upstream checkouts. Set `ROAD_ARCHIVE` to the historical results directory containing `learned_kernel_scaling_final` and `higher_degree_scaling`. Restore the original per-case JSON/checkpoints, walk banks, manifests and environment files for the historical controls. `results/scalable_road` is an ignored output directory. The experiment driver reads the historical artifacts and writes new measurements there.

```sh
git fetch origin pull/22/head
OUT=results/scalable_road
PY=results/traffic_env/bin/python
mkdir -p "$OUT"
git show ad9f8c7270e4b48d1ee837e039c634b64d1c4e39:experiment_higher_degree_scaling.py > "$OUT/experiment_higher_degree_scaling.py"
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
"$PY" -B experiment_scalable_road_replay.py
"$PY" -B experiment_scalable_road_checks.py
for n in 5000 10000; do
  for g in H M L; do
    for a in Poly2 J3 Heat6 M1 M2 Heat32 Poly4 J5; do
      "$PY" -B experiment_scalable_road.py "$n" "$g" "$a" || exit 1
    done
  done
done
"$PY" -B -m unittest discover -s tests -v
```

The raw per-case JSON contains fitted coordinates, data fingerprints, scaled scores, timings and CG iteration lists. Training source distinguishes fresh optimization from historical checkpoint replay. Raw arrays, bank files and logs stay under ignored results directories.

The ignored handoff archive is `results/scalable_road/handoff.tar.gz` (SHA-256 `c983e17bf53bdf7c0fa8d632c43b3110ba7b71487c3103ed5518dff1e7096f3b`). It includes the historical files consumed by this run, raw measurements, local table and audit scripts, bank and input hashes, and test logs. Unpack it in a separate directory and set `ROAD_ARCHIVE` to that directory. Verify the 184 files against the included `SHA256SUMS` (manifest SHA-256 `806e5b51b433d7e7fcf1187965ff74c30d7ebc561ad77566e533244ee7734110`). For example, run `shasum -a 256 -c SHA256SUMS` from the unpacked root. Keep the active output directory separate when repeating the measurement. The report contains the full comparison even without the archive.

**Validation.** All 48 paired cells completed. The offline audit verified target and split identity, source and fit counts (32 new, 16 restored), training budgets, timing arithmetic and fitted residuals (maximum 9.32e-5). Every archived endpoint reproduced its original RMSE within 1e-12 and all 12 PR #17 endpoints reproduced their estimated NLL within 1e-12. The independent development numerical checks passed a second time. All nine repository tests passed in both the traffic and project environments with their existing strict-CG test warnings. All fresh operator fits treated numerical warnings as errors. The original sources, configurations and archived outputs remain intact.

## Fitted likelihood, cost components and memory

The NLL is per standardized training observation, estimated with a fixed seed for GPyTorch and exact up to factorization error for Matérn. Residual is the relative observation-system residual. All costs are seconds. Peak MiB gives the fresh worker high-water mark including imports and diagnostics. For archived fits the first value is replay memory and the second is the original sampled process-group RSS. Sampling intervals were two seconds for PR #17 and one second for PR #22. These measurements have different scopes. Fresh worker memory excludes concurrent sampler children.

| Case | Fit | NLL | Residual | Setup | Bank | Learn | Predict | Amortized | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 5K H Poly2 | archive | 1.400305 | 8.9e-06 | 0.2534 | 0.00 | 4.91 | 0.0100 | 5.17 | 466 / 481 |
| 5K H Poly4 | archive | 1.399081 | 6.0e-06 | 0.0011 | 0.00 | 104.87 | 0.0370 | 104.91 | 564 / 700 |
| 5K H J3 | archive | 1.401394 | 3.5e-06 | 0.3567 | 2.34 | 12.03 | 0.0350 | 12.42 | 471 / 554 |
| 5K H J5 | archive | 1.399023 | 5.3e-06 | 0.0009 | 27.59 | 197.45 | 0.2395 | 197.69 | 567 / 846 |
| 5K H Heat6 | archive | 1.400569 | 8.6e-06 | 0.3006 | 0.00 | 7.13 | 0.0162 | 7.45 | 471 / 518 |
| 5K H Heat32 | new | 1.400664 | 6.4e-06 | 0.5315 | 0.00 | 32.01 | 0.0752 | 32.61 | 545 |
| 5K H M1 | new | 1.400491 | 1.8e-12 | 0.0000 | 0.00 | 5.87 | 0.0102 | 5.88 | 490 |
| 5K H M2 | new | 1.400095 | 2.8e-12 | 0.0000 | 0.00 | 12.11 | 0.0299 | 12.14 | 547 |
| 5K M Poly2 | archive | 1.416868 | 2.1e-06 | 0.2597 | 0.00 | 4.90 | 0.0101 | 5.17 | 470 / 485 |
| 5K M Poly4 | archive | 1.415600 | 1.9e-06 | 0.5725 | 0.00 | 77.58 | 0.0360 | 78.19 | 562 / 642 |
| 5K M J3 | archive | 1.416087 | 4.2e-06 | 0.3610 | 2.34 | 12.04 | 0.0354 | 12.43 | 468 / 524 |
| 5K M J5 | archive | 1.413956 | 2.7e-06 | 0.8872 | 27.59 | 195.42 | 0.2396 | 196.55 | 575 / 641 |
| 5K M Heat6 | archive | 1.419120 | 1.6e-06 | 0.2587 | 0.00 | 6.68 | 0.0156 | 6.95 | 464 / 484 |
| 5K M Heat32 | new | 1.418881 | 1.7e-06 | 0.3924 | 0.00 | 32.56 | 0.0756 | 33.02 | 568 |
| 5K M M1 | new | 1.418939 | 2.4e-17 | 0.0000 | 0.00 | 4.89 | 0.0106 | 4.90 | 457 |
| 5K M M2 | new | 1.418939 | 6.1e-21 | 0.0000 | 0.00 | 7.60 | 0.0289 | 7.63 | 509 |
| 5K L Poly2 | new | 1.279318 | 8.3e-05 | 0.2785 | 0.00 | 4.75 | 0.0153 | 5.05 | 476 |
| 5K L Poly4 | new | 1.273199 | 6.8e-05 | 0.4947 | 0.00 | 48.90 | 0.0386 | 49.44 | 684 |
| 5K L J3 | new | 1.327283 | 5.7e-05 | 0.3741 | 2.34 | 11.69 | 0.0397 | 12.11 | 494 |
| 5K L J5 | new | 1.311076 | 6.2e-05 | 0.4958 | 27.59 | 103.18 | 0.1467 | 103.82 | 700 |
| 5K L Heat6 | new | 1.320990 | 6.5e-05 | 0.2763 | 0.00 | 6.41 | 0.0185 | 6.70 | 478 |
| 5K L Heat32 | new | 1.274868 | 7.9e-05 | 0.3755 | 0.00 | 32.18 | 0.0994 | 32.66 | 592 |
| 5K L M1 | new | 1.282008 | 3.0e-12 | 0.0000 | 0.00 | 4.41 | 0.0101 | 4.42 | 469 |
| 5K L M2 | new | 1.275453 | 3.3e-15 | 0.0000 | 0.00 | 5.84 | 0.0295 | 5.87 | 500 |
| 10K H Poly2 | archive | 1.394340 | 4.7e-06 | 0.2596 | 0.00 | 11.50 | 0.0193 | 11.78 | 495 / 565 |
| 10K H Poly4 | new | 1.394738 | 3.0e-06 | 0.5018 | 0.00 | 112.86 | 0.0524 | 113.42 | 654 |
| 10K H J3 | archive | 1.395459 | 4.6e-06 | 0.3599 | 4.95 | 25.84 | 0.0659 | 26.27 | 505 / 574 |
| 10K H J5 | new | 1.395730 | 4.0e-06 | 0.5296 | 33.21 | 235.61 | 0.2901 | 236.43 | 769 |
| 10K H Heat6 | archive | 1.394514 | 5.5e-06 | 0.2601 | 0.00 | 16.36 | 0.0278 | 16.65 | 501 / 534 |
| 10K H Heat32 | new | 1.394608 | 4.1e-06 | 0.5079 | 0.00 | 84.90 | 0.1683 | 85.58 | 656 |
| 10K H M1 | new | 1.395792 | 1.9e-12 | 0.0000 | 0.00 | 18.48 | 0.0377 | 18.52 | 560 |
| 10K H M2 | new | 1.394899 | 2.7e-12 | 0.0000 | 0.00 | 41.84 | 0.0809 | 41.93 | 525 |
| 10K M Poly2 | archive | 1.417173 | 7.2e-06 | 0.2594 | 0.00 | 11.36 | 0.0190 | 11.63 | 498 / 546 |
| 10K M Poly4 | new | 1.416656 | 2.2e-06 | 0.3823 | 0.00 | 114.53 | 0.0474 | 114.96 | 640 |
| 10K M J3 | archive | 1.416368 | 2.9e-06 | 0.3562 | 4.95 | 26.21 | 0.0673 | 26.64 | 510 / 609 |
| 10K M J5 | new | 1.417184 | 2.3e-06 | 0.3811 | 33.21 | 235.53 | 0.3341 | 236.24 | 763 |
| 10K M Heat6 | archive | 1.418879 | 2.8e-06 | 0.2597 | 0.00 | 16.28 | 0.0282 | 16.57 | 501 / 532 |
| 10K M Heat32 | new | 1.418818 | 2.6e-06 | 0.3962 | 0.00 | 93.89 | 0.1685 | 94.45 | 665 |
| 10K M M1 | new | 1.418818 | 6.2e-17 | 0.0000 | 0.00 | 28.62 | 0.0383 | 28.66 | 591 |
| 10K M M2 | new | 1.418795 | 7.2e-17 | 0.0000 | 0.00 | 25.92 | 0.0813 | 26.00 | 564 |
| 10K L Poly2 | new | 1.272573 | 7.2e-05 | 0.5442 | 0.00 | 18.22 | 0.0354 | 18.80 | 593 |
| 10K L Poly4 | new | 1.262842 | 6.7e-05 | 0.4962 | 0.00 | 109.20 | 0.0769 | 109.78 | 645 |
| 10K L J3 | new | 1.313606 | 6.0e-05 | 0.5280 | 4.95 | 31.58 | 0.0949 | 32.21 | 549 |
| 10K L J5 | new | 1.297335 | 5.5e-05 | 0.3796 | 33.21 | 232.79 | 0.3343 | 233.51 | 767 |
| 10K L Heat6 | new | 1.318150 | 9.3e-05 | 0.3460 | 0.00 | 22.65 | 0.0475 | 23.04 | 546 |
| 10K L Heat32 | new | 1.262788 | 6.2e-05 | 0.5351 | 0.00 | 101.23 | 0.2942 | 102.06 | 652 |
| 10K L M1 | new | 1.271500 | 2.6e-12 | 0.0000 | 0.00 | 15.72 | 0.0319 | 15.75 | 593 |
| 10K L M2 | new | 1.265076 | 4.6e-15 | 0.0000 | 0.00 | 18.77 | 0.0840 | 18.85 | 557 |

## Fixed-parameter costs and solver work

Times are milliseconds at the original initialization. Action is the noise-free observed covariance times the observed target vector. The initial NLL and prediction each start without a training-factor cache. CG gives the batched iteration counts for initial NLL / initial prediction / fitted prediction. During new training the range covers individual batched solves. Archive rows have no per-update count. For direct precision, evaluations include objective calls for finite differences.

| Case | Action ms | Initial NLL | NLL ms | Predict ms | CG | Updates | Training CG range | Exact evals |
|---|---|---|---|---|---|---|---|---|
| 5K H Poly2 | 7.61 | 1.430338 | 101.76 | 10.97 | 17/11/11 | 100 | arch. | — |
| 5K H Poly4 | 2.29 | 1.430329 | 435.83 | 18.50 | 25/11/11 | 100 | arch. | — |
| 5K H J3 | 11.68 | 1.434716 | 112.24 | 34.78 | 17/11/11 | 100 | arch. | — |
| 5K H J5 | 22.97 | 1.433418 | 822.98 | 122.02 | 25/11/11 | 100 | arch. | — |
| 5K H Heat6 | 4.17 | 1.414151 | 84.80 | 15.22 | 17/11/11 | 100 | arch. | — |
| 5K H Heat32 | 6.14 | 1.414151 | 299.53 | 73.28 | 17/11/11 | 100 | 17–17 | — |
| 5K H M1 | 9.95 | 1.422641 | 21.57 | 10.33 | direct | 33 | direct | 266 |
| 5K H M2 | 9.80 | 1.408498 | 43.52 | 30.48 | direct | 35 | direct | 287 |
| 5K M Poly2 | 1.17 | 1.439315 | 62.55 | 10.26 | 17/11/11 | 100 | arch. | — |
| 5K M Poly4 | 1.90 | 1.439306 | 425.22 | 18.59 | 25/11/11 | 100 | arch. | — |
| 5K M J3 | 6.86 | 1.447623 | 106.34 | 34.95 | 17/11/11 | 100 | arch. | — |
| 5K M J5 | 23.03 | 1.444386 | 814.25 | 121.72 | 25/11/11 | 100 | arch. | — |
| 5K M Heat6 | 1.72 | 1.431740 | 79.79 | 15.05 | 17/11/11 | 100 | arch. | — |
| 5K M Heat32 | 6.17 | 1.431740 | 297.87 | 71.06 | 17/11/11 | 100 | 17–17 | — |
| 5K M M1 | 10.29 | 1.429715 | 22.06 | 10.20 | direct | 28 | direct | 224 |
| 5K M M2 | 10.51 | 1.420790 | 43.86 | 29.52 | direct | 23 | direct | 182 |
| 5K L Poly2 | 1.14 | 1.411756 | 63.22 | 10.76 | 17/11/17 | 100 | 17–18 | — |
| 5K L Poly4 | 1.90 | 1.411747 | 457.83 | 21.89 | 25/11/17 | 100 | 25–25 | — |
| 5K L J3 | 6.94 | 1.417593 | 108.55 | 35.34 | 17/11/14 | 100 | 17–17 | — |
| 5K L J5 | 22.97 | 1.415117 | 828.74 | 130.42 | 25/11/14 | 100 | 25–25 | — |
| 5K L Heat6 | 1.58 | 1.389728 | 78.80 | 14.76 | 17/11/14 | 100 | 17–17 | — |
| 5K L Heat32 | 5.98 | 1.389728 | 290.96 | 71.14 | 17/11/16 | 100 | 17–17 | — |
| 5K L M1 | 10.10 | 1.412991 | 21.70 | 10.18 | direct | 23 | direct | 203 |
| 5K L M2 | 10.54 | 1.388040 | 43.40 | 29.75 | direct | 15 | direct | 140 |
| 10K H Poly2 | 1.83 | 1.428021 | 119.85 | 18.68 | 17/11/11 | 100 | arch. | — |
| 10K H Poly4 | 3.24 | 1.428138 | 888.63 | 42.85 | 25/11/11 | 100 | 25–25 | — |
| 10K H J3 | 11.83 | 1.436717 | 203.25 | 64.10 | 17/11/11 | 100 | arch. | — |
| 10K H J5 | 49.25 | 1.431877 | 1578.85 | 263.36 | 25/11/11 | 100 | 25–25 | — |
| 10K H Heat6 | 2.65 | 1.410921 | 158.87 | 26.91 | 17/11/11 | 100 | arch. | — |
| 10K H Heat32 | 11.37 | 1.410921 | 687.79 | 141.10 | 17/11/11 | 100 | 17–17 | — |
| 10K H M1 | 38.17 | 1.421358 | 79.94 | 38.05 | direct | 31 | direct | 231 |
| 10K H M2 | 38.41 | 1.406333 | 126.50 | 81.42 | direct | 41 | direct | 329 |
| 10K M Poly2 | 1.88 | 1.438624 | 124.20 | 19.11 | 17/11/11 | 100 | arch. | — |
| 10K M Poly4 | 3.26 | 1.438740 | 835.39 | 41.65 | 25/11/11 | 100 | 25–25 | — |
| 10K M J3 | 11.98 | 1.443659 | 225.29 | 66.50 | 17/11/11 | 100 | arch. | — |
| 10K M J5 | 44.55 | 1.440207 | 1615.70 | 263.89 | 25/11/11 | 100 | 25–25 | — |
| 10K M Heat6 | 2.65 | 1.430754 | 169.32 | 29.43 | 17/11/11 | 100 | arch. | — |
| 10K M Heat32 | 11.56 | 1.430754 | 729.34 | 141.04 | 17/11/11 | 100 | 17–17 | — |
| 10K M M1 | 38.82 | 1.429291 | 79.84 | 38.14 | direct | 37 | direct | 350 |
| 10K M M2 | 38.40 | 1.420395 | 128.00 | 82.42 | direct | 23 | direct | 203 |
| 10K L Poly2 | 2.92 | 1.409530 | 172.36 | 26.16 | 17/11/16 | 100 | 17–17 | — |
| 10K L Poly4 | 3.14 | 1.409646 | 798.53 | 38.89 | 25/11/17 | 100 | 25–25 | — |
| 10K L J3 | 11.95 | 1.415877 | 231.35 | 70.98 | 17/11/16 | 100 | 17–17 | — |
| 10K L J5 | 44.26 | 1.412533 | 1590.61 | 261.18 | 25/11/16 | 100 | 25–25 | — |
| 10K L Heat6 | 2.61 | 1.387605 | 193.36 | 27.41 | 17/11/13 | 100 | 17–17 | — |
| 10K L Heat32 | 11.48 | 1.387605 | 939.44 | 159.52 | 17/11/17 | 100 | 17–17 | — |
| 10K L M1 | 31.14 | 1.412114 | 71.12 | 31.78 | direct | 26 | direct | 224 |
| 10K L M2 | 32.07 | 1.386277 | 108.35 | 66.92 | direct | 15 | direct | 147 |
