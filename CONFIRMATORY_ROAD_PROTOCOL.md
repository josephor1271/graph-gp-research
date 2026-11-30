# Confirmatory road experiment

Base is PR #27 at bcaaf1d. The main experiment uses only the two additional replicate IDs **1 and 2 at 5,000 and 10,000 nodes**. PR #17 already fitted Poly2, J3 and Heat6 on these H/M cases. Their archived endpoints serve as controls for fresh replay. New head-to-head comparisons involve previously unavailable wide heat and precision fits and all L fits. These are independent graph, data, split, walk and trace seeds under the original seed formulas, with replicate offset 100000r. H, M and L retain their teacher, shared measurement noise of variance 0.1, random disjoint quarter splits and training-only standardization from PR #27.

## Development and choices

1. Before the new fits, decode all 48 PR #27 raw endpoints into physical coordinates. Report original- and standardized-unit noise variances, covariance amplitudes or native coefficients and bound proximity. Reconstruct initial and final factor fill for both precision powers. Separately replay a single 5K long-range fit per power to measure gradient overhead directly using the original finite differences, exact objective and optimizer.
2. At 1K, replicate 10, continue all four operator arms (Poly2, J3, Heat6 and Heat32) from update 100 through update 200 on M and L, preserving optimizer state and probe sequence. Compare exact same-kernel observed-block NLL, exact gradients and CG prediction discrepancies at both endpoints. Use 200 updates for all operator arms if any mean exact NLL improvement (across the two teachers within an arm) exceeds 0.002 per observation. Otherwise use 100. Keep both checkpoints at development only.
3. Try a Chebyshev degree lookup based solely on current diffusion time and a uniform truncation bound for covariance and its derivative. Use interval ceilings 2, 4, 7 and 12. Verify values, gradients and positivity throughout the intervals, including both sides of switches. Require the original 32/16 same-kernel gates and sparse guard, and dense-reference absolute errors below 1e-7. Compare development cost with Heat32 at unchanged settings. Use the cheaper qualified wide heat arm if replay shows at least a 10% reduction in paired loop time on both M and L and its exact endpoint NLL differs by at most 0.002/observation at the selected update budget. Otherwise use Heat32. Preserve all reference evidence.
4. Numerical tolerance, CPU float64, four Torch threads and sampler workers, optimizer settings, J3 W1024/.5 and mean-only posterior scoring follow PR #27. Sparse precision keeps its original optimizer and exact objective. Gradients, setup and factors are included in training time where used. Larger production cases use the original guarded inference settings after development smoke checks for each operator arm.

## Confirmatory comparisons and decision

Fit Poly2, J3, Heat6, the selected wide-range heat and both sparse Matérn powers from their original initializers for new replicates. Use serial, fresh processes per fit, reuse the same freshly generated J3 bank for all teachers on each graph, and save per-case time and RSS. Rotate arm order deterministically by size index, replicate and regime index. Measure graph/bank generation, deserialization, setup, learning and cold prediction. Charge the whole bank build in standalone time. Amortized time drops only the bank build, retaining load cost. Exclude graph generation, imports, diagnostics and probe-free reference checks from the totals. Historical fits provide endpoint comparisons only. Report NLL, residual, batched solve iterations, and per-case paired RMSE differences and time ratios versus every comparator. The raw-unit predictive accuracy margin is **+1% relative RMSE**. At a baseline RMSE of 0.40 this allows 0.004 absolute RMSE. The practical compute criterion is a **20% reduction in wall time** under both standalone and amortized accounting.

For each teacher, call Poly2 competitive for larger scaling if it is within +1% of the lowest competitor RMSE in **all four** paired cells and its geometric mean wall-time ratio to the fastest accuracy-eligible competitor is at most 0.80 under both cost definitions. An eligible competitor is within 1% of the cell's lowest competitor RMSE. No pooled decision across teachers. A general scaling recommendation requires success on all three. Four pairs support a development decision and descriptive comparisons. They do not establish statistical noninferiority.

Count targets at unweighted graph-hop distance >4 from the training set (squared degree-two covariance). For the regional diagnostic, use only 5K replicate 1 and L. Hold out every vertex in the central 12-column vertical band on the original grid. Train on the first 1,250 vertices outside the band under the original split permutation. Standardize on that set. Compare Poly2, selected wide heat, Matérn-1 and Matérn-2 with the same fit settings on the identical split. Report the covered and out-of-range strata, noisy RMSE and the raw-unit training-mean prediction as a diagnostic reference. This fixed-mask diagnostic does not enter the decision rule. Poly4 and J5 appear only in the endpoint audit.

## Reproduction

Use the pinned PR #27 repository and traffic environment with the same PyTorch, linear_operator and SciPy builds. The original PR #17 archive supplies the 24 historical H/M JSON controls. The PR #27 handoff supplies the 48 endpoint records. Place those records under `results/scalable_road/` along with the pinned higher-degree driver as described in [PR #27's reproduction instructions](SCALABLE_ROAD_RESULTS.md). Point `ROAD_ARCHIVE` to the original archive root. Reproduce in a clean output directory.

```sh
PY=results/traffic_env/bin/python
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
"$PY" -B experiment_confirmatory_road_checks.py
# Use the committed development decision for scoring, even if replay wall times vary.
cp CONFIRMATORY_ROAD_SELECTION.json results/confirmatory_road/selection.json
bash results/confirmatory_road/launch.sh
"$PY" -B -m unittest discover -s tests -v
```

The serial launch script is included in the ignored handoff and runs the four banks, the 72 random-split cases and the four regional cases. The recorded input preparation includes generating and revalidating the shared graph and teachers. Bank construction runs before fits and is charged by its sampler time. Setup includes loading and validating the bank per worker where used. The 100-step replay touch point is captured outside the training timer. The original training, optimizer and trace seeds stay the same through continuation.
