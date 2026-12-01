# Accuracy-matched Poly2 and shifted GRF

[Protocol](GRF_BUDGET_PROTOCOL.md) · [Frozen walk counts](GRF_BUDGET_SELECTION.json) · [Representation derivation and previous pilot](GRF_REPRESENTATION.md)

## Decision

**The deterministic runtime advantage survives the accuracy-matched comparison on the tested splits.** Poly2 was 28–55% faster standalone and 26–53% faster amortized than the fastest screened shifted comparator within 1% median RMSE on the four LargeST splits. The fastest accuracy-matched budget was 512 walks on both random dates and 128 on both regional dates. Poly2 met the frozen 20% runtime criterion under both cost definitions on every split. Its measured median was on both cost frontiers on all five splits. The April random W512 arm shared that frontier because its median RMSE was 0.069% lower at higher cost.

The small low-degree result agrees at one road graph and teacher. At W16 the two-bank median RMSE was 0.61635 versus 0.61507 for Poly2, a 0.208% excess. Standalone times were 8.58 versus 5.01 seconds, a 42% reduction for Poly2. The walk-bank median relative observed-Gram error was 0.225 after fitting. A comparatively large matrix-norm error can coexist with nearly unchanged held-out RMSE. This diagnostic does not isolate degree from train-set size, teacher and graph topology.

## Selection and numerical conditions

Budget selection used only the original training vertices. Each LargeST split supplied 384 conditioning and 128 inner validation vertices. All three prepared dates contributed to the screen. The original 5K road H graph at replicate zero supplied 937 conditioning and 313 validation vertices from its original training permutation. The regenerated road fingerprint matched the archived graph, labels and split. The target scale was recomputed from the conditioning labels. A constant shift in the road labels cancels during this standardization.

For each of seven walk counts and three bank seeds, compare the sampled and exact GP at the common initialization and after 25 Poly2 updates on the inner training labels. The smallest qualified counts for random masks were 256 and 512. At 128 walks the random screen's worst median excess was 1.091%, beyond the frozen 1% limit. The regional screen selected 128 and 256. All seven counts qualified on the low-degree road split, where the smallest, 16, advanced. The original outer development scores did not enter these choices. The selection commit freezes both the counts and the checksums of the input screen records.

The learning stage used the original 100-update AdamW schedule and 32/16 CG and stochastic quadrature settings for every arm. Shifted GRF uses the Poly2 noise, scale and shape coordinates with the linear root map inside the official sampled operator. At the outer development level, both LargeST masks used the first two chronological dates. Each shifted fit used a fresh bank outside the screen seeds, and its Poly2 comparison was repeated in a fresh worker. The probes use the same within-split trace seed across arms and repetitions.

## Random-mask comparison

On both dates, W256 passed the inner screen but missed the outer 1% margin after learning. W512 had median outer RMSE within the margin on both dates. In January, the two W512 scores were 137.439 and 137.880 against identical Poly2 scores of 136.558. Both were within 1%. In April, the W512 scores were 34.172 and 36.017 against 35.119, so neither bank individually met the symmetric margin even though their median did. Shifted-GRF standalone runtime also varied considerably in April (61.9–103.2 seconds). The paired median decision is meaningful under the frozen rule and does not establish per-bank stability. Timing order and changing host conditions can affect this two-repeat comparison.

## Scope, cost and verification

All 294 screened fixed-state comparisons and 28 sparse fits are included. The largest audited standardized mean error at a fitted checkpoint or initialization was 7.21e-4, and the largest relative residual was 9.63e-5. The maximum absolute SLQ-versus-Cholesky NLL discrepancy across these states was 0.00602 per observation. These checks use each finite covariance as its own numerical reference. Fitted relative Gram error compares against the exact root with the same physical parameters and captures a separate approximation error.

The selected sampled-bank storage was 9.84 MiB for W512 and 6.18 MiB for W128 on LargeST, and 0.71 MiB for W16 on road. This is the sum of stored CSR values and index tensors for the three walk matrices. The shared COO Laplacian uses about 5.77 MiB and 0.59 MiB respectively, excluding Python and other runtime overhead. Bank storage and build time fall with walk count, but no reduction removes the cost of sampled feature actions during the timed optimization. Reported setup includes loading the bank. The dense references and untimed qualification are outside all pipeline timings.

The comparison uses two dates, one split per mask and date, and two banks per shifted fit. Runtime varied across workers and apparent host pauses, particularly on April random. The repeat tables preserve the observed spread. The frozen rule supports a median comparison under the tested settings. A smaller budget could behave differently after fitting, and unscreened proposals or additional learning budgets are outside the measured frontier. The LargeST conclusions against sparse Matérn and geographic IDW are preserved as separate results. [Original LargeST pilot](LARGEST_PILOT.md)

PR #31 merged after compatibility review, and the integrated tree matched the tested branch. Both final environments passed all nine repository tests. This study used only prepared LargeST development data and the original 5K road case. Historical sampler, kernel and learning implementations retain their original content.

## Reproduction

Use the pinned traffic environment, prepared LargeST data from [PR #29](LARGEST_PILOT.md), and the archived 5K road control from [PR #27](SCALABLE_ROAD_RESULTS.md). The driver regenerates the road inputs into its ignored results directory and checks their fingerprint. For an exact replay of the selection, restore the checksummed `screen_*.json` files from the handoff before running fresh fits. A repeat of the inner screen will produce different timing records. The committed budget choices remain the reference selection.

```sh
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
py=results/traffic_env/bin/python
# Repeat screening independently in a clean output directory, if desired.
for kind in random regional road; do
  "$py" -B experiment_grf_budget.py screen "$kind"
done
# After restoring the original screen files, run a chosen arm.
"$py" -B experiment_grf_budget.py fit random 0 512 34
"$py" -B experiment_grf_budget.py fit random 0 0 34
"$py" -B -m unittest discover -s tests -v
```

The local handoff includes the serial launch order, paired result and screen records, and the reporting script. The plot and tables report the measured learning frontier on the selected counts. The other five or six points remain fixed-parameter screen measurements.

The ignored archive `results/grf_budget/handoff.tar.gz` contains 70 checksummed files. Its SHA-256 is `b3e4cbfe1d7977570aae86da28987b587d4c2cbb51b734d385557294a6a4a3a6`. Verify its extracted contents with `shasum -a 256 -c SHA256SUMS`.

## Frozen decision by split

Time ratios are Poly2 divided by the fastest validation-qualified accuracy-matched shifted GRF under each cost definition.

| Regime | Split | Standalone W | Standalone ratio | Amortized W | Amortized ratio | 20% below both |
|---|---|---|---|---|---|---|
| random | 1 | 512 | 0.451 | 512 | 0.473 | yes |
| random | 2 | 512 | 0.624 | 512 | 0.648 | yes |
| regional | 1 | 128 | 0.691 | 128 | 0.706 | yes |
| regional | 2 | 128 | 0.724 | 128 | 0.741 | yes |
| road | 1 | 16 | 0.584 | 16 | 0.590 | yes |

## Paired learning comparisons

Positive RMSE excess favors Poly2. Time ratios below one favor Poly2.

| Regime | Split | Walks | GRF RMSE excess | Standalone ratio | Amortized ratio |
|---|---|---|---|---|---|
| random | 1 | 256 | +1.506% | 0.533 | 0.548 |
| random | 1 | 512 | +0.807% | 0.451 | 0.473 |
| random | 2 | 256 | +2.786% | 0.937 | 0.964 |
| random | 2 | 512 | -0.069% | 0.624 | 0.648 |
| regional | 1 | 128 | +0.662% | 0.691 | 0.706 |
| regional | 1 | 256 | +0.413% | 0.542 | 0.558 |
| regional | 2 | 128 | +0.131% | 0.724 | 0.741 |
| regional | 2 | 256 | +0.127% | 0.576 | 0.595 |
| road | 1 | 16 | +0.208% | 0.584 | 0.590 |

## Full fitted costs and approximation errors

Values are medians over two repetitions. Costs are seconds. Storage gives the three GRF CSR tensors excluding the shared graph and serialization overhead.

| Regime | Split | Arm | RMSE | Setup | Bank | Train | Predict | Standalone | Amortized | Gram error | Bank MiB | Frontier stand. / amort. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | Poly2 | 136.5579 | 0.0007 | 0.0000 | 29.6520 | 0.1483 | 29.8010 | 29.8010 | — | — | yes / yes |
| random | 1 | W=256 | 138.6147 | 0.0025 | 1.5169 | 54.1196 | 0.2554 | 55.8944 | 54.3775 | 0.1674 | 8.15 | no / no |
| random | 1 | W=512 | 137.6599 | 0.0027 | 3.0685 | 62.6882 | 0.3235 | 66.0830 | 63.0144 | 0.1352 | 9.84 | no / no |
| random | 2 | Poly2 | 35.1191 | 0.0010 | 0.0000 | 51.3774 | 0.1390 | 51.5174 | 51.5174 | — | — | yes / yes |
| random | 2 | W=256 | 36.0976 | 0.0035 | 1.5169 | 53.2663 | 0.1945 | 54.9812 | 53.4643 | 0.1167 | 8.15 | no / no |
| random | 2 | W=512 | 35.0949 | 0.0038 | 3.0685 | 78.8842 | 0.6158 | 82.5723 | 79.5038 | 0.1110 | 9.84 | yes / yes |
| regional | 1 | Poly2 | 232.2753 | 0.0006 | 0.0000 | 29.1842 | 0.1291 | 29.3140 | 29.3140 | — | — | yes / yes |
| regional | 1 | W=128 | 233.8133 | 0.0023 | 0.8989 | 41.3366 | 0.2001 | 42.4379 | 41.5390 | 0.2296 | 6.18 | no / no |
| regional | 1 | W=256 | 233.2337 | 0.0025 | 1.5169 | 52.2625 | 0.2642 | 54.0462 | 52.5293 | 0.1870 | 8.15 | no / no |
| regional | 2 | Poly2 | 70.1082 | 0.0007 | 0.0000 | 27.9101 | 0.1017 | 28.0125 | 28.0125 | — | — | yes / yes |
| regional | 2 | W=128 | 70.1997 | 0.0023 | 0.8989 | 37.6388 | 0.1681 | 38.7082 | 37.8092 | 0.1629 | 6.18 | no / no |
| regional | 2 | W=256 | 70.1973 | 0.0025 | 1.5169 | 46.8995 | 0.2083 | 48.6273 | 47.1104 | 0.1129 | 8.15 | no / no |
| road | 1 | Poly2 | 0.6151 | 0.0007 | 0.0000 | 4.9976 | 0.0106 | 5.0088 | 5.0088 | — | — | yes / yes |
| road | 1 | W=16 | 0.6164 | 0.0017 | 0.0857 | 8.4698 | 0.0213 | 8.5785 | 8.4928 | 0.2251 | 0.71 | no / no |

## Individual repetitions

Seed-order 34 / 35. Poly2 repeats the same deterministic fit and trace seed.

| Regime | Split | Arm | RMSE | Standalone s | Amortized s |
|---|---|---|---|---|---|
| random | 1 | Poly2 | 136.55785 / 136.55785 | 29.02425 / 30.57776 | 29.02425 / 30.57776 |
| random | 1 | W=256 | 139.11665 / 138.11270 | 54.52084 / 57.26804 | 53.00968 / 55.74536 |
| random | 1 | W=512 | 137.88040 / 137.43933 | 65.07004 / 67.09586 | 62.19838 / 63.83046 |
| random | 2 | Poly2 | 35.11910 / 35.11910 | 50.79879 / 52.23607 | 50.79879 / 52.23607 |
| random | 2 | W=256 | 35.03092 / 37.16431 | 53.08835 / 56.87412 | 51.57719 / 55.35143 |
| random | 2 | W=512 | 34.17237 / 36.01741 | 61.92539 / 103.21926 | 59.05373 / 99.95386 |
| regional | 1 | Poly2 | 232.27529 / 232.27529 | 30.05529 / 28.57264 | 30.05529 / 28.57264 |
| regional | 1 | W=128 | 233.92339 / 233.70319 | 42.76590 / 42.10998 | 41.86182 / 41.21615 |
| regional | 1 | W=256 | 233.09457 / 233.37275 | 52.91944 / 55.17297 | 51.40829 / 53.65029 |
| regional | 2 | Poly2 | 70.10816 / 70.10816 | 28.62269 / 27.40225 | 28.62269 / 27.40225 |
| regional | 2 | W=128 | 70.24090 / 70.15851 | 37.57958 / 39.83681 | 36.67550 / 38.94299 |
| regional | 2 | W=256 | 70.23225 / 70.16230 | 47.67897 / 49.57570 | 46.16781 / 48.05302 |
| road | 1 | Poly2 | 0.61507 / 0.61507 | 4.74819 / 5.26942 | 4.74819 / 5.26942 |
| road | 1 | W=16 | 0.61495 / 0.61775 | 8.71399 / 8.44302 | 8.62725 / 8.35844 |

## Training-only fixed-parameter screen

The two excess columns show the worst median across snapshot and state cells and the worst individual bank. Gram error, bank time, sparse mean time and storage are medians.

| Regime | Walks | Worst median excess | Worst bank excess | Gram error | Sampler s | Mean ms | Bank MiB | Qualified | Learning |
|---|---|---|---|---|---|---|---|---|---|
| random | 16 | +3.41% | +4.32% | 0.4545 | 0.177 | 40.84 | 1.67 | no | — |
| random | 32 | +3.07% | +3.41% | 0.2554 | 0.291 | 56.52 | 2.71 | no | — |
| random | 64 | +1.91% | +2.05% | 0.1690 | 0.523 | 81.63 | 4.25 | no | — |
| random | 128 | +1.09% | +1.18% | 0.1069 | 0.905 | 115.06 | 6.18 | no | — |
| random | 256 | +0.71% | +0.80% | 0.0751 | 1.573 | 147.56 | 8.15 | yes | fit |
| random | 512 | +0.31% | +0.59% | 0.0552 | 2.804 | 177.01 | 9.84 | yes | fit |
| random | 1024 | +0.14% | +0.22% | 0.0360 | 4.707 | 201.46 | 11.10 | yes | — |
| regional | 16 | +4.13% | +4.21% | 0.6749 | 0.177 | 39.42 | 1.67 | no | — |
| regional | 32 | +3.33% | +3.45% | 0.4028 | 0.291 | 56.42 | 2.71 | no | — |
| regional | 64 | +1.84% | +2.14% | 0.2323 | 0.523 | 81.80 | 4.25 | no | — |
| regional | 128 | +0.95% | +1.46% | 0.1425 | 0.905 | 114.87 | 6.18 | yes | fit |
| regional | 256 | +0.51% | +0.70% | 0.1044 | 1.573 | 148.70 | 8.15 | yes | fit |
| regional | 512 | +0.31% | +0.40% | 0.0729 | 2.804 | 178.80 | 9.84 | yes | — |
| regional | 1024 | +0.22% | +0.24% | 0.0467 | 4.707 | 201.45 | 11.10 | yes | — |
| road | 16 | +0.04% | +0.18% | 0.3935 | 0.091 | 20.61 | 0.71 | yes | fit |
| road | 32 | +0.34% | +0.60% | 0.2632 | 0.135 | 24.34 | 0.90 | yes | — |
| road | 64 | +0.17% | +0.42% | 0.1781 | 0.215 | 27.17 | 1.08 | yes | — |
| road | 128 | +0.09% | +0.12% | 0.1210 | 0.401 | 28.96 | 1.22 | yes | — |
| road | 256 | +0.07% | +0.12% | 0.0854 | 0.722 | 31.25 | 1.29 | yes | — |
| road | 512 | +0.05% | +0.15% | 0.0595 | 1.349 | 30.78 | 1.30 | yes | — |
| road | 1024 | +0.02% | +0.03% | 0.0416 | 2.901 | 30.28 | 1.30 | yes | — |
