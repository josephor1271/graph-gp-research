# Full USHCN development results

**No GRF walk budget qualified for either observation regime.** On random masks, 256 walks met both mean-difference thresholds, but its four-seed ranges were 0.237 °C RMSE and 0.394 nats NLPD. On clustered masks, RMSE changed little across seeds while predictive density varied sharply. At 1,024 walks, clustered seed RMSEs spanned only 0.004 °C and NLPDs spanned 0.742 nats. The frozen spread limits were 0.10 °C and 0.05 nats. The prior patch's pooled selection of 256 walks therefore does not carry over to the full graph. [Protocol frozen before scoring](PROTOCOL.md)

## Graph and evaluation sites

The 1,218 stations form one connected component with 4,324 undirected edges. The Gaussian bandwidth was 106.312 km. There were 985 eligible temperatures in January 2010 and 972 in July. Each model used the same 48 training and 32 validation stations for each month and mask. Counts below pool 64 validation station-months per regime, counting each outcome once across seeds.

| Regime | Median nearest observation (km) | <100 / 100–<200 / ≥200 km | 1–4 / 5–8 / >8 hops |
|---|---:|---:|---:|
| Random | 185 | 9 / 25 / 30 | 61 / 3 / 0 |
| Clustered | 1,704 | 1 / 4 / 59 | 11 / 7 / 46 |

The fixed number of observations produces long extrapolation distances on this graph. For 46 clustered targets even the Poly4 covariance has zero cross-block to training vertices. At these targets the fitted polynomial mean returns the training mean. The graph-wide geometry by itself cannot quantify the signal these sites lost.

## Development scores

RMSE is in °C and marginal observation NLPD is in nats per station-month. GRF averages squared errors and NLPDs over seeds before taking the RMSE square root. Matérn power two gave the lowest random-mask RMSE and NLPD. Under clustered observations, IDW had the lowest RMSE and heat the lowest NLPD. These describe two fixed development months.

| Model | Random RMSE | Random NLPD | Clustered RMSE | Clustered NLPD |
|---|---:|---:|---:|---:|
| IDW | 3.399 | 2.615 | 6.613 | 8.773 |
| Poly2 | 4.704 | 2.855 | 6.799 | 5.819 |
| Poly4 | 3.802 | 2.558 | 6.777 | 5.734 |
| Heat | 3.219 | 2.484 | 6.688 | 4.106 |
| Matern2 | 2.757 | 2.393 | 6.636 | 4.656 |
| GRF64 | 5.062 | 3.090 | 6.794 | 6.347 |
| GRF256 | 4.985 | 3.036 | 6.793 | 6.988 |
| GRF1024 | 4.912 | 2.987 | 6.794 | 6.658 |

## Separate walk-budget decisions

Signed differences compare each pooled budget to 1,024 walks in the same regime. Ranges compare the four seed-level scores within the budget. All 128 optimizer starts converged. Random-mask 256-walk ΔNLPD was +0.049679 before rounding. In the clustered 256-walk arm, seed 39 gave NLPD 9.671 and seed 17 gave 5.831. One realized seed or a pooled comparison across regimes would conceal this variability. The reference is itself a finite walk budget.

| Regime | Walks | ΔRMSE | ΔNLPD | RMSE range | NLPD range | Passed |
|---|---:|---:|---:|---:|---:|---|
| random | 64 | +0.150 | +0.103 | 0.159 | 0.211 | False |
| random | 256 | +0.073 | +0.050 | 0.237 | 0.394 | False |
| random | 1024 | +0.000 | +0.000 | 0.253 | 0.179 | False |
| cluster | 64 | -0.000 | -0.311 | 0.010 | 1.123 | False |
| cluster | 256 | -0.001 | +0.329 | 0.007 | 3.840 | False |
| cluster | 1024 | +0.000 | +0.000 | 0.004 | 0.742 | False |

## Measured computational costs

Times are seconds on arm64 macOS with one numerical thread and serial arm processes. R/C gives random/clustered means per fit. Standalone charges common graph/data preparation and representation setup in full. Amortized divides those costs over four fits on the same graph and representation. The remaining fit and prediction costs are paid each time. Peak is the largest process RSS across seeds, including numerical checks. Process time is the measured wall time for all four fits, including imports, checks and file output, averaged over processes for GRF. Phase totals exclude the timed gradient check. The order was fixed; filesystem and library caches were warm for some arms. Values that round to zero are below the displayed precision.

| Model | Common | Setup | Fit R/C | Predict R/C | Standalone R/C | Amortized R/C | Peak MiB | Process s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IDW | 0.213 | 0.000 | 0.0005/0.0001 | 0.0000/0.0000 | 0.2133/0.2128 | 0.0537/0.0533 | 431 | 2.30 |
| Poly2 | 0.209 | 0.010 | 0.1607/0.2381 | 0.0034/0.0029 | 0.3829/0.4598 | 0.2188/0.2957 | 450 | 2.92 |
| Poly4 | 0.210 | 0.001 | 0.3889/0.3899 | 0.0046/0.0045 | 0.6040/0.6049 | 0.4461/0.4470 | 455 | 3.64 |
| Heat | 0.210 | 0.158 | 0.0422/0.0475 | 0.0017/0.0015 | 0.4120/0.4172 | 0.1359/0.1411 | 455 | 2.40 |
| Matern2 | 0.210 | 0.000 | 2.8024/2.4774 | 0.0076/0.0077 | 3.0204/2.6955 | 2.8626/2.5377 | 526 | 12.71 |
| GRF64 | 0.211 | 0.533 | 1.6201/1.4130 | 0.0110/0.0114 | 2.3748/2.1681 | 1.8170/1.6103 | 529 | 8.89 |
| GRF256 | 0.214 | 1.795 | 1.4461/1.2865 | 0.0112/0.0113 | 3.4661/3.3066 | 1.9595/1.8000 | 544 | 9.72 |
| GRF1024 | 0.215 | 6.439 | 1.5844/1.3496 | 0.0130/0.0121 | 8.2510/8.0152 | 3.2608/3.0251 | 552 | 14.72 |

## Numerical qualification

All 68 development evaluations passed independent dense replay. Maximum absolute differences were 6.01e−13 °C for the predictive mean, 7.22e−12 °C² for the observation variance, and 1.19e−12 for the training objective (omitting its constant). The largest scaled gradient discrepancy was 4.96e−7 against the frozen 1e−4 limit. Every mask matched the stored station IDs, and all predicted observation variances were positive. The historical 144-station replay passed and all 45 baseline artifact hashes matched. Nine existing tests passed on merged main in both environments and again on this branch in the traffic environment.

## Review boundary

Keep IDW, Poly2, Poly4, exact heat and sparse-precision Matérn power two as specified. Both GRF selections remain unqualified. The protocol has no automatic fallback or budget escalation. The reserved January/July 2012 and 2014 snapshots have not been scored. Four feature seeds on the same outcomes estimate sensitivity to the sampled bank; two months on a common graph give limited evidence about transfer across years.

## Reproduction

Use the [pinned traffic environment and NOAA archive](../../REPRODUCTION.md). From the repository root:

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
sh theory/station_full/develop.sh
results/traffic_env/bin/python -B theory/station_pilot/verify.py --full
results/traffic_env/bin/python -B theory/station_full/qualify.py
~~~

The driver only reads 2010 outcomes and writes under ignored `results/ushcn_full/`. The [manifest](ARTIFACTS.sha256) identifies the per-arm JSON, process logs, scores and gates for this run. For a saved replay restore the bundle at the repository root, verify with `shasum -a 256 -c theory/station_full/ARTIFACTS.sha256`, then run the verification and qualification commands without refitting. Wall times change on a rerun.

Before fitting, an initial structural check tested Gaussian weights at all station pairs, including nonedges where weights underflow. The corrected check applies to the six retained neighbours of every station. No scores were produced by that attempt. The official sampler emitted its sparse CSR and invariant-check warnings. The unit suite retained its historical CG tolerance warnings.
