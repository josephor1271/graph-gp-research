# Fresh USHCN interpolation at three observation budgets

On the full 1,218-station graph, adding observations improved pooled RMSE and NLPD from 48 to 300 for every model in both regimes. **Where the observations were placed still mattered.** With 300 observations, sparse-precision Matérn power two scored 1.779 °C RMSE and 2.001 nats NLPD on random masks, versus 4.357 °C and 2.450 nats on clustered masks. It had the lowest pooled values for both metrics at that budget. With 48 or 150 clustered observations IDW had the lowest RMSE, and Matérn had the lowest NLPD. GeneralGRF at 256 and 1,024 walks remains an explicitly unqualified comparator at every observation density.

## Pooled fresh scores

Each cell gives RMSE in °C / marginal observation NLPD in nats. January and July 2012 and January and July 2014 supplied 948, 933, 883 and 874 eligible stations, respectively. Each regime has 128 held-out station-months. Each model predicts the same 32 sites within a snapshot/regime at all three observation budgets. GRF losses are averaged over feature seeds 101 and 127 before taking the RMSE square root. The [full results](TABLES.md) include both seeds, scores for every split, within-split differences from IDW and from 48 observations, and clustered-minus-random differences within month.

| Observed | Mask | IDW | Poly2 | Poly4 | Heat | Matern2 | GRF256 | GRF1024 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 48 | random | 3.626 / 2.721 | 4.344 / 2.638 | 4.030 / 2.561 | 3.084 / 2.488 | 3.016 / 2.532 | 5.012 / 3.015 | 4.735 / 2.917 |
| 48 | cluster | 6.065 / 10.783 | 6.210 / 6.105 | 6.211 / 5.826 | 6.158 / 4.830 | 6.072 / 4.462 | 6.212 / 7.222 | 6.211 / 6.748 |
| 150 | random | 2.241 / 2.248 | 2.415 / 2.177 | 2.142 / 2.110 | 2.091 / 2.110 | 2.067 / 2.120 | 3.292 / 2.561 | 2.838 / 2.376 |
| 150 | cluster | 5.520 / 6.952 | 5.970 / 3.677 | 5.942 / 3.787 | 5.922 / 3.295 | 5.581 / 3.003 | 6.008 / 4.174 | 6.014 / 4.127 |
| 300 | random | 2.171 / 2.174 | 1.933 / 2.063 | 1.854 / 2.088 | 1.905 / 2.059 | 1.779 / 2.001 | 2.518 / 2.322 | 2.208 / 2.214 |
| 300 | cluster | 4.456 / 4.610 | 5.101 / 2.876 | 5.020 / 2.768 | 4.898 / 2.609 | 4.357 / 2.450 | 5.146 / 3.198 | 5.140 / 3.122 |

Random-mask RMSE improved from 48 to 300 observations for every model on all four snapshots. Under clustered masks, IDW improved on all four, while each GP improved on three of four. NLPD improved for every model on all four snapshots in each regime across the same density contrast. These are paired descriptive results on one graph and four fields. The regimes can hold out different stations within a month, and the distance-bin membership can change as observations are added.

## Distance and covariance range

| Observed | Mask | Targets | Outside Poly2 | Outside Poly4 |
| --- | --- | --- | --- | --- |
| 48 | cluster | 128 | 115 (89.8%) | 98 (76.6%) |
| 48 | random | 128 | 6 (4.7%) | 1 (0.8%) |
| 150 | cluster | 128 | 91 (71.1%) | 70 (54.7%) |
| 150 | random | 128 | 0 (0.0%) | 0 (0.0%) |
| 300 | cluster | 128 | 67 (52.3%) | 52 (40.6%) |
| 300 | random | 128 | 0 (0.0%) | 0 (0.0%) |

Under clustered observations at budget 300, 44 targets lay within 100 km of a training station and 79 lay at least 200 km away. Matérn RMSE / NLPD was 1.076 / 1.614 in the nearer group and 5.477 / 2.963 in the farther one. Among the 52 targets beyond eight hops, both polynomials predicted the training mean and attained the same 6.162 °C RMSE. Their fitted variances differed, giving Poly2 and Poly4 NLPDs of 3.544 and 3.473. At the same budget under random masks, every target fell within four hops, but Poly2 and Poly4 still had different RMSEs. See all [distance bins and per-split range fractions](TABLES.md#great-circle-distance-km), including small and empty bins.

## Measured cost

At 300 observations on random masks, exact heat took **0.716 s standalone / 0.361 s amortized** per fit with a 525 MiB process peak. Matérn took **3.354 / 3.160 s** with 591 MiB. GRF256 took **3.808 / 2.103 s** and GRF1024 **8.296 / 2.460 s**, with peaks of 633 and 636 MiB. The higher walk count added setup cost; both GRF implementations retained five dense feature matrices. The cost table reports all methods at all densities and both masks. Standalone charges common preparation and model setup for each fit. Amortized shares those phases across eight fits in the same process. Timings are serial arm64 CPU measurements and depend on these exact implementations and hardware. [Runtime, phase timing, whole-process elapsed and peak RSS](TABLES.md#runtime-and-memory)

## Verification and limitations

The frozen protocol at `b302ce0` and the 108 passing 2010 checks at `331f39d` were committed and pushed before evaluating 2012 or 2014. All 216 fresh evaluations then passed independent dense replay. Maximum absolute discrepancies were 3.62e−12 °C for means, 2.67e−11 °C² for observation variances and 3.84e−12 for training objectives. Separate station-level recomputation recovered the paired differences, both distance tables and all coverage fractions. The nine repository tests passed in both project and traffic environments. Torch emitted the historical sparse CSR warnings, and the test suite retained its CG warnings.

**Optimizer exception.** Of 384 optimizer starts, 383 converged. In January 2012 at 150 clustered observations, the selected Matérn endpoint reported abnormal termination. The other start converged. The published score retains the lower reported objective per protocol. Dense replay verifies its predictions at those parameters; optimization to a local minimum remains uncertain for that case.

The 2010 patch and full-graph experiments retain their original protocols, outputs and stability findings. Fresh scores describe these four snapshots, two feature seeds and one mask of each type per month. They cannot establish GRF stability, population-wide precision or the best density for a different deployment.

## Reproduce or replay

The [freeze](PROTOCOL.md) precedes the [passing 2010 qualification checkpoint](QUALIFICATION.md) in Git history. The [prior development report](../station_full/RESULTS.md) records the failed per-regime GRF stability gates. Restore the pinned NOAA inputs and traffic environment from the [repository reproduction guide](../../REPRODUCTION.md). Reproducing qualification also requires the seven matching seed-17 development records from PR #25. The fresh fits themselves depend only on the frozen protocol, software and NOAA inputs.

From the repository root, the commands below reproduce the campaign in a separate checkout. The panel uses one process per model/seed/observation budget, and writes numerical outputs under ignored `results/ushcn_density/evaluation/`. Each execution of the panel writes new timings.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh theory/station_fresh/panel.sh evaluation
for n in 48 150 300; do
  results/traffic_env/bin/python -B theory/station_pilot/verify.py --full --phase evaluation --budget "$n" || exit 1
done
results/traffic_env/bin/python -B theory/station_fresh/summarize.py
~~~

For a saved replay, extract `ushcn-fresh-density-replay.tar.gz` into a clean checkout, run `shasum -a 256 -c theory/station_fresh/ARTIFACTS.sha256`, then run the verification loop and summary command above. The raw records include site IDs, training and test splits, parameters, both optimizer messages, scores, distances, phase timings and RSS. The CSVs include per-seed scores, paired changes, empty bins, coverage and cost components. The tracked [tables](TABLES.md) give the numerical results without requiring the local archive.
