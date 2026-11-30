# Numerical qualification before opening the reserved outcomes

All 108 fixed-endpoint evaluations on January/July 2010 passed the frozen independent dense replay. The following are maximum absolute differences over both masks, both months and all arms. The final column uses the frozen scaled gradient error. The score replay also checked squared residuals, noise-inclusive marginal NLPDs, positive variances and the exact train/test indices.

| Observed | Evaluations | Mean (°C) | Variance (°C²) | Training objective | Gradient |
|---:|---:|---:|---:|---:|---:|
| 48 | 36 | 6.01e-13 | 7.22e-12 | 1.19e-12 | 1.02e-07 |
| 150 | 36 | 2.56e-12 | 2.85e-12 | 1.34e-11 | 1.88e-07 |
| 300 | 36 | 5.23e-12 | 3.51e-12 | 1.14e-10 | 1.35e-06 |

All 36 cases at 48 observations used exactly the archived station IDs. All 20 deterministic predictions at the archived fitted parameters reproduced within 1e−10 °C for means and 1e−10 °C² for variances. Larger splits retained the same targets and nested training observations. The hash manifests for the original exploratory work and PR #25 development run still verified.

An initial qualification attempt stopped in the Matérn prediction path because it referred to an optimizer result during a fixed-parameter replay. Using the supplied parameter vector corrected that path. The full 2010 panel was then repeated. The two GeneralGRF budgets remain **unqualified** comparators under the original seed-stability criteria.

This result was committed before opening the fresh snapshots. Reproduce using the pinned traffic environment and restored PR #25 run records from the [development report](../station_full/RESULTS.md).

~~~sh
sh theory/station_fresh/panel.sh qualification
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for n in 48 150 300; do
  results/traffic_env/bin/python -B theory/station_pilot/verify.py --full --phase qualification --budget "$n" || exit 1
done
~~~
