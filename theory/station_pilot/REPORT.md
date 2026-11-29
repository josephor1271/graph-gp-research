# Midwestern USHCN interpolation, development pilot

**Poly4 improved on Poly2 across both mask types. It matched heat on random-mask RMSE to three decimals, but heat was faster to fit and gave better predictive densities.** Sparse-precision Matérn power two gave the best pooled NLPD, and heat the best pooled RMSE. These development scores come from two months on one graph. Fresh snapshots remain unscored.

## Data decision and frozen design

The ERA5 authors release an authenticated CDS retrieval recipe. The original NetCDF and a configured CDS credential were absent, and the released notebook relies on the export's first pressure-level index. Public ERA5 products alone do not verify that exact field. Used the requested USHCN fallback. NOAA archive directory inside the saved tarball is ushcn.v2.5.5.20261128. The SHA-256 manifest identifies the archived data, station metadata and format specification. This is a new real-world benchmark with its own masks and scoring conventions. [Original ERA5 preparation](../../ERA5_WIND_PREPARATION.md) · [Authors’ retrieval recipe](https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes/blob/274b7ee393ee516585552f053e9d4a9c6ad2222f/data/wind_interpolation/README.md) · [NOAA USHCN product](https://www.ncei.noaa.gov/products/land-based-station/us-historical-climatology-network) · [NOAA input directory](https://www.ncei.noaa.gov/pub/data/ushcn/v2.5/)

The graph has 144 stations, 520 undirected edges and one connected component. Both January and July 2010 had 131 eligible temperatures. Each of the four fits per deterministic arm uses 48 observations and predicts 32 validation stations. Raw TAVG avoids using homogenized or neighbor-estimated outcomes. The task is interpolation of absolute monthly mean temperatures with a common training-estimated constant mean. A clustered set of observed stations makes prediction outside its geographic footprint an extrapolation problem. Graph construction uses coordinates of all stations, including held-out stations, as appropriate to this transductive task. [Frozen protocol](PROTOCOL.md) · [Input hashes](SHA256SUMS)

## Results for model and budget review

RMSE in °C and mean marginal negative log predictive density in nats per temperature. The latter includes fitted observation noise, training-only standardization and the density transformation back to °C. IDW's constant predictive variance comes from training-only leave-one-out squared residuals. GRF averages squared errors and NLPDs across seeds before taking the RMSE square root. The two seeds score identical outcomes.

| Model | Random RMSE | Random NLPD | Clustered RMSE | Clustered NLPD |
|---|---:|---:|---:|---:|
| Spatial inverse-distance weighting | 0.990 | 1.335 | 2.782 | 5.906 |
| Poly2 | 1.012 | 1.608 | 2.676 | 2.671 |
| Poly4 | 0.896 | 1.425 | 2.552 | 2.397 |
| Exact heat | 0.896 | 1.229 | 2.457 | 2.275 |
| Sparse Matérn, power 1 | 0.860 | 1.239 | 2.594 | 2.764 |
| Sparse Matérn, power 2 | 0.891 | 1.207 | 2.480 | 2.183 |
| GeneralGRF 64 | 1.605 | 1.920 | 2.906 | 2.982 |
| GeneralGRF 256 | 1.148 | 1.517 | 2.898 | 3.177 |
| GeneralGRF 1024 | 1.094 | 1.403 | 2.903 | 3.281 |

**Development selection.** Select Matérn power 2 by pooled NLPD (1.695 vs 2.001). Among the existing polynomial models, Poly4 wins on pooled RMSE and NLPD; retain both in a benchmark that compares degree. For GRF, 256 walks/node passes the declared pooled rule: the two seeds yield RMSEs of 2.220/2.187 and NLPDs of 2.354/2.340. At 64 walks the seed spreads fail. At 1024 walks the seed NLPDs are 2.493/2.191. The largest budget itself shows substantial seed sensitivity. Furthermore, the 256-to-1024 pooled NLPD difference is only 0.005 because the mask-specific differences (+0.114 random, −0.104 clustered) cancel. Retain 256 as the **pooled-development selection only**. Mask-specific reproducibility remains open. Review the criterion before locking any fresh evaluation. These are empirical stability checks on two seeds, without an infinite-walk reference. All optimizer starts reported convergence. Per-seed table in `by_seed.csv` ([artifact manifest](../../REPRODUCTION.md))

## Where distance mattered

With random observations, every target was within four graph hops. Under clustered observations 51 targets were within four hops, 13 were five to eight hops away, and none were farther. Poly2 must return the training mean beyond four hops. Poly4 can use observations up to eight hops away. On the 13 targets in the extra reach of Poly4, RMSE changed only from 4.387 to 4.351°C, while NLPD improved from 4.668 to 3.783. Matérn power two achieved 4.167°C and 3.549 nats there. On the 51 nearer targets Poly4 reduced RMSE from 2.020 to 1.830°C. Extending reach permits a predictive signal; the larger observed mean-error improvement occurred inside the original range.

Clustered-mask RMSE by nearest observed station in km:

| Distance | Targets | Poly2 | Poly4 | Matérn power 2 |
|---|---:|---:|---:|---:|
| <100 km | 6 | 0.740 | 0.705 | 0.388 |
| 100–<200 km | 18 | 1.771 | 1.211 | 1.074 |
| ≥200 km | 40 | 3.157 | 3.113 | 3.049 |

These are descriptive comparisons of paired station-months. The two snapshots do not support precise estimates for a region, season or distance stratum. All arms by kilometers in `by_km.csv` ([artifact manifest](../../REPRODUCTION.md)) · All arms by graph hops in `by_hops.csv` ([artifact manifest](../../REPRODUCTION.md))

## Computational costs and implementation

Single-threaded CPU, float64, separate process per model and walk seed. Setup is charged once per graph/seed. Training and prediction are mean wall times over the four masks/months (and seeds for GRF). Prediction covers both means and variances at all 32 validation stations. The common raw-data read, graph and distance construction cost 43–49 ms per process in addition to the model-specific setup below. Peak resident memory is the maximum sampled process high-water mark after predictions, in MiB on macOS. It includes the Python, Torch and SciPy runtime, imports and common arrays. It cannot resolve small differences in kernel working memory. The single setup per process includes cold numerical calls and is noisy.

| Arm | Model setup ms | Train ms | Predict ms | Peak RSS MiB |
|---|---:|---:|---:|---:|
| IDW | 0.03 | 0.30 | 0.02 | 382 |
| Poly2 | 4.99 | 37.78 | 0.36 | 375 |
| Poly4 | 0.39 | 96.43 | 0.57 | 375 |
| Heat | 4.47 | 17.60 | 0.43 | 375 |
| Matérn 1 | 0.03 | 73.29 | 0.35 | 367 |
| Matérn 2 | 0.03 | 134.94 | 0.53 | 369 |
| GRF 64 | 80.46 | 37.69 | 0.19 | 379 |
| GRF 256 | 218.00 | 30.05 | 0.18 | 380 |
| GRF 1024 | 769.31 | 31.54 | 0.19 | 381 |

Poly2/4 use the existing squared Chebyshev roots and sparse recurrence. Heat uses a reusable full eigendecomposition and fits diffusion time, signal amplitude and noise. Matérn uses sparse LU of prior precision Q and posterior precision P = Q + HᵀH/ν, the determinant lemma for exact likelihood, and selected solves for predictive variance. H selects observed vertices and ν is noise variance. The Matérn optimizer uses numerical gradients and prediction refactors P; the other GPs use autograd. These timings measure the evaluated implementations. Heat diagonalization and dense GP conditioning are affordable on 144 vertices.

GeneralGRF uses the official pinned sampler and GeneralGRFKernel.forward at lengths 0–4. For this small graph its five sampled CSR matrices are converted to dense matrices for the kernel's Gram operations; conversion is charged to setup. Fit the official modulation parameters under the common exact GP likelihood. Use square test blocks and extract their diagonal for predictive variance. This preserves the official covariance while avoiding the diagonal API defect audited in Task A. Optimizer, inference and scoring follow this station protocol; these numbers are independent of official wind notebook scores.

## Reproduction and review gate

In this directory run `shasum -a 256 -c SHA256SUMS`, then `sh develop.sh`. With the same research checkout's results/traffic_env/bin/python, run `-B summarize.py` and `-B verify.py`. The fit script uses the existing hybrid pilot's common polynomial and heat helpers only. The research checkout was b1b129bde5e7a08d62567a8207cf79f1432630ef, and the Fast-Graph-GP pin was 268fff9a3724cdd480dce4b2946068d8211b4f30. Remote inputs were ushcn.tavg.latest.raw.tar.gz, ushcn-v2.5-stations.txt and readme.txt. NOAA revises the latest files; the archived bytes identify this run.

Dense replay checked all 48 development fits or IDW evaluations, including both GRF seeds and all budgets. Independent polynomial spectral evaluation, matrix-exponential heat, dense inverse Matérn, explicit sampled feature Grams and IDW reproduced predictive means to 1.8×10⁻¹² °C and observation variances to 3.9×10⁻¹³ °C² maximum absolute discrepancy. Sparse Matérn likelihoods agreed with dense covariance likelihoods to 1.3×10⁻¹³. This checks the regression calculations on these masks; the GRF reference reuses the pinned sampler. Review the geographic scope, two-month sample, pooled walk-budget criterion and cold timing definitions before authorizing fresh snapshots. The full benchmark has not run. Raw runs in `runs` ([artifact manifest](../../REPRODUCTION.md)) · [Exact replay](verify.py) · Full timing table in `cost.csv` ([artifact manifest](../../REPRODUCTION.md))
