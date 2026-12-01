# LargeST California development pilot

[Development protocol](LARGEST_PROTOCOL.md) · [LargeST paper and license](https://proceedings.neurips.cc/paper_files/paper/2023/file/ee57cd73a76bd927ffca3dda1dc3b9d4-Paper-Datasets_and_Benchmarks.pdf) · [Authors' dataset release](https://www.kaggle.com/datasets/liuxu77/largest)

## Decision

The development pilot does not support moving Poly2 to reserved assessment on LargeST under these observation masks. Its speed advantage over official J3 transferred to all three random splits, where Poly2 took 0.37–0.51× the standalone time and 0.39–0.53× the amortized time. It was within 1% of J3's RMSE on all three. The regional J3 walk budget was much cheaper and Poly2 was faster on two of the three splits.

Both exact sparse-precision Matérn powers beat Poly2 on both RMSE and total time in every paired split. Matérn-1 took 8.0–13.1 seconds versus 28.4–57.8 for Poly2. Poly2's RMSE was 1.1–9.4% higher. Its RMSE improved on the training mean in all six splits, by 10.0–22.1% on random masks and 0.4–2.2% on regional masks. Geographic IDW beat Poly2 in all six and was the best measured method on all three regional masks and weekend random. IDW fit-and-predict time was under 3 ms once the shared data were loaded.

For random observations, 52–59 of 1,024 targets were outside Poly2's four-hop range. Of these, 43–50 were in components with no training sensor. Regionally, 567–657 targets were outside four hops even though every target's connected component had at least one observation. Poly2 reverted to the training mean on the out-of-range cases. The regional result isolates a coverage limitation in this mask. It does not establish that geometry alone explains the model ranking. If an assessment is approved, IDW and exact sparse Matérn should remain primary comparators.

## Data provenance and graph

The Kaggle version 1 per-file GET endpoints supplied the original station CSV, adjacency and 2019 raw flow. The graph and flow responses were individual ZIP members, and metadata was a CSV. The compressed traffic transfer was about 1.4 GiB and its expanded HDF file was 7,233,256,952 bytes. The pilot selected just three rows out of the 105,120 five-minute records in the `/t` table. The time labels were used as stored with no time-zone conversion. All 8,600 station IDs were unique and matched the traffic columns. ID2 was exactly the adjacency row order 0–8,599. The metadata coordinates were finite.

The paper constructs weights from thresholded Gaussian similarities of OSRM shortest driving distances on OpenStreetMap, querying sensors within 4 km geodesic distance and pruning similarities below 0.01. The released weights are used directly. There are 201,363 off-diagonal directed nonzeros and 8,600 diagonal nonzeros. Of the off-diagonal entries, 42,155 lack a reverse arc, and the off-diagonal difference matrix has 242,638 nonzeros. Original off-diagonal weights span 0.0100018–0.9999999. The directed graph has 355 strongly connected components after removing the diagonal.

Removing the diagonal and averaging with the transpose yields 243,518 symmetric off-diagonal nonzeros (121,759 undirected edges), spanning 0.00500092–0.9999999. The symmetrized graph has 181 components. The largest contains 3,655 sensors, and 73 are isolated. The same symmetric normalized Laplacian is used by all graph models. Its block structure limits graph-mediated transfer across components. Geographic IDW can borrow across components. The normalized Laplacian row of each isolated node is zero.

| Development time as recorded | Nonfinite | Negative | Finite zeros | Median flow |
|---|---:|---:|---:|---:|
| 2019-01-15 08:00 | 189 | 0 | 21 | 292 |
| 2019-04-17 02:00 | 129 | 0 | 429 | 36 |
| 2019-07-21 13:00 | 118 | 0 | 13 | 339 |

The data are CC BY-NC 4.0 according to the authors and Kaggle release metadata. The authors distribute their code under MIT. Source data, extracted snapshots, walk banks and measurement logs remain in ignored local storage.

| Local source file | SHA-256 |
|---|---|
| ca_meta.csv | `57c5edb5e6f1d1802440426f2bd07f54d812859135989c740ab96b1448b087ee` |
| ca_rn_adj.npy | `4ff444b34f2280c9c9be22c5cc2bc62ec16cc13c09b24b3c9b02975a38805fbe` |
| ca_his_raw_2019.h5 | `6f93dfdc54614179300eb0c974367fda8a34d2d63ebe1d9f134864c1d288072a` |

## Matérn gradient options

For the exact likelihood, the expensive derivative terms are traces of the form tr(Q⁻¹ ∂Q) and tr(P⁻¹ ∂P), where P is the posterior precision. Because the derivative matrices share the precision sparsity pattern, Takahashi selected inversion can supply the inverse entries needed for those traces. The likelihood quadratic derivative uses the solved posterior mean. SparseInverseSubset.jl is an available selected-inversion implementation. CHOLMOD supplies sparse Cholesky, log determinants and symbolic analysis through scikit-sparse. Forming the full inverse with its convenience interface would expand the work. No existing drop-in fitter for this repository's exact likelihood and both powers was established. The pilot retains SuperLU and charges measured finite-difference work. [Selected-inversion derivative](https://arxiv.org/abs/1911.00685) · [SparseInverseSubset.jl](https://github.com/ElOceanografo/SparseInverseSubset.jl) · [CHOLMOD documentation](https://scikit-sparse.readthedocs.io/en/stable/cholmod.html)

## Numerical qualification and frozen walk counts

The three deterministic operators and both selected J3 banks passed the original two-state, three-seed numerical gates at 32 trace probes and 16 Lanczos iterations. Across those selected settings the largest per-observation NLL error was 0.018529, the largest normalized mean error was 0.000251, and the largest relative solve residual was 8.78e-5. Each selected operator passed a sparse objective/backward and posterior at 512 observed nodes and the full random test split on all 8,600 graph nodes. The largest independent dense-reference error over both precision powers, including central gradients, was 7.29e-12.

| Mask | Worst W128 RMSE excess vs W1024 | Worst W512 excess | Frozen J3 walks |
|---|---:|---:|---:|
| Random | 10.596% | 1.028% | 1,024 |
| Regional | 0.139% | 0.156% | 128 |

This screen used two bank seeds and two snapshots at the common initialization. The 1% gate rejected both cheaper counts for random masks. The 128-walk regional count qualified under this screen. Regions with little graph-mediated signal can yield stable global RMSE even when walk estimates vary locally. This result does not qualify W128 for other masks or establish fitted accuracy stability over training seeds. Each fitted J3 comparison uses one seed. Walk sampling at that seed took 0.92, 2.67 and 4.83 seconds for 128, 512 and 1,024 walks respectively.

## Reproduction

Use the pinned project traffic environment from [PR #27](SCALABLE_ROAD_RESULTS.md) (CPU float64, four Torch threads, PyTables 3.11.1 for HDF). Run from the repository root. The following download commands request only the three consumed members. Verify the unpacked inputs against the hashes above.

```sh
out=results/largest
source_dir="$out/source"
mkdir -p "$source_dir"
base=https://www.kaggle.com/api/v1/datasets/download/liuxu77/largest
curl -fLSs "$base/ca_meta.csv?datasetVersionNumber=1" -o "$source_dir/ca_meta.csv"
curl -fLSs "$base/ca_rn_adj.npy?datasetVersionNumber=1" -o "$source_dir/ca_rn_adj.zip"
curl -fLSs "$base/ca_his_raw_2019.h5?datasetVersionNumber=1" -o "$source_dir/ca_raw_2019.zip"
unzip "$source_dir/ca_rn_adj.zip" ca_rn_adj.npy -d "$source_dir"
unzip "$source_dir/ca_raw_2019.zip" ca_his_raw_2019.h5 -d "$source_dir"
export OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
py=results/traffic_env/bin/python
"$py" -B experiment_largest_data.py
for seed in 31 32; do
  "$py" -B experiment_largest_pilot.py bank "$seed"
done
"$py" -B experiment_largest_pilot.py qualify
shasum -a 256 "$out/qualification.json"
# Use the archived qualification.json for exact replay if floating point differs.
# Restore launch.sh from the handoff into the clean results/largest directory.
bash "$out/launch.sh"
"$py" -B -m unittest discover -s tests -v
```

The frozen qualification hash and selected budgets are in [LARGEST_SELECTION.json](LARGEST_SELECTION.json). The pilot checks that hash before scoring. The independent verification and table scripts are also in the handoff. No additional year or assessment snapshot is required for a development replay.

## Validation and limitations

All 48 cases completed. The largest fitted observation-system residual was 9.67e-5 and the largest parent-process RSS was 785.4 MiB. The largest Laplacian eigenvalue from the separate sparse check was 2.0000. The split audit independently expanded four graph hops and verified all reported coverage counts and pairing. Both nine-test suites passed in the traffic and project environments. PRs #28 and #27 were merged in that order, and the merged tree agreed with the tested combined tree. The initial scoring launch hit a missing import before fitting ten cases. They were rerun after the import repair under the same frozen settings, with the original logs retained. No numerical or walk-count criteria changed.

Timings come from single serial fits on one host. Wall-clock logs show a host pause during the campaign, and relative timing can vary with host load. The Matérn advantage held in every paired split. The measured finite-difference gradient share was 85.5–85.8%. Memory reports cover the fit process and exclude sampler children during separate preprocessing. Scores describe three development snapshots, one regional disk, one observation count and one bank per fitted J3 arm. The full graph and raw missingness can behave differently in other layouts or periods. Reserved assessment snapshots were not loaded or scored.

The ignored handoff archive is `results/largest/handoff.tar.gz`. It contains 121 checksummed diagnostic, result and reproduction files. It excludes source data and walk banks. SHA-256 of the archive is `36d749bea9acc35b9ab7fbe5b7965611b920259bf133d3299effebaee18674d6`. Run `shasum -a 256 -c SHA256SUMS` from the unpacked directory. The manifest SHA-256 is `426101dcefac1e4544415d438b3901850251616c7a0a10dd8b314628dc40d469`.

## Paired pilot scores

Cells give flow RMSE / standalone seconds. The split number follows the chronological development rows above. The coverage column counts targets more than four graph hops from observations.

| Split | Outside range | Mean | IDW | Poly2 | J3 | Heat6 | HeatWide | M1 | M2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 random | 52/1024 | 170.22 / 0.00 | 132.36 / 0.00 | 136.41 / 57.78 | 152.98 / 113.14 | 150.76 / 72.29 | 134.69 / 264.55 | 130.12 / 8.86 | 131.30 / 28.29 |
| 1 regional | 567/1024 | 237.45 / 0.00 | 151.00 / 0.00 | 232.22 / 29.64 | 237.42 / 39.21 | 235.49 / 42.22 | 230.48 / 150.84 | 212.31 / 8.45 | 223.52 / 17.72 |
| 2 random | 59/1024 | 39.09 / 0.00 | 34.92 / 0.00 | 35.16 / 28.35 | 34.87 / 76.70 | 36.13 / 41.89 | 34.44 / 115.63 | 33.13 / 13.10 | 33.36 / 19.30 |
| 2 regional | 636/1024 | 70.42 / 0.00 | 58.96 / 0.00 | 70.11 / 44.05 | 70.41 / 40.52 | 70.26 / 43.81 | 70.03 / 126.93 | 69.37 / 9.28 | 69.84 / 29.20 |
| 3 random | 58/1024 | 156.99 / 0.00 | 116.43 / 0.00 | 122.32 / 31.68 | 137.41 / 70.26 | 137.87 / 45.76 | 121.02 / 163.62 | 120.03 / 8.36 | 120.73 / 23.72 |
| 3 regional | 657/1024 | 187.82 / 0.00 | 137.48 / 0.00 | 185.24 / 33.61 | 187.81 / 46.66 | 186.90 / 53.95 | 184.33 / 179.97 | 173.13 / 7.98 | 180.09 / 19.90 |

## Paired Poly2 differences

Positive relative RMSE favors the comparator. Runtime ratios below one favor Poly2.

| Split | Comparator | Relative Δ RMSE | Standalone ratio | Amortized ratio |
|---|---|---|---|---|
| 1 random | Mean | -19.9% | 2.98e+06 | 2.98e+06 |
| 1 random | IDW | +3.1% | 4e+04 | 4e+04 |
| 1 random | J3 | -10.8% | 0.511 | 0.533 |
| 1 random | Heat6 | -9.5% | 0.799 | 0.799 |
| 1 random | HeatWide | +1.3% | 0.218 | 0.218 |
| 1 random | M1 | +4.8% | 6.52 | 6.52 |
| 1 random | M2 | +3.9% | 2.04 | 2.04 |
| 1 regional | Mean | -2.2% | 1.47e+06 | 1.47e+06 |
| 1 regional | IDW | +53.8% | 2.5e+04 | 2.5e+04 |
| 1 regional | J3 | -2.2% | 0.756 | 0.774 |
| 1 regional | Heat6 | -1.4% | 0.702 | 0.702 |
| 1 regional | HeatWide | +0.8% | 0.197 | 0.197 |
| 1 regional | M1 | +9.4% | 3.51 | 3.51 |
| 1 regional | M2 | +3.9% | 1.67 | 1.67 |
| 2 random | Mean | -10.0% | 1.91e+06 | 1.91e+06 |
| 2 random | IDW | +0.7% | 9.72e+03 | 9.72e+03 |
| 2 random | J3 | +0.8% | 0.37 | 0.395 |
| 2 random | Heat6 | -2.7% | 0.677 | 0.677 |
| 2 random | HeatWide | +2.1% | 0.245 | 0.245 |
| 2 random | M1 | +6.1% | 2.16 | 2.16 |
| 2 random | M2 | +5.4% | 1.47 | 1.47 |
| 2 regional | Mean | -0.4% | 2.91e+06 | 2.91e+06 |
| 2 regional | IDW | +18.9% | 6.59e+04 | 6.59e+04 |
| 2 regional | J3 | -0.4% | 1.09 | 1.11 |
| 2 regional | Heat6 | -0.2% | 1.01 | 1.01 |
| 2 regional | HeatWide | +0.1% | 0.347 | 0.347 |
| 2 regional | M1 | +1.1% | 4.74 | 4.74 |
| 2 regional | M2 | +0.4% | 1.51 | 1.51 |
| 3 random | Mean | -22.1% | 1.79e+06 | 1.79e+06 |
| 3 random | IDW | +5.1% | 3.74e+04 | 3.74e+04 |
| 3 random | J3 | -11.0% | 0.451 | 0.484 |
| 3 random | Heat6 | -11.3% | 0.692 | 0.692 |
| 3 random | HeatWide | +1.1% | 0.194 | 0.194 |
| 3 random | M1 | +1.9% | 3.79 | 3.79 |
| 3 random | M2 | +1.3% | 1.34 | 1.34 |
| 3 regional | Mean | -1.4% | 2.82e+06 | 2.82e+06 |
| 3 regional | IDW | +34.7% | 2.39e+04 | 2.39e+04 |
| 3 regional | J3 | -1.4% | 0.72 | 0.735 |
| 3 regional | Heat6 | -0.9% | 0.623 | 0.623 |
| 3 regional | HeatWide | +0.5% | 0.187 | 0.187 |
| 3 regional | M1 | +7.0% | 4.21 | 4.21 |
| 3 regional | M2 | +2.9% | 1.69 | 1.69 |

## Per-case numerical and cost ledger

Time is seconds. CG gives the training iteration range and cold prediction count. Precision rows instead show gradient share and posterior factor nonzeros.

| Split | Arm | MAE | RMSE covered | RMSE outside | Setup | Bank | Train | Predict | Amortized | NLL | Residual | RSS MiB | CG | Grad / fill |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 random | Mean | 142.94 | 167.60 | 213.40 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 401 | — | — |
| 1 random | IDW | 101.10 | 133.51 | 108.62 | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 0.0014 | — | — | 402 | — | — |
| 1 random | Poly2 | 107.91 | 131.02 | 213.40 | 0.7960 | 0.0000 | 56.6379 | 0.3441 | 57.7780 | 1.30881 | 7.32e-05 | 580 | 17–22 / 21 | — |
| 1 random | J3 | 125.84 | 149.06 | 213.40 | 0.4634 | 4.8346 | 107.5252 | 0.3162 | 108.3047 | 1.38229 | 5.10e-05 | 785 | 17–26 / 14 | — |
| 1 random | Heat6 | 123.96 | 146.66 | 213.40 | 0.6323 | 0.0000 | 71.4850 | 0.1719 | 72.2892 | 1.35500 | 1.32e-05 | 541 | 17–17 / 11 | — |
| 1 random | HeatWide | 106.06 | 129.14 | 213.41 | 0.6377 | 0.0000 | 262.5359 | 1.3795 | 264.5531 | 1.29774 | 7.40e-05 | 667 | 17–22 / 21 | — |
| 1 random | M1 | 101.19 | 124.35 | 210.70 | 0.0000 | 0.0000 | 8.8418 | 0.0164 | 8.8581 | 1.27810 | 3.19e-12 | 485 | — | 85.8% / 471,558 |
| 1 random | M2 | 102.33 | 125.55 | 211.83 | 0.0000 | 0.0000 | 28.1975 | 0.0944 | 28.2920 | 1.28347 | 2.58e-14 | 561 | — | 85.7% / 1,072,009 |
| 1 regional | Mean | 206.75 | 230.45 | 242.94 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 396 | — | — |
| 1 regional | IDW | 119.19 | 141.61 | 158.16 | 0.0000 | 0.0000 | 0.0000 | 0.0012 | 0.0012 | — | — | 406 | — | — |
| 1 regional | Poly2 | 201.04 | 218.19 | 242.94 | 0.5101 | 0.0000 | 28.9978 | 0.1355 | 29.6434 | 1.31242 | 6.55e-05 | 536 | 17–22 / 19 | — |
| 1 regional | J3 | 206.73 | 230.38 | 242.94 | 0.3862 | 0.9189 | 37.7830 | 0.1170 | 38.2862 | 1.41902 | 4.29e-06 | 561 | 17–36 / 11 | — |
| 1 regional | Heat6 | 204.80 | 225.92 | 242.94 | 0.3852 | 0.0000 | 41.7093 | 0.1226 | 42.2171 | 1.35879 | 4.29e-05 | 546 | 17–17 / 11 | — |
| 1 regional | HeatWide | 199.07 | 214.06 | 242.90 | 0.4013 | 0.0000 | 149.5797 | 0.8612 | 150.8422 | 1.30403 | 8.34e-05 | 624 | 17–21 / 20 | — |
| 1 regional | M1 | 180.07 | 185.81 | 231.47 | 0.0000 | 0.0000 | 8.4380 | 0.0166 | 8.4547 | 1.30547 | 3.35e-12 | 482 | — | 85.7% / 471,558 |
| 1 regional | M2 | 191.50 | 199.78 | 240.96 | 0.0000 | 0.0000 | 17.6601 | 0.0588 | 17.7190 | 1.30194 | 4.47e-15 | 570 | — | 85.5% / 1,070,315 |
| 2 random | Mean | 28.15 | 39.51 | 31.33 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 403 | — | — |
| 2 random | IDW | 21.97 | 35.33 | 27.43 | 0.0000 | 0.0000 | 0.0000 | 0.0029 | 0.0029 | — | — | 399 | — | — |
| 2 random | Poly2 | 24.67 | 35.38 | 31.33 | 0.3860 | 0.0000 | 27.8858 | 0.0815 | 28.3533 | 1.40534 | 4.28e-05 | 543 | 17–17 / 11 | — |
| 2 random | J3 | 23.80 | 35.08 | 31.33 | 0.3910 | 4.8346 | 71.0941 | 0.3832 | 71.8684 | 1.27276 | 7.11e-05 | 656 | 17–30 / 30 | — |
| 2 random | Heat6 | 25.55 | 36.40 | 31.33 | 0.3868 | 0.0000 | 41.3808 | 0.1261 | 41.8936 | 1.40435 | 3.21e-06 | 527 | 17–17 / 11 | — |
| 2 random | HeatWide | 23.94 | 34.62 | 31.33 | 0.3872 | 0.0000 | 114.8109 | 0.4303 | 115.6284 | 1.40161 | 9.67e-05 | 566 | 17–17 / 12 | — |
| 2 random | M1 | 22.43 | 33.26 | 30.95 | 0.0000 | 0.0000 | 13.0806 | 0.0173 | 13.0979 | 1.37429 | 1.73e-15 | 483 | — | 85.7% / 471,568 |
| 2 random | M2 | 22.70 | 33.51 | 30.91 | 0.0000 | 0.0000 | 19.2393 | 0.0595 | 19.2987 | 1.37453 | 1.21e-13 | 577 | — | 85.7% / 1,158,458 |
| 2 regional | Mean | 48.34 | 55.12 | 78.30 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 401 | — | — |
| 2 regional | IDW | 34.84 | 42.00 | 67.23 | 0.0000 | 0.0000 | 0.0000 | 0.0007 | 0.0007 | — | — | 397 | — | — |
| 2 regional | Poly2 | 47.82 | 54.07 | 78.30 | 0.9547 | 0.0000 | 42.9905 | 0.1040 | 44.0492 | 1.38197 | 5.00e-05 | 566 | 17–17 / 14 | — |
| 2 regional | J3 | 48.32 | 55.07 | 78.30 | 0.6274 | 0.9189 | 38.8622 | 0.1151 | 39.6047 | 1.41247 | 1.65e-05 | 596 | 17–38 / 11 | — |
| 2 regional | Heat6 | 48.06 | 54.58 | 78.30 | 0.3766 | 0.0000 | 43.3116 | 0.1251 | 43.8133 | 1.38942 | 1.03e-05 | 581 | 17–17 / 11 | — |
| 2 regional | HeatWide | 47.67 | 53.78 | 78.30 | 0.5243 | 0.0000 | 125.8984 | 0.5097 | 126.9324 | 1.37866 | 4.85e-05 | 615 | 17–17 / 15 | — |
| 2 regional | M1 | 46.57 | 52.09 | 78.05 | 0.0000 | 0.0000 | 9.2670 | 0.0173 | 9.2843 | 1.37824 | 3.55e-12 | 486 | — | 85.7% / 471,559 |
| 2 regional | M2 | 47.33 | 53.19 | 78.28 | 0.0000 | 0.0000 | 29.1358 | 0.0602 | 29.1961 | 1.37817 | 3.36e-12 | 582 | — | 85.7% / 1,070,221 |
| 3 random | Mean | 131.61 | 153.97 | 200.73 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 400 | — | — |
| 3 random | IDW | 87.01 | 116.34 | 117.85 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0008 | — | — | 407 | — | — |
| 3 random | Poly2 | 96.29 | 115.93 | 200.73 | 0.5099 | 0.0000 | 31.0234 | 0.1485 | 31.6817 | 1.30562 | 8.06e-05 | 561 | 17–21 / 21 | — |
| 3 random | J3 | 112.42 | 132.65 | 200.73 | 0.5693 | 4.8346 | 64.5980 | 0.2557 | 65.4230 | 1.38065 | 8.09e-05 | 740 | 17–24 / 15 | — |
| 3 random | Heat6 | 113.40 | 133.16 | 200.73 | 0.5485 | 0.0000 | 45.0688 | 0.1409 | 45.7582 | 1.35524 | 4.82e-06 | 575 | 17–17 / 11 | — |
| 3 random | HeatWide | 95.14 | 114.48 | 200.73 | 0.5310 | 0.0000 | 162.1677 | 0.9172 | 163.6159 | 1.29709 | 7.33e-05 | 627 | 17–21 / 21 | — |
| 3 random | M1 | 93.44 | 113.38 | 200.69 | 0.0000 | 0.0000 | 8.3415 | 0.0183 | 8.3598 | 1.28017 | 4.91e-12 | 487 | — | 85.8% / 471,562 |
| 3 random | M2 | 94.14 | 114.15 | 200.73 | 0.0000 | 0.0000 | 23.6606 | 0.0610 | 23.7217 | 1.28668 | 1.22e-14 | 590 | — | 85.8% / 1,070,418 |
| 3 regional | Mean | 161.74 | 194.19 | 184.17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 407 | — | — |
| 3 regional | IDW | 105.30 | 126.24 | 143.37 | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 0.0014 | — | — | 404 | — | — |
| 3 regional | Poly2 | 159.02 | 187.13 | 184.17 | 0.5493 | 0.0000 | 32.8988 | 0.1636 | 33.6117 | 1.31261 | 7.47e-05 | 538 | 17–21 / 20 | — |
| 3 regional | J3 | 161.73 | 194.16 | 184.17 | 0.5625 | 0.9189 | 45.0411 | 0.1333 | 45.7370 | 1.41873 | 8.34e-06 | 618 | 17–38 / 11 | — |
| 3 regional | Heat6 | 160.83 | 191.68 | 184.17 | 0.5482 | 0.0000 | 53.2531 | 0.1515 | 53.9528 | 1.35458 | 8.29e-06 | 573 | 17–17 / 11 | — |
| 3 regional | HeatWide | 157.97 | 184.65 | 184.15 | 0.5262 | 0.0000 | 178.5590 | 0.8864 | 179.9716 | 1.30491 | 6.38e-05 | 622 | 17–21 / 21 | — |
| 3 regional | M1 | 146.29 | 164.05 | 178.00 | 0.0000 | 0.0000 | 7.9599 | 0.0168 | 7.9767 | 1.29137 | 2.97e-12 | 462 | — | 85.7% / 471,562 |
| 3 regional | M2 | 153.44 | 174.53 | 183.12 | 0.0000 | 0.0000 | 19.8425 | 0.0556 | 19.8980 | 1.29225 | 4.01e-15 | 536 | — | 85.7% / 1,070,279 |
