# LargeST California development pilot

[Development protocol](LARGEST_PROTOCOL.md) · [LargeST paper and license](https://proceedings.neurips.cc/paper_files/paper/2023/file/ee57cd73a76bd927ffca3dda1dc3b9d4-Paper-Datasets_and_Benchmarks.pdf) · [Authors' dataset release](https://www.kaggle.com/datasets/liuxu77/largest)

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
