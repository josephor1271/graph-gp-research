# Structural census of historical graph workloads

The historical random synthetic road masks give little scope for cropping. Root degree 2 retains 96.12–97.05% of the full graph's sparse-size index, and degree 4 retains at least 99.96%. The historical synthetic regional mask splits the observed covariance into blocks of 647 and 603 observations. LargeST's verified graph and all-eligible geographic proxies show more fragmentation and regional cropping. The exact historical LargeST observation IDs are unavailable, so those component and volume counts are proxy results.

## Exact synthetic masks

The census reproduces the graph and split operations at project commit `669253bf5677f759e6bfac017c531f328092802a`, without teacher draws. It covers all three historical replicates at 5K, 10K, 25K and 50K, their shared H/M disjoint quarter masks, and the 5K replicate-1 central 12-column holdout. The graph RNG advances through the original coordinate draws before drawing diagonal edges. The original split seeds and vertex orders are retained. [Synthetic generator](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/experiment_grf_large_synthetic.py#L50-L81) · [Replicate seeds](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/experiment_learned_kernel_scaling.py#L24-L41) · [Regional mask](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/experiment_confirmatory_road.py#L102-L112)

| Mask | Root degree | Active vertices | Active sparse-size fraction | Largest observed component | Structural observed covariance entries | Targets within range |
|---|---:|---:|---:|---:|---:|---:|
| 50K random, 3 replicates | 2 | 48,887–48,911 | 96.54–96.60% | 12,499–12,500 / 12,500 | 146,672–147,510 | 12,500 / 12,500 |
| 50K random, 3 replicates | 4 | 50,000 | 100% | 12,500 / 12,500 | 503,830–505,794 | 12,500 / 12,500 |
| 5K regional | 2 | 4,468 | 88.16% | 647 / 1,250 | 15,770 | 329 / 600 |
| 5K regional | 4 | 4,729 | 93.96% | 647 / 1,250 | 51,640 | 600 / 600 |

Across all 12 random masks, the largest observed component includes all but at most two observations at degree 2 and all observations at degree 4. In the regional mask both components are nonsingleton and the sum of cubed sizes is 490,096,250 at either degree, or 25.1% of \(1{,}250^3\). The degree-2 result of 271 targets beyond four hops reproduces the reported count. [Confirmatory result](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/CONFIRMATORY_ROAD_RESULTS.md#L33-L43)

## LargeST verified inputs and mask limits

The public Kaggle release 1 per-file endpoints returned a 2,433,223-byte adjacency ZIP and the station CSV. The unpacked adjacency and CSV SHA-256 values matched the historical report. Symmetrizing the positive support and removing diagonal entries reproduces 8,600 vertices, 121,759 undirected edges, 181 components, 73 isolates and a largest component of 3,655 vertices. The original 28 km disk contains 1,227 vertices. The project archive referenced in the report is ignored and absent from this checkout. The public repository lists no Actions artifacts or release assets containing it. Exact historical mask IDs require three rows' finite/nonnegative validity bits, or just the six archived train/query ID lists. No raw traffic archive was requested. [Historical input checksums and split counts](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/LARGEST_PILOT.md) · [Pinned split rule](https://github.com/josephor1271/graph-gp-research/blob/669253bf5677f759e6bfac017c531f328092802a/experiment_largest_data.py#L88-L100) · [Official release 1 adjacency](https://www.kaggle.com/api/v1/datasets/download/liuxu77/largest/ca_rn_adj.npy?datasetVersionNumber=1) · [Official release 1 metadata](https://www.kaggle.com/api/v1/datasets/download/liuxu77/largest/ca_meta.csv?datasetVersionNumber=1)

The all-eligible proxies apply the frozen seeds, quotas and geographic mask to the verified graph, with all 8,600 vertices valid. Values below are ranges across three dates, all with 512 observations and 1,024 query vertices.

| Proxy | Root degree | Active vertices | Active sparse-size fraction | Observed components | Largest component | Observations in nonsingletons | Sum of cubed sizes | Structural covariance entries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 2 | 7,647–7,719 | 95.09–95.77% | 55–61 | 180–193 | 477–482 | 6.69–9.39M | 5,542–5,910 |
| Random | 4 | 8,119–8,162 | 98.70–98.99% | 37–40 | 199–215 | 489–491 | 10.22–12.19M | 14,264–15,160 |
| Regional | 2 | 6,680–6,727 | 78.33–79.34% | 53–64 | 140–163 | 480–481 | 5.38–6.16M | 5,870–6,064 |
| Regional | 4 | 7,359–7,437 | 85.28–86.92% | 40–44 | 143–169 | 487–490 | 5.79–7.16M | 13,650–14,012 |

The archived exact four-hop coverage counts are 972/965/966 random and 457/388/367 regional. The proxies give 970/964/965 and 457/385/366, respectively. Agreement to within three targets checks the broad geometry but leaves exact masks unresolved. At eight hops the historical random counts are bounded by their four-hop counts from below and by 981 from above, since at least 43 queries are disconnected from observations. The historical regional counts are bounded by 457–1,024, 388–1,024 and 367–1,022. For degree 2, per-date hard upper bounds on historical active vertices are 7,843/7,886/7,852 random and 7,034/6,958/6,816 regional. These bounds use the frozen ordering and published missing counts. At most \(b\) invalid vertices means the historical observations belong to the first \(512+b\) eligible candidates. Candidate neighborhood unions bound activity from above, and a missing-candidate coverage budget bounds it from below.

## Interpretation and reproduction

The CSV records the \(d\)-hop neighborhood, the \(2d\)-hop reach, the candidate structural covariance pattern and all component sizes. The sparse-size fraction is \((n_A+2e_A)/(n+2e)\), with \(e_A\) counting induced edges. It is an arithmetic-scaling diagnostic. Structural covariance entries include the diagonal and the observation pairs whose \(d\)-hop neighborhoods intersect. Particular coefficients can give zeros inside this pattern. The sum of cubed component sizes describes a block-dense cost model and does not measure sparse Cholesky fill or runtime.

The proxies and frozen synthetic masks both point to a mandatory sparse-direct comparator. Dense random training masks make local recurrence restriction nearly vacuous, while their actual observed covariance structure remains sparse. Fragmented or geographically clustered masks may support a meaningful exact component computation, but the LargeST historical value requires the actual mask IDs for confirmation.

No fit, GP solve, timing benchmark or historical-file modification was made. After unpacking the verified graph-only ZIP, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python structural_census.py` beside the original station CSV. The script verifies both pinned hashes and the regional synthetic coverage count. [Structural census script](structural_census.py) · [38-row census](structural_census.csv)
