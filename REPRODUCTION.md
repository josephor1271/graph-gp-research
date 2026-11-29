# Replaying the exploratory results

Run commands from the repository root unless indicated. The checks below repeat the published calculations and replay archived endpoints. The two development fit drivers are listed separately at the end.

## Source and environments

The original research checkout was main at `3ce520d` plus ERA5 commit `b1b129b`. The Task A checks read the operator pilot source and its measurement JSONL directly from the Git object at `8a89675`. A single-branch or shallow clone may need the following fetch. It leaves the working tree on the research branch.

~~~sh
git fetch origin refs/pull/23/head
git cat-file -e 8a89675:evidence/operator-pilot/measurements.jsonl
~~~

Use the repository's Python 3.12 project environment for its unit tests. The pinned traffic environment is separate because the historical GRF experiment used NumPy 1.26.4. Existing installations under `results/` can be reused. For a fresh checkout, the relevant traffic setup is:

~~~sh
mkdir -p results/traffic_upstream
git clone https://github.com/MatthewZhang473/Fast-Graph-GP.git results/traffic_upstream/Fast-Graph-GP
git -C results/traffic_upstream/Fast-Graph-GP checkout 268fff9a3724cdd480dce4b2946068d8211b4f30
git clone https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes.git results/traffic_upstream/experiments
git -C results/traffic_upstream/experiments checkout 274b7ee393ee516585552f053e9d4a9c6ad2222f
python3.12 -m venv results/traffic_env
PY="$PWD/results/traffic_env/bin/python"
"$PY" -m pip install numpy==1.26.4 scipy==1.17.1 torch==2.11.0 gpytorch==1.15.2 linear_operator==0.6.1 matplotlib==3.10.8 pandas==2.2.3 networkx==3.3 osmnx==1.9.4 geopandas==0.14.4 shapely==2.0.7 tables==3.11.1 -e results/traffic_upstream/Fast-Graph-GP
~~~

The [ERA5 guide](ERA5_WIND_PREPARATION.md) adds the orbit and NetCDF packages in the existing wind environment. Unit tests use the ordinary setup in the [README](README.md).

## Frozen artifacts

[ARTIFACTS.sha256](theory/ARTIFACTS.sha256) lists the original bytes and restore paths for 45 files. The local handoff bundle `exploration-replay.tar.gz` contains those files with paths relative to the repo root. Its SHA-256 is `86a6d98ef430a65d2c62411ae9b1ddd4c9ae7406dc475b1a02b9cc081ffaf07d`. The bundle is held outside Git. To replay the historical numbers, restore it in a clean checkout, or supply matching files from the experiment archive.

~~~sh
tar -xzf /path/to/exploration-replay.tar.gz
shasum -a 256 -c theory/ARTIFACTS.sha256
~~~

| Local files | Origin and use |
|---|---|
| `results/operator_pilot/final/n{36,1000,5000}_r12/` | PR #23 road inputs for Task A/B and the hybrid patch. To regenerate in an empty results directory, use the same `experiment_learned_kernel_scaling.inputs(n,12)` with output set to `results/operator_pilot`, as in the input-only snippet below. |
| `results/traffic/heldout/` | Saved traffic data, fit checkpoints, walk matrices and score rows for the independent 12-row historical audit. The original experiment and archive provenance are in the [held-out traffic report](https://github.com/josephor1271/graph-gp-research/pull/6). |
| `theory/hybrid_pilot/results.json` | Frozen parameters, per-fit scores and measured timings from the original hybrid pilot. [Report](theory/hybrid_pilot/REPORT.md) |
| `theory/station_pilot/data/` | NOAA raw TAVG snapshot `ushcn.v2.5.5.20261128`, station list and format description. Source filenames and verification below. |
| `theory/station_pilot/runs/`, `theory/station_pilot/*.csv` | Twelve per-arm records containing the 48 development evaluations, plus five summary tables. The report retains the principal results in Git. [Station report](theory/station_pilot/REPORT.md) |

To reconstruct just the deterministic PR graph inputs in a fresh checkout, use the pinned traffic environment. The split, seeds and teacher generation are inherited from the original input function.

~~~sh
"$PY" - <<'PYCODE'
from pathlib import Path
import torch
import experiment_learned_kernel_scaling as scaling
torch.set_default_dtype(torch.float64)
scaling.OUT = Path("results/operator_pilot")
for n in (36, 1000, 5000):
    scaling.inputs(n, 12)
PYCODE
~~~

For the station data, either restore the archived bytes or obtain the following three files in an empty station data directory. NOAA updates the `latest` URL. If a hash differs, the archived snapshot is required for exact replay. [NOAA USHCN v2.5 directory](https://www.ncei.noaa.gov/pub/data/ushcn/v2.5/)

~~~sh
(cd theory/station_pilot && mkdir -p data && (
  set -e
  base=https://www.ncei.noaa.gov/pub/data/ushcn/v2.5
  curl -fL "$base/ushcn.tavg.latest.raw.tar.gz" -o data/tavg.tar.gz
  curl -fL "$base/ushcn-v2.5-stations.txt" -o data/stations.txt
  curl -fL "$base/readme.txt" -o data/readme.txt
  shasum -a 256 -c SHA256SUMS
))
~~~

## Verification without a new campaign

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/results/traffic_env/bin/python"
.venv/bin/python -B -m unittest discover -s tests -v
"$PY" -B -m unittest discover -s tests -v

"$PY" -B theory/task_a/verify_moments.py
"$PY" -B theory/task_a/verify_pinned.py
"$PY" -B theory/task_a/verify_risk.py
"$PY" -B theory/task_a/verify_pilot.py .
"$PY" -B theory/task_a/verify_diagonal.py .
for check in ring actions road archives; do
  "$PY" -B "theory/task_a/review_checks/$check.py" || exit 1
done

python3 -B theory/task_b/verify_bounds.py
python3 -B theory/task_b/verify_locality.py results/operator_pilot/final/n36_r12/laplacian_36.npz
python3 -B theory/task_b/verify_review.py
"$PY" -B theory/hybrid_pilot/reproduce.py
"$PY" -B theory/hybrid_pilot/check.py
(cd theory/station_pilot && shasum -a 256 -c SHA256SUMS)
"$PY" -B theory/station_pilot/verify.py
"$PY" -B theory/station_pilot/summarize.py
results/wind/env/bin/python -B experiment_wind_prepare.py --geometry-only
~~~

The Task B reference environment uses NumPy 2.4.3 and SciPy 1.17.1. Task A's diagonal audit deliberately exercises the failing pinned public APIs, alongside the historical paths that produced valid scores. The independent review scripts have their own reference calculations. The GRF replays in the pilot checks share the pinned sampler. All three original independent reviews and the frozen station protocol are preserved verbatim.

## Reproducing original development fits

In a separate checkout with matching inputs, the hybrid driver is `"$PY" -B theory/hybrid_pilot/pilot.py`. The station driver is `sh theory/station_pilot/develop.sh`, followed by `summarize.py` and `verify.py` as above. Both drivers write local outputs. The historical hash manifest covers the archived fits and timings, which vary across machines. Fresh station fields and a wind model fit are outside this replay.
