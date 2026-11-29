#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/graph-gp-station-mpl}"
python="${GRAPH_GP_REPO:-../..}/results/traffic_env/bin/python"
shasum -a 256 -c SHA256SUMS
for model in IDW Heat Poly2 Poly4 Matern1 Matern2; do
  "$python" -B run.py "$model" 17
done
for walks in 64 256 1024; do
  for seed in 17 39; do
    "$python" -B run.py "GRF$walks" "$seed"
  done
done
