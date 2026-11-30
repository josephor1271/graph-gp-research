#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=results/ushcn_full
mkdir -p "$out/logs"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/$out/mpl}"
(cd theory/station_pilot && shasum -a 256 -c SHA256SUMS)
run_arm() {
    echo "$1 seed $2"
    /usr/bin/time -p results/traffic_env/bin/python -B theory/station_pilot/run.py "$1" "$2" --full \
        > "$out/logs/$1-$2.log" 2>&1 || { cat "$out/logs/$1-$2.log"; exit 1; }
}
for arm in IDW Poly2 Poly4 Heat Matern2; do run_arm "$arm" 17; done
for walks in 64 256 1024; do
    for seed in 17 39 61 83; do run_arm "GRF$walks" "$seed"; done
done
