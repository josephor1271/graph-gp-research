#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
case "${1:-}" in qualification|evaluation) phase=$1 ;; *) echo "usage: sh panel.sh qualification|evaluation" >&2; exit 2 ;; esac
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/results/ushcn_density/mpl}"
(cd theory/station_pilot && shasum -a 256 -c SHA256SUMS)
run_arm() {
    echo "$phase $budget $1 $2"
    /usr/bin/time -p results/traffic_env/bin/python -B theory/station_pilot/run.py "$1" "$2" --full --phase "$phase" --budget "$budget" > "$out/logs/$1-$2.log" 2>&1 || { cat "$out/logs/$1-$2.log"; exit 1; }
}
for budget in 48 150 300; do
    out=results/ushcn_density/$phase/$budget
    mkdir -p "$out/logs"
    for model in IDW Poly2 Poly4 Heat Matern2; do run_arm "$model" 17; done
    for model in GRF256 GRF1024; do
        for seed in 101 127; do run_arm "$model" "$seed"; done
    done
done
