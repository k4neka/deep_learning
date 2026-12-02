#!/bin/bash
# Does flying lower pay once higher also means coarser? (2 Dec 2026)
# With --blur p, at medium / high altitude a non-burning cell within 1 / 2 cells of fire is reported as fire with
# probability p (fat, ragged fire edges); the low view stays exact (poc.py, BLUR). Without it the confidence map makes
# the high view's noise free, so every policy, greedy included, does best high up.
# Check here (6 missions, greedy following the fire at one fixed altitude, IoU low / medium / high):
#   no blur 0.18 / 0.49 / 0.69;  blur 0.5: 0.18 / 0.40 / 0.46;  blur 1.0: 0.18 / 0.37 / 0.42
# so high stays best for a single altitude; the question is whether a mix (find high, map edges low) wins.
#
#   eval     swarm winner (runs/swarm_indep_prox_long) evaluated with blur 1.0, no training (reference)
#   swarm    the same swarm trained 3 M steps more with blur 1.0                        -> runs/blur_swarm
#   swarm05  the same with blur 0.5                                                     -> runs/blur_swarm05
#   single   the single big-map drone (runs/big_confwind_s0_fe1) trained 2 M steps with blur 1.0 -> runs/blur_single
# Run from wildfire_kit_v4 on the VSC login node (new run names only; the running jobs are not touched):
#     bash jobs/poc_blur.sh                 # all 4
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-eval swarm swarm05 single}
SW=runs/swarm_indep_prox_long/model.zip
S0=runs/big_confwind_s0_fe1/model.zip
for m in $SW $S0; do [ -f $m ] || { echo "missing $m" >&2; exit 1; }; done
BASE="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1 --seed 0 --subproc"
SWARM="--n-drones 3 --swarm-reward indep --w-prox 0.3 --single-model $S0 --init-from $SW"

submit() {   # submit NAME SCRIPT ARGS...
    local name=$1 script=$2; shift 2
    local j
    j=$(sbatch --parsable --time=08:00:00 --job-name="$name" jobs/exp_cpu.slurm $script "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$name: job $j"
}

for p in $PARTS; do
    case $p in
        eval)    submit blur_swarm_eval train_swarm.py $BASE $SWARM --blur 1.0 --steps 0 --out runs/blur_swarm_eval ;;
        swarm)   submit blur_swarm train_swarm.py $BASE $SWARM --blur 1.0 --steps 3000000 --out runs/blur_swarm ;;
        swarm05) submit blur_swarm05 train_swarm.py $BASE $SWARM --blur 0.5 --steps 3000000 --out runs/blur_swarm05 ;;
        single)  submit blur_single train_poc.py $BASE --blur 1.0 --init-from $S0 --steps 2000000 --out runs/blur_single ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
