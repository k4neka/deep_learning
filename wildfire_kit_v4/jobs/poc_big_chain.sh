#!/bin/bash
# Strategy A on bigger maps (1 Dec 2026): 128 x 128 cells, 600 steps per mission, strong wind.
# On 64 x 64 the high view (31 x 31) covers half the map, so knowing the wind did not help; on 128 x 128 it covers
# ~6 %, so anticipating where the fire spreads should matter. Every run starts from the best 64 x 64 models.
#
#   confwind    conf reward (v5 + confidence map), wind OBSERVED; starts from runs/v5_conf_s*_fe1 with the 2 wind
#               channels added at zero weight                                                    seeds 0 and 1
#   confblind   the same, wind NOT observed (does the wind help on a big map?)                   seeds 0 and 1
#   realwind    v6 reward (forgotten cost on the real fire), wind observed; starts from runs/v6_wind_s0_fe1
#               (finds more fires: may matter more on a big map)                                 seed 0
#   zeroshot    the 64 x 64 conf models evaluated on 128 x 128 with strong wind, no training (reference)
#
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_big_chain.sh                      # default: confwind confblind realwind zeroshot (12 jobs)
#     bash jobs/poc_big_chain.sh confwind             # only some parts
# Each training chain: fire every 2 -> 1 on the big map (2 jobs of 2 M steps, the second waits for the first).
# Big-map jobs are ~2x slower per step, so they ask for 8 h instead of 4 h.
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-confwind confblind realwind zeroshot}
BIG="--size 128 --max-steps 600 --wind --new-rate 0.03 --eval-new-rate 0.01"
CONF="--preset v5 --belief --conf-channel"

submit() {   # submit NAME DEPENDENCY ARGS...  -> prints the job id, stops the script if sbatch refuses
    local name=$1 dep=$2; shift 2
    local d=""
    [ -n "$dep" ] && d="--dependency=afterok:$dep"
    local j
    j=$(sbatch --parsable --time=08:00:00 $d --job-name="$name" jobs/exp_cpu.slurm train_poc.py "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$j"
}

need() { [ -f "$1" ] || { echo "missing $1 (needed as starting model)" >&2; exit 1; }; }

chain() {    # chain NAME "OPTIONS" SEED START_MODEL
    local name=$1 opts=$2 seed=$3 init=$4 prev="" fe out j
    need "$init"
    for fe in 2 1; do
        out=runs/big_${name}_fe${fe}
        j=$(submit "big_${name}_fe${fe}" "$prev" $opts $BIG --seed $seed --fire-every $fe --steps 2000000 --subproc \
            --init-from $init --out $out)
        echo "big $name fire every $fe: job $j${prev:+ (after $prev)}"
        prev=$j; init=$out/model.zip
    done
}

for p in $PARTS; do
    case $p in
        confwind)  for s in 0 1; do chain "confwind_s$s" "$CONF --wind-obs" $s runs/v5_conf_s${s}_fe1/model.zip; done ;;
        confblind) for s in 0 1; do chain "confblind_s$s" "$CONF" $s runs/v5_conf_s${s}_fe1/model.zip; done ;;
        realwind)  chain "realwind_s0" "--preset v6 --wind-obs" 0 runs/v6_wind_s0_fe1/model.zip ;;
        zeroshot)
            for s in 0 1; do
                m=runs/v5_conf_s${s}_fe1/model.zip; need $m
                j=$(submit "big_zeroshot_conf_s$s" "" $CONF $BIG --steps 0 --init-from $m --fire-every 1 \
                    --out runs/big_zeroshot_conf_s${s})
                echo "conf seed $s on the big map without training: job $j"
            done ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
