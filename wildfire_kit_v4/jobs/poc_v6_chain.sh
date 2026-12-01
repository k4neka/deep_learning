#!/bin/bash
# Strategy A v6 (1 Dec 2026): the v5 confidence version ("conf", best so far) with the forgotten-fire cost computed
# on the REAL fire (fire not found counts as forgotten), and then WIND. See poc.py (v6) and train_poc.py --preset v6.
#
#   real        v6 = altitude + confidence map + forgotten cost on the real fire          seeds 0 and 1
#   lowq        v6 + "low is worth more" (--q-med 0.6 --q-high 0.2), retried with the fix  seed 0
#   wind        v6 + strong wind, observed by the drone (2 wind channels)                 seeds 0 and 1
#   windblind   v6 + strong wind, NOT observed (does knowing the wind help?)              seed 0
#   evalwind    the existing conf models (runs/v5_conf_s0_fe1, runs/v5_conf_s1_fe1) evaluated in strong wind
#               (reference: a model that never saw strong wind)
#
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_v6_chain.sh                      # default: real lowq wind windblind evalwind (20 jobs)
#     bash jobs/poc_v6_chain.sh real wind            # only some parts
# Each training chain: fire every 4 -> 2 -> 1 from scratch (3 jobs, each waits for the previous one).
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-real lowq wind windblind evalwind}
COMMON="--preset v6 --new-rate 0.03 --eval-new-rate 0.01 --steps 2000000 --subproc"

submit() {   # submit NAME DEPENDENCY ARGS...  -> prints the job id, stops the script if sbatch refuses
    local name=$1 dep=$2; shift 2
    local d=""
    [ -n "$dep" ] && d="--dependency=afterok:$dep"
    local j
    j=$(sbatch --parsable $d --job-name="$name" jobs/exp_cpu.slurm train_poc.py "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$j"
}

chain() {    # chain NAME "OPTIONS" SEED
    local name=$1 opts=$2 seed=$3 prev="" prev_model="" fe out init j
    for fe in 4 2 1; do
        out=runs/v6_${name}_fe${fe}
        init=""
        [ -n "$prev_model" ] && init="--init-from $prev_model"
        j=$(submit "v6_${name}_fe${fe}" "$prev" $opts --seed $seed --fire-every $fe $init $COMMON --out $out)
        echo "v6 $name fire every $fe: job $j${prev:+ (after $prev)}"
        prev=$j; prev_model=$out/model.zip
    done
}

for p in $PARTS; do
    case $p in
        real)      for seed in 0 1; do chain "real_s${seed}" "" $seed; done ;;
        lowq)      chain "lowq_s0" "--q-med 0.6 --q-high 0.2" 0 ;;
        wind)      for seed in 0 1; do chain "wind_s${seed}" "--wind --wind-obs" $seed; done ;;
        windblind) chain "windblind_s0" "--wind" 0 ;;
        evalwind)
            for seed in 0 1; do
                m=runs/v5_conf_s${seed}_fe1/model.zip
                [ -f "$m" ] || { echo "evalwind needs $m" >&2; exit 1; }
                j=$(submit "v5_conf_s${seed}_evalwind" "" --preset v6 --wind --steps 0 --init-from $m --fire-every 1 \
                    --new-rate 0.03 --eval-new-rate 0.01 --out runs/v5_conf_s${seed}_fe1_evalwind)
                echo "conf seed $seed evaluated in strong wind: job $j"
            done ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
