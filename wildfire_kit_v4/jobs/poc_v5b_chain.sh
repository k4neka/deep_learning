#!/bin/bash
# Strategy A v5 follow-up (30 Nov 2026): two new options for the altitude version, alone and together, plus
# training one option first and adding the other on top. All runs use the confidence channel in the observation
# (--conf-channel) so that a model trained with one option can continue with the other.
#
#   conf   fire on the map only with maximal confidence (--belief)
#   lowq   information from low altitude is worth more (--q-med 0.6 --q-high 0.2, before 0.8 / 0.4)
#   both   conf + lowq
#   base   neither option, same observation (optional reference, not in the default list)
#
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_v5b_chain.sh                       # default: conf lowq both (seeds 0, 1) + seq + eval (24 jobs)
#     bash jobs/poc_v5b_chain.sh conf lowq both        # only some parts
#
# Parts:
#   conf, lowq, both, base   fire every 4 -> 2 -> 1 from scratch, seeds 0 and 1 (3 jobs per seed)
#   seq    seed 0: the final lowq model continues with both options (fire every 2 -> 1), and the final conf model
#          continues with both options; needs lowq and conf in the same call (it waits for them)
#   eval   re-evaluates runs/v5_s0_fe1 and runs/v5_s1_fe1 (v5 without options) with the corrected metrics
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-conf lowq both seq eval}
COMMON="--preset v5 --conf-channel --new-rate 0.03 --eval-new-rate 0.01 --steps 2000000 --subproc"
declare -A LAST    # name of the final model of a chain -> its job id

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

chain() {    # chain NAME "OPTIONS" SEED FIRST_DEP INIT_MODEL "STAGES"
    local name=$1 opts=$2 seed=$3 prev=$4 prev_model=$5 stages=$6 fe out init j
    for fe in $stages; do
        out=runs/v5_${name}_fe${fe}
        init=""
        [ -n "$prev_model" ] && init="--init-from $prev_model"
        j=$(submit "v5_${name}_fe${fe}" "$prev" $opts --seed $seed --fire-every $fe $init $COMMON --out $out)
        echo "v5 $name fire every $fe: job $j${prev:+ (after $prev)}"
        prev=$j; prev_model=$out/model.zip
    done
    LAST[$name]=$prev
}

opts_of() {
    case $1 in
        conf) echo "--belief" ;;
        lowq) echo "--q-med 0.6 --q-high 0.2" ;;
        both) echo "--belief --q-med 0.6 --q-high 0.2" ;;
        base) echo "" ;;
    esac
}

for p in $PARTS; do
    case $p in
        conf|lowq|both|base)
            for seed in 0 1; do chain "${p}_s${seed}" "$(opts_of $p)" $seed "" "" "4 2 1"; done ;;
        seq)
            for first in lowq conf; do
                dep=${LAST[${first}_s0]}
                if [ -z "$dep" ]; then
                    [ -f runs/v5_${first}_s0_fe1/model.zip ] || { echo "seq needs $first in the same call (or a finished runs/v5_${first}_s0_fe1)" >&2; exit 1; }
                fi
                chain "${first}_then_both_s0" "$(opts_of both)" 0 "$dep" "runs/v5_${first}_s0_fe1/model.zip" "2 1"
            done ;;
        eval)
            for seed in 0 1; do
                j=$(submit "v5_s${seed}_fe1_eval" "" --preset v5 --steps 0 --init-from runs/v5_s${seed}_fe1/model.zip \
                    --fire-every 1 --new-rate 0.03 --eval-new-rate 0.01 --out runs/v5_s${seed}_fe1_eval)
                echo "v5 seed $seed, re-evaluation with corrected metrics: job $j"
            done ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
