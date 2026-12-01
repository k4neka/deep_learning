#!/bin/bash
# Training settings on the big map (1 Dec 2026), run in parallel with poc_big_chain.sh.
# Every variant changes ONE setting of big_confwind_s0 (conf reward, 128 x 128, 600 steps, strong wind observed, seed
# 0, starts from runs/v5_conf_s0_fe1 with the wind channels added, fire every 2 -> 1). The reference is
# runs/big_confwind_s0_fe1 (gamma 0.98, GAE lambda 0.95, lr 3e-4, shared CNN) from poc_big_chain.sh.
# Settings from the literature (notes 3j): Andrychowicz et al. ICLR 2021, Huang et al. ICLR blog 2022.
#
#   g99     gamma 0.99 (looks ~100 steps ahead instead of ~50; the big map needs ~130 steps to cross)
#   g995    gamma 0.995 (~200 steps)
#   lr      learning rate 1e-4 instead of 3e-4 (gentler when continuing a trained model)
#   sep     separate CNNs for the actor and the critic
#   all     gamma 0.99 + lr 1e-4 + separate CNNs + GAE lambda 0.9 (all recommendations together)
#   lam     GAE lambda 0.9 alone (optional, not in the default list)
#
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_big_tune.sh                 # default: g99 g995 lr sep all (10 jobs)
#     bash jobs/poc_big_tune.sh g99 lam         # only some
# One seed only: a difference below ~0.06 IoU is within the noise; the winner is confirmed later with more seeds.
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-g99 g995 lr sep all}
BASE="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --new-rate 0.03 --eval-new-rate 0.01 --seed 0 --steps 2000000 --subproc"
START=runs/v5_conf_s0_fe1/model.zip
[ -f "$START" ] || { echo "missing $START" >&2; exit 1; }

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

for p in $PARTS; do
    case $p in
        g99)  opts="--gamma 0.99" ;;
        g995) opts="--gamma 0.995" ;;
        lr)   opts="--lr 1e-4" ;;
        sep)  opts="--separate" ;;
        lam)  opts="--gae-lambda 0.9" ;;
        all)  opts="--gamma 0.99 --lr 1e-4 --separate --gae-lambda 0.9" ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
    prev="" init=$START
    for fe in 2 1; do
        out=runs/bigtune_${p}_fe${fe}
        j=$(submit "bigtune_${p}_fe${fe}" "$prev" $BASE $opts --fire-every $fe --init-from $init --out $out)
        echo "tune $p fire every $fe: job $j${prev:+ (after $prev)}"
        prev=$j; init=$out/model.zip
    done
done
echo "check with: squeue --clusters=wice -u \$USER"
