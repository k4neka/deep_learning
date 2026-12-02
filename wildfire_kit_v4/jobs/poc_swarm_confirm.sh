#!/bin/bash
# Confirm the swarm winner, "indep + overlap penalty" (2 Dec 2026), and try two changes:
#   s2        seed 2 (starts from runs/big_confwind_s0_fe1), so the winner has 3 seeds   -> runs/swarm_indep_prox_s2
#   s1long    seed 1 trained 3 M steps more (from runs/swarm_indep_prox_s1)             -> runs/swarm_indep_prox_s1_long
#   w06       overlap penalty 0.6 instead of 0.3 (seed 0)                                -> runs/swarm_indep_prox_w06
#   spirit    "team spirit" 0.3: each drone's reward = 0.7 own + 0.3 team mean (seed 0)  -> runs/swarm_indep_prox_spirit
#             (OpenAI Five; used with MAPPO for UAV fire teams): between our best (own) and our worst (pure team)
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_swarm_confirm.sh               # all 4
#     bash jobs/poc_swarm_confirm.sh s2 spirit     # only some
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-s2 s1long w06 spirit}
S0=runs/big_confwind_s0_fe1/model.zip
COMMON="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --n-drones 3 --fire-every 1 --steps 3000000 --subproc --swarm-reward indep"

submit() {   # submit NAME ARGS...
    local name=$1; shift
    local j
    j=$(sbatch --parsable --time=08:00:00 --job-name="$name" jobs/exp_cpu.slurm train_swarm.py "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$name: job $j"
}

for p in $PARTS; do
    case $p in
        s2)     submit swarm_indep_prox_s2 $COMMON --w-prox 0.3 --seed 2 --init-from $S0 --out runs/swarm_indep_prox_s2 ;;
        s1long) m=runs/swarm_indep_prox_s1/model.zip; [ -f $m ] || { echo "missing $m" >&2; exit 1; }
                submit swarm_indep_prox_s1_long $COMMON --w-prox 0.3 --seed 1 --init-from $m \
                    --single-model runs/big_confwind_s1_fe1/model.zip --out runs/swarm_indep_prox_s1_long ;;
        w06)    submit swarm_indep_prox_w06 $COMMON --w-prox 0.6 --seed 0 --init-from $S0 --out runs/swarm_indep_prox_w06 ;;
        spirit) submit swarm_indep_prox_spirit $COMMON --w-prox 0.3 --team-spirit 0.3 --seed 0 --init-from $S0 \
                    --out runs/swarm_indep_prox_spirit ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
