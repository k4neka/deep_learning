#!/bin/bash
# Strategy A swarm (2 Dec 2026): 3 drones, one shared policy, one shared confidence map, 128 x 128 map, 600 steps,
# strong wind (observed), fire every step. Every run starts from the best single-drone big-map model
# (runs/big_confwind_s0_fe1) with the "where the other drones look" channel added at zero weight, so it starts as 3
# copies of that drone. See swarm_poc.py and train_swarm.py.
#
#   team            each drone gets the whole team's gain (Julian & Kochenderfer 2019: credit for all updated cells)
#   team_prox       team + overlap penalty 0.3 (their full recipe: small proximity penalty)
#   indep           each drone paid as if it looked alone; nothing discourages overlapping (no-coordination reference)
#   indep_prox      indep + overlap penalty 0.3 (the penalty alone)
#   marginal        each drone paid only for what it added that no other drone gave this step (difference reward)
#   marginal_prox   marginal + overlap penalty 0.3 (both together)
#   marginal_blind  marginal + overlap penalty, but the drones do NOT see where the others are
#   inputs          (not a swarm) does the single big-map drone use the wind? analyze_inputs.py on
#                   runs/big_confwind_s0_fe1 and _s1: weight of each input + IoU when the wind is replaced by "no wind"
#
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_swarm_chain.sh                    # all (7 swarm jobs + 2 short input checks)
#     bash jobs/poc_swarm_chain.sh team marginal      # only some
# Each summary also evaluates random, lawnmower in strips, greedy with task allocation and "copies" (the single
# drone copied 3 times, no training) on the same 30 missions.
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-team team_prox indep indep_prox marginal marginal_prox marginal_blind inputs}
START=runs/big_confwind_s0_fe1/model.zip
[ -f "$START" ] || { echo "missing $START" >&2; exit 1; }
BASE="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --n-drones 3 --fire-every 1 --steps 3000000 --subproc --seed 0 --init-from $START"

for p in $PARTS; do
    if [ "$p" = inputs ]; then
        for s in 0 1; do
            m=runs/big_confwind_s${s}_fe1/model.zip
            j=$(sbatch --parsable --job-name="inputs_confwind_s$s" jobs/exp_cpu.slurm analyze_inputs.py $m --size 128 \
                --max-steps 600 --wind --out runs/inputs_confwind_s$s) || true
            echo "input check confwind seed $s: job ${j%%;*}"
        done
        continue
    fi
    case $p in
        team)           opts="--swarm-reward team" ;;
        team_prox)      opts="--swarm-reward team --w-prox 0.3" ;;
        indep)          opts="--swarm-reward indep" ;;
        indep_prox)     opts="--swarm-reward indep --w-prox 0.3" ;;
        marginal)       opts="--swarm-reward marginal" ;;
        marginal_prox)  opts="--swarm-reward marginal --w-prox 0.3" ;;
        marginal_blind) opts="--swarm-reward marginal --w-prox 0.3 --no-others --single-model $START" ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
    j=$(sbatch --parsable --time=08:00:00 --job-name="swarm_$p" jobs/exp_cpu.slurm train_swarm.py $BASE $opts \
        --out runs/swarm_$p) || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job swarm_$p (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "swarm $p: job $j"
done
echo "check with: squeue --clusters=wice -u \$USER"
