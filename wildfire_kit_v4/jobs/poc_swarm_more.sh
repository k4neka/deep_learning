#!/bin/bash
# More swarm runs (2 Dec 2026), to launch while jobs/poc_swarm_chain.sh is still queued or running:
#   long    every swarm variant trained 3 M drone steps more, starting from its own result (runs/swarm_X ->
#           runs/swarm_X_long); waits for that job (afterok) if it is still in the queue
#   seed1   every swarm variant again with seed 1, starting from the seed-1 single drone
#           (runs/big_confwind_s1_fe1) -> runs/swarm_X_s1
# Run from wildfire_kit_v4 on the VSC login node:
#     bash jobs/poc_swarm_more.sh                 # long + seed1 for all 7 variants (14 jobs)
#     bash jobs/poc_swarm_more.sh long            # only one part
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-long seed1}
VARIANTS="team team_prox indep indep_prox marginal marginal_prox marginal_blind"
COMMON="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --n-drones 3 --fire-every 1 --steps 3000000 --subproc"

opts_of() {
    case $1 in
        team)           echo "--swarm-reward team" ;;
        team_prox)      echo "--swarm-reward team --w-prox 0.3" ;;
        indep)          echo "--swarm-reward indep" ;;
        indep_prox)     echo "--swarm-reward indep --w-prox 0.3" ;;
        marginal)       echo "--swarm-reward marginal" ;;
        marginal_prox)  echo "--swarm-reward marginal --w-prox 0.3" ;;
        marginal_blind) echo "--swarm-reward marginal --w-prox 0.3 --no-others" ;;
    esac
}

submit() {   # submit NAME DEPENDENCY ARGS...
    local name=$1 dep=$2; shift 2
    local d=""
    [ -n "$dep" ] && d="--dependency=afterok:$dep"
    local j
    j=$(sbatch --parsable --time=08:00:00 $d --job-name="$name" jobs/exp_cpu.slurm train_swarm.py "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$j"
}

for part in $PARTS; do
    for v in $VARIANTS; do
        case $part in
            long)
                dep=$(squeue --clusters=wice -h -u "$USER" -n "swarm_$v" -o %i 2>/dev/null | grep -E '^[0-9]+$' | head -1 || true)
                if [ -z "$dep" ] && [ ! -f "runs/swarm_$v/model.zip" ]; then
                    echo "swarm_$v is neither queued nor finished: skipped" >&2
                    continue
                fi
                j=$(submit "swarm_${v}_long" "$dep" $COMMON $(opts_of $v) --seed 0 --init-from runs/swarm_$v/model.zip \
                    --single-model runs/big_confwind_s0_fe1/model.zip --out runs/swarm_${v}_long)
                echo "swarm $v, 3 M steps more: job $j${dep:+ (after $dep)}" ;;
            seed1)
                start=runs/big_confwind_s1_fe1/model.zip
                [ -f "$start" ] || { echo "missing $start" >&2; exit 1; }
                single=""
                [ "$v" = marginal_blind ] && single="--single-model $start"
                j=$(submit "swarm_${v}_s1" "" $COMMON $(opts_of $v) --seed 1 --init-from $start $single \
                    --out runs/swarm_${v}_s1)
                echo "swarm $v, seed 1: job $j" ;;
            *) echo "unknown part $part" >&2; exit 1 ;;
        esac
    done
done
echo "check with: squeue --clusters=wice -u \$USER"
