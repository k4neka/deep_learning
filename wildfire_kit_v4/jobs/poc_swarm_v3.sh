#!/bin/bash
# Swarm v3 (3 Dec 2026): push the swarm PAST greedy flying high. v2_bc_ft (copy greedy flying high, then PPO) tied it:
# IoU 0.491 / 0.469 vs 0.475 / 0.457 (train / unseen), every interval including zero. Its training curve was flat and
# noisy, so every run here trains 8 M steps, keeps the best checkpoint on separate validation missions (--keep-best)
# and is tested on 60 missions instead of 30 (tighter intervals). Each run changes one thing, except "combo".
#
# Reference (no training):
#   eval60     v2_bc_ft itself on the 60 test missions                                   -> runs/v3_bc_ft_eval60
# Continue v2_bc_ft (runs/v2_bc_ft/model.zip):
#   cont       same settings as v2_bc_ft (lr 1e-4, entropy 0.003, refresh 10)            -> runs/v3_cont
#   acc        IoU reward weight 1.0 (the evaluated IoU itself; presets: 0.3)             -> runs/v3_acc
#   acc3       IoU reward weight 3.0                                                      -> runs/v3_acc3
#   lowlr      lr 3e-5, entropy 0.001 (smaller, steadier steps)                           -> runs/v3_lowlr
#   ghost      penalty 0.5 x burnt-out fire still on the map + own credit for clearing it -> runs/v3_ghost
#   marg       "marginal" reward: drones look one after another, a drone gets nothing for
#              cells another drone just updated (only one is paid for the same fire)      -> runs/v3_marg
#   vor0       Voronoi ownership: credit only for the part of the view closest to oneself -> runs/v3_vor0
#   vor25      Voronoi ownership, credit outside the own region x 0.25                    -> runs/v3_vor25
#   id         drone-index input channel (symmetry breaking with one shared network)      -> runs/v3_id
#   combo      IoU weight 1.0 + ghost 0.5 + Voronoi 0.25 + drone index                    -> runs/v3_combo
# New imitation chains with a stronger copy (6 DAgger rounds x 24 missions, 4 epochs; v2: 4 x 16, 3 epochs), each
# followed by 8 M PPO steps:
#   bc_s1      copy from runs/swarm_indep_prox_s1, PPO with IoU weight 1.0       -> runs/v3_bc_s1, runs/v3_bc_s1_ft
#   bc_strong  copy from runs/swarm_indep_prox_long, PPO with IoU weight 1.0     -> runs/v3_bc_strong, runs/v3_bc_strong_ft
#   bc_id      copy with the drone-index input (greedy hands out fires by drone order), PPO with the combo settings
#                                                                                -> runs/v3_bc_id, runs/v3_bc_id_ft
# Run from wildfire_kit_v4 on the VSC login node (new run names only):
#     bash jobs/poc_swarm_v3.sh                    # all (17 jobs)
#     bash jobs/poc_swarm_v3.sh eval60 ghost marg  # a subset
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-eval60 cont acc acc3 lowlr ghost marg vor0 vor25 id combo bc_s1 bc_strong bc_id}
S0=runs/big_confwind_s0_fe1/model.zip
FT=runs/v2_bc_ft/model.zip
LONG=runs/swarm_indep_prox_long/model.zip
SW1=runs/swarm_indep_prox_s1/model.zip
ENV="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1"
OBS="--fire-age-obs --others-trail"
BASE="$ENV $OBS --n-drones 3 --swarm-reward indep --w-prox 0.3 --w-refresh 10 --subproc --greedy-high \
      --single-model $S0 --eval-episodes 60"
TRAIN="$BASE --steps 8000000 --keep-best --chunks 16 --lr 1e-4 --ent-coef 0.003 --seed 0"
WARM="--critic-warmup 300000"                       # the reward changed: let the value head catch up first
COMBO="--w-acc 1.0 --w-ghost 0.5 --voronoi 0.25 --agent-id $WARM"
STRONG="--dagger-rounds 6 --dagger-missions 24 --epochs 4"

need() { for f in "$@"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done; }

submit() {   # submit NAME TIME [--after JOB] SCRIPT ARGS...   (prints the job id on stdout)
    local name=$1 time=$2; shift 2
    local dep=""
    if [ "$1" = "--after" ]; then dep="--dependency=afterok:$2"; shift 2; fi
    local j
    j=$(sbatch --parsable --time="$time" $dep --job-name="$name" jobs/exp_cpu.slurm "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$name -> job $j${dep:+ (after ${dep#*:})}" >&2
    echo "$j"
}

ft() {       # ft NAME EXTRA_ARGS...   8 M steps from v2_bc_ft
    local name=$1; shift
    need $S0 $FT
    submit v3_$name 16:00:00 train_swarm.py $TRAIN "$@" --init-from $FT --out runs/v3_$name >/dev/null
}

for p in $PARTS; do
    case $p in
        eval60)    need $S0 $FT
                   submit v3_bc_ft_eval60 06:00:00 train_swarm.py $BASE --steps 0 --init-from $FT \
                       --out runs/v3_bc_ft_eval60 >/dev/null ;;
        cont)      ft cont ;;
        acc)       ft acc --w-acc 1.0 $WARM ;;
        acc3)      ft acc3 --w-acc 3.0 $WARM ;;
        lowlr)     ft lowlr --lr 3e-5 --ent-coef 0.001 ;;
        ghost)     ft ghost --w-ghost 0.5 $WARM ;;
        marg)      ft marg --swarm-reward marginal $WARM ;;
        vor0)      ft vor0 --voronoi 0 $WARM ;;
        vor25)     ft vor25 --voronoi 0.25 $WARM ;;
        id)        ft id --agent-id ;;
        combo)     ft combo $COMBO ;;
        bc_s1)     need $S0 $SW1
                   jb=$(submit v3_bc_s1 06:00:00 bc_swarm.py $ENV $OBS $STRONG --seed 1 --mission-seed 20000 \
                       --init-from $SW1 --out runs/v3_bc_s1)
                   submit v3_bc_s1_ft 16:00:00 --after "$jb" train_swarm.py $TRAIN --seed 1 --w-acc 1.0 $WARM \
                       --init-from runs/v3_bc_s1/model.zip --out runs/v3_bc_s1_ft >/dev/null ;;
        bc_strong) need $S0 $LONG
                   jb=$(submit v3_bc_strong 06:00:00 bc_swarm.py $ENV $OBS $STRONG --mission-seed 30000 \
                       --init-from $LONG --out runs/v3_bc_strong)
                   submit v3_bc_strong_ft 16:00:00 --after "$jb" train_swarm.py $TRAIN --w-acc 1.0 $WARM \
                       --init-from runs/v3_bc_strong/model.zip --out runs/v3_bc_strong_ft >/dev/null ;;
        bc_id)     need $S0 $LONG
                   jb=$(submit v3_bc_id 06:00:00 bc_swarm.py $ENV $OBS --agent-id $STRONG --mission-seed 40000 \
                       --init-from $LONG --out runs/v3_bc_id)
                   submit v3_bc_id_ft 16:00:00 --after "$jb" train_swarm.py $TRAIN $COMBO \
                       --init-from runs/v3_bc_id/model.zip --out runs/v3_bc_id_ft >/dev/null ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
echo "when done: for f in runs/v3_*/summary.md; do echo \"== \$f\"; cat \$f; done > v3_results.txt"
