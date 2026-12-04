#!/bin/bash
# Overnight set, 4 Dec 2026: the tests planned in v4 plus the first fixes for what the videos showed.
# Videos of v3_vor0 / v3_lowlr vs greedy: (1) burnt-out fire stays on the map until someone looks again, so once all
# fire is out a few leftover cells make the IoU 0 for 100+ steps; (2) the drones bunch on one (big) fire and leave
# others unwatched (summed over a mission, lowlr left a known fire unvisited for 20+ steps 425 times, greedy 117).
# Fixes (swarm_poc.py): --burnout 40, a map rule for every policy (fire nobody looked at for 40+ steps leaves the map;
# a cell burns at most 40 steps), and --w-fire, a penalty per known fire nobody looked at for 20+ steps with own
# credit for the drone that goes back (counts fires, not cells). Every head-to-head also reports IoU while fire burns
# and IoU over the whole mission. Greedy is tested with task allocation (greedy_high / greedy) and without it
# (*_noclaim: every drone goes to the stalest known fire, nobody sweeps while fire is known).
#
# Tests (no training), 100 fresh missions per map set unless said otherwise:
#   confirm        v3_vor0, v3_lowlr, v2_bc_ft, every greedy, lawnmower high (seeds 7000-7099)  -> runs/v5_confirm
#   greedy_rules   v3_vor0, v3_lowlr and every greedy on the 60 missions of the v3 tables (5000-5059)
#                                                                                               -> runs/v5_greedy_rules
#   confirm_burn   as confirm, with the burn-out map rule for every policy (no retraining)       -> runs/v5_confirm_burn
# Training: 8 M steps from v3_lowlr (lr 3e-5, entropy 0.001 as v3_lowlr, best validation checkpoint, 60 test missions):
#   cont           no change (control: what 8 M more steps alone give)                         -> runs/v5_cont
#   burn           + burn-out map rule                                                         -> runs/v5_burn
#   fire           + per-fire attention 0.2                                                    -> runs/v5_fire
#   fire05         + per-fire attention 0.5                                                    -> runs/v5_fire05
#   burnfire       + both                                                                      -> runs/v5_burnfire
#   burn_vor0      from v3_vor0 (Voronoi ownership kept) + burn-out map rule                    -> runs/v5_burn_vor0
#   burnfire_vor0  from v3_vor0 (Voronoi ownership kept) + both                                 -> runs/v5_burnfire_vor0
# Final head-to-heads on other fresh missions (seeds 8000-8099), after the training jobs (even if some fail):
#   final_std      no map rule: lowlr, vor0, v5_cont, v5_fire, v5_fire05, every greedy           -> runs/v5_final_std
#   final_burn     map rule for every policy: lowlr, vor0, v5_burn, v5_burnfire, v5_burn_vor0,
#                  v5_burnfire_vor0, every greedy                                               -> runs/v5_final_burn
# Run from wildfire_kit_v4 on the VSC login node (new run names only):
#     bash jobs/poc_swarm_v5.sh                  # all 12 jobs
#     bash jobs/poc_swarm_v5.sh confirm burn     # a subset (a final waits only for training jobs submitted with it)
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-confirm greedy_rules confirm_burn cont burn fire fire05 burnfire burn_vor0 burnfire_vor0 final_std final_burn}
S0=runs/big_confwind_s0_fe1/model.zip
FT=runs/v2_bc_ft/model.zip
VOR0=runs/v3_vor0/model.zip
LOWLR=runs/v3_lowlr/model.zip
ENV="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1"
OBS="--fire-age-obs --others-trail"
BASE="$ENV $OBS --n-drones 3 --swarm-reward indep --w-prox 0.3 --w-refresh 10 --subproc --greedy-high \
      --single-model $S0 --eval-episodes 60"
TRAIN="$BASE --steps 8000000 --keep-best --chunks 16 --lr 3e-5 --ent-coef 0.001 --seed 0"
WARM="--critic-warmup 300000"                      # the reward or the map changes: let the value head catch up first
BURN="--burnout 40"

need() { for f in "$@"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done; }

submit() {   # submit NAME TIME [--after DEPENDENCY] SCRIPT ARGS...   (prints the job id on stdout)
    local name=$1 time=$2; shift 2
    local dep=""
    if [ "$1" = "--after" ]; then dep="--dependency=$2"; shift 2; fi
    local j
    j=$(sbatch --parsable --time="$time" $dep --job-name="$name" jobs/exp_cpu.slurm "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$name -> job $j${dep:+ ($dep)}" >&2
    echo "$j"
}

STD_JOBS=""; BURN_JOBS=""
train() {    # train NAME FROM GROUP ARGS...   (GROUP std or burn: which final head-to-head waits for it)
    local name=$1 from=$2 group=$3; shift 3
    need $S0 $from
    local j
    j=$(submit v5_$name 20:00:00 train_swarm.py $TRAIN "$@" --init-from $from --out runs/v5_$name)
    if [ "$group" = burn ]; then BURN_JOBS="$BURN_JOBS:$j"; else STD_JOBS="$STD_JOBS:$j"; fi
}

compare() {  # compare NAME TIME DEPENDENCY_LIST ARGS...
    local name=$1 time=$2 deps=$3; shift 3
    submit v5_$name $time ${deps:+--after afterany$deps} compare_swarms.py $OBS "$@" --out runs/v5_$name >/dev/null
}

for p in $PARTS; do
    case $p in
        confirm)       need $VOR0 $LOWLR $FT
                       compare confirm 06:00:00 "" --seed-start 7000 --episodes 100 \
                           --model vor0=$VOR0 --model lowlr=$LOWLR --model v2_bc_ft=$FT ;;
        greedy_rules)  need $VOR0 $LOWLR
                       compare greedy_rules 06:00:00 "" --seed-start 5000 --episodes 60 \
                           --model vor0=$VOR0 --model lowlr=$LOWLR ;;
        confirm_burn)  need $VOR0 $LOWLR $FT
                       compare confirm_burn 06:00:00 "" $BURN --seed-start 7000 --episodes 100 \
                           --model vor0=$VOR0 --model lowlr=$LOWLR --model v2_bc_ft=$FT ;;
        cont)          train cont $LOWLR std ;;
        burn)          train burn $LOWLR burn $BURN $WARM ;;
        fire)          train fire $LOWLR std --w-fire 0.2 $WARM ;;
        fire05)        train fire05 $LOWLR std --w-fire 0.5 $WARM ;;
        burnfire)      train burnfire $LOWLR burn $BURN --w-fire 0.2 $WARM ;;
        burn_vor0)     train burn_vor0 $VOR0 burn --voronoi 0 $BURN $WARM ;;
        burnfire_vor0) train burnfire_vor0 $VOR0 burn --voronoi 0 $BURN --w-fire 0.2 $WARM ;;
        final_std)     need $VOR0 $LOWLR
                       compare final_std 08:00:00 "$STD_JOBS" --seed-start 8000 --episodes 100 --skip-missing \
                           --model lowlr=$LOWLR --model vor0=$VOR0 --model v5_cont=runs/v5_cont/model.zip \
                           --model v5_fire=runs/v5_fire/model.zip --model v5_fire05=runs/v5_fire05/model.zip ;;
        final_burn)    need $VOR0 $LOWLR
                       compare final_burn 08:00:00 "$BURN_JOBS" $BURN --seed-start 8000 --episodes 100 --skip-missing \
                           --model lowlr=$LOWLR --model vor0=$VOR0 --model v5_burn=runs/v5_burn/model.zip \
                           --model v5_burnfire=runs/v5_burnfire/model.zip --model v5_burn_vor0=runs/v5_burn_vor0/model.zip \
                           --model v5_burnfire_vor0=runs/v5_burnfire_vor0/model.zip ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
echo "when done: for f in runs/v5_*/summary.md; do echo \"== \$f\"; cat \$f; done > v5_results.txt"
