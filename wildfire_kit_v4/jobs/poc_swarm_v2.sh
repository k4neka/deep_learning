#!/bin/bash
# Swarm v2 (2 Dec 2026): greedy flying high beat every trained swarm (runs/gh_*). The swarms find fires as well as
# greedy but forget the old ones (forgotten 0.27 vs 0.05). Most jobs CONTINUE the newest best swarm
# (runs/swarm_indep_prox_long, own reward + overlap 0.3) for 3 M more steps with one change each; one chain tries an
# imitation start. Every evaluation adds greedy / lawnmower flying high (--greedy-high).
#
# Continue the newest swarm (from runs/swarm_indep_prox_long unless said otherwise):
#   cont      same reward, 3 M more steps (control: does more training alone help?)      -> runs/v2_cont_long
#   refresh   + each drone's own credit for refreshing known fire (--w-refresh 10)        -> runs/v2_refresh
#   obs       + two inputs: age of the stalest known fire, the other drones' trails       -> runs/v2_obs
#   both      refresh + obs                                                               -> runs/v2_both
#   both_s1   refresh + obs, from runs/swarm_indep_prox_s1 (second seed)                  -> runs/v2_both_s1
# Imitation (starts from the long model's weights, then copies greedy flying high, then PPO):
#   bc        bc_swarm.py: copy greedy flying high (DAgger), with the obs inputs          -> runs/v2_bc
#             then, after it, two jobs:  evaluation of the copy alone                      -> runs/v2_bc_only
#                                        PPO from the copy (refresh + obs, critic warm-up) -> runs/v2_bc_ft
# Single drone (no training): is the single-drone model still better than greedy when greedy flies high too?
#   single    runs/big_confwind_s0_fe1 with one drone                                     -> runs/v2_single_s0
#   single1   runs/big_confwind_s1_fe1 with one drone                                     -> runs/v2_single_s1
# Run from wildfire_kit_v4 on the VSC login node (new run names only; nothing else is touched):
#     bash jobs/poc_swarm_v2.sh                 # all
#     bash jobs/poc_swarm_v2.sh single both bc  # a subset
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-single single1 cont refresh obs both both_s1 bc}
S0=runs/big_confwind_s0_fe1/model.zip
S1=runs/big_confwind_s1_fe1/model.zip
LONG=runs/swarm_indep_prox_long/model.zip
SW1=runs/swarm_indep_prox_s1/model.zip
ENV="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1"
TRAIN="$ENV --n-drones 3 --swarm-reward indep --w-prox 0.3 --steps 3000000 --subproc --greedy-high --single-model $S0"
OBS="--fire-age-obs --others-trail"
REFRESH="--w-refresh 10 --critic-warmup 200000"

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

for p in $PARTS; do
    case $p in
        single)  need $S0
                 submit v2_single_s0 04:00:00 train_swarm.py $ENV --n-drones 1 --no-others --swarm-reward indep \
                     --steps 0 --subproc --greedy-high --init-from $S0 --out runs/v2_single_s0 >/dev/null ;;
        single1) need $S1
                 submit v2_single_s1 04:00:00 train_swarm.py $ENV --n-drones 1 --no-others --swarm-reward indep \
                     --steps 0 --subproc --greedy-high --init-from $S1 --out runs/v2_single_s1 >/dev/null ;;
        cont)    need $S0 $LONG
                 submit v2_cont_long 10:00:00 train_swarm.py $TRAIN --seed 0 --init-from $LONG --out runs/v2_cont_long >/dev/null ;;
        refresh) need $S0 $LONG
                 submit v2_refresh 10:00:00 train_swarm.py $TRAIN $REFRESH --seed 0 --init-from $LONG --out runs/v2_refresh >/dev/null ;;
        obs)     need $S0 $LONG
                 submit v2_obs 10:00:00 train_swarm.py $TRAIN $OBS --seed 0 --init-from $LONG --out runs/v2_obs >/dev/null ;;
        both)    need $S0 $LONG
                 submit v2_both 10:00:00 train_swarm.py $TRAIN $OBS $REFRESH --seed 0 --init-from $LONG --out runs/v2_both >/dev/null ;;
        both_s1) need $S0 $SW1
                 submit v2_both_s1 10:00:00 train_swarm.py $TRAIN $OBS $REFRESH --seed 1 --init-from $SW1 --out runs/v2_both_s1 >/dev/null ;;
        bc)      need $S0 $LONG
                 jb=$(submit v2_bc 04:00:00 bc_swarm.py $ENV $OBS --init-from $LONG --out runs/v2_bc)
                 submit v2_bc_only 04:00:00 --after "$jb" train_swarm.py $TRAIN $OBS --steps 0 \
                     --init-from runs/v2_bc/model.zip --out runs/v2_bc_only >/dev/null
                 submit v2_bc_ft 10:00:00 --after "$jb" train_swarm.py $TRAIN $OBS --w-refresh 10 --critic-warmup 300000 \
                     --lr 1e-4 --ent-coef 0.003 --seed 0 --init-from runs/v2_bc/model.zip --out runs/v2_bc_ft >/dev/null ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
echo "when done: for f in runs/v2_*/summary.md; do echo \"== \$f\"; cat \$f; done > v2_results.txt"
