#!/bin/bash
# Swarm v4 (4 Dec 2026): confirm and build on the two v3 winners. v3_vor0 (Voronoi ownership, credit only for the
# part of the view closest to oneself) and v3_lowlr (lr 3e-5, entropy 0.001) both beat greedy flying high on train
# AND unseen maps (+0.045 / +0.048 and +0.045 / +0.046 IoU, sampled actions), and tie with each other. They were the
# best 2 of 14 runs on the same 60 missions, which flatters them; these jobs check them on fresh missions, repeat them
# with another seed, and combine the two changes.
#
# Greedy comes in two versions in every head-to-head below: with task allocation (greedy_high / greedy: a drone may
# not take a fire within 2 view radii of another drone's target, and a drone without a free fire sweeps its strip) and
# without it (*_noclaim: every drone goes to the stalest known fire, nobody sweeps while fire is known).
#
#   confirm      no training: vor0, lowlr, v2_bc_ft, greedy (both versions, high and medium) and lawnmower flying
#                high head-to-head on 100 NEW missions per map set (seeds 7000-7099)            -> runs/v4_confirm
#   greedy_rules no training: vor0, lowlr and every greedy version on the 60 test missions of all v3 summaries
#                (seeds 5000-5059), so the greedy versions line up with the earlier tables       -> runs/v4_greedy_rules
#   vor0_lowlr   continue v3_vor0 with the small learning rate (same reward), 8 M steps        -> runs/v4_vor0_lowlr
#   lowlr_vor0   continue v3_lowlr with Voronoi ownership (critic warm-up), 8 M steps         -> runs/v4_lowlr_vor0
#   both         from v2_bc_ft with both changes at once, 8 M steps                           -> runs/v4_both
#   vor0_s1      v3_vor0 again with seed 1 (is the win repeatable?)                             -> runs/v4_vor0_s1
#   lowlr_s1     v3_lowlr again with seed 1                                                     -> runs/v4_lowlr_s1
#   final        after all of the above (even if some fail): every model head-to-head on 100 other NEW missions
#                per map set (seeds 8000-8099)                                                   -> runs/v4_final
# Run from wildfire_kit_v4 on the VSC login node (new run names only):
#     bash jobs/poc_swarm_v4.sh                  # all (8 jobs; "final" waits for the training jobs)
#     bash jobs/poc_swarm_v4.sh confirm          # a subset ("final" only waits for training jobs submitted with it)
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-confirm greedy_rules vor0_lowlr lowlr_vor0 both vor0_s1 lowlr_s1 final}
S0=runs/big_confwind_s0_fe1/model.zip
FT=runs/v2_bc_ft/model.zip
VOR0=runs/v3_vor0/model.zip
LOWLR=runs/v3_lowlr/model.zip
ENV="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1"
OBS="--fire-age-obs --others-trail"
BASE="$ENV $OBS --n-drones 3 --swarm-reward indep --w-prox 0.3 --w-refresh 10 --subproc --greedy-high \
      --single-model $S0 --eval-episodes 60"
TRAIN="$BASE --steps 8000000 --keep-best --chunks 16 --lr 1e-4 --ent-coef 0.003 --seed 0"
SLOW="--lr 3e-5 --ent-coef 0.001"                  # v3_lowlr's learning settings
WARM="--critic-warmup 300000"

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

TRAINED=""   # job ids the final comparison waits for
train() {    # train NAME FROM ARGS...
    local name=$1 from=$2; shift 2
    need $S0 $from
    local j
    j=$(submit v4_$name 16:00:00 train_swarm.py $TRAIN "$@" --init-from $from --out runs/v4_$name)
    TRAINED="$TRAINED:$j"
}

for p in $PARTS; do
    case $p in
        confirm)    need $VOR0 $LOWLR $FT
                    submit v4_confirm 06:00:00 compare_swarms.py $OBS --seed-start 7000 --episodes 100 \
                        --model vor0=$VOR0 --model lowlr=$LOWLR --model v2_bc_ft=$FT --out runs/v4_confirm >/dev/null ;;
        greedy_rules) need $VOR0 $LOWLR
                    submit v4_greedy_rules 06:00:00 compare_swarms.py $OBS --seed-start 5000 --episodes 60 \
                        --model vor0=$VOR0 --model lowlr=$LOWLR --out runs/v4_greedy_rules >/dev/null ;;
        vor0_lowlr) train vor0_lowlr $VOR0 --voronoi 0 $SLOW ;;
        lowlr_vor0) train lowlr_vor0 $LOWLR --voronoi 0 $SLOW $WARM ;;
        both)       train both $FT --voronoi 0 $SLOW $WARM ;;
        vor0_s1)    train vor0_s1 $FT --voronoi 0 $WARM --seed 1 ;;
        lowlr_s1)   train lowlr_s1 $FT $SLOW --seed 1 ;;
        final)      need $VOR0 $LOWLR $FT
                    dep=""
                    [ -n "$TRAINED" ] && dep="afterany$TRAINED"
                    submit v4_final 08:00:00 ${dep:+--after $dep} compare_swarms.py $OBS --seed-start 8000 \
                        --episodes 100 --skip-missing \
                        --model vor0=$VOR0 --model lowlr=$LOWLR --model v2_bc_ft=$FT \
                        --model vor0_lowlr=runs/v4_vor0_lowlr/model.zip --model lowlr_vor0=runs/v4_lowlr_vor0/model.zip \
                        --model both=runs/v4_both/model.zip --model vor0_s1=runs/v4_vor0_s1/model.zip \
                        --model lowlr_s1=runs/v4_lowlr_s1/model.zip --out runs/v4_final >/dev/null ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
done
echo "check with: squeue --clusters=wice -u \$USER"
echo "when done: for f in runs/v4_*/summary.md; do echo \"== \$f\"; cat \$f; done > v4_results.txt"
