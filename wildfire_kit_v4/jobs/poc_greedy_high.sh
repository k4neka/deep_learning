#!/bin/bash
# Fairer baseline: greedy (and lawnmower) flying HIGH, like the trained drones (2 Dec 2026).
# Re-evaluates the best swarm models with --steps 0 (no training) on the same 30 + 30 missions and adds the baselines
# lawnmower_high and greedy_high to summary.md (the medium-altitude baselines are still reported).
#
#   long     runs/swarm_indep_prox_long      (own + overlap 0.3, seed 0 + 3 M)  -> runs/gh_indep_prox_long
#   s1       runs/swarm_indep_prox_s1        (own + overlap 0.3, seed 1)        -> runs/gh_indep_prox_s1
#   s2       runs/swarm_indep_prox_s2        (own + overlap 0.3, seed 2)        -> runs/gh_indep_prox_s2
#   w06      runs/swarm_indep_prox_w06       (own + overlap 0.6)                -> runs/gh_indep_prox_w06
#   marg     runs/swarm_marginal_s1          (marginal, no penalty, seed 1)     -> runs/gh_marginal_s1
#   team     runs/swarm_team_long            (team reward, reference)           -> runs/gh_team_long
# Run from wildfire_kit_v4 on the VSC login node (new run names only; nothing else is touched):
#     bash jobs/poc_greedy_high.sh          # all 6
#     bash jobs/poc_greedy_high.sh long w06 # a subset
set -e
cd "$(dirname "$0")/.."
PARTS=${@:-long s1 s2 w06 marg team}
S0=runs/big_confwind_s0_fe1/model.zip
BASE="--preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 --fire-every 1 --seed 0 --subproc"
EVAL="--n-drones 3 --steps 0 --greedy-high --single-model $S0"

submit() {   # submit NAME ARGS...
    local name=$1; shift
    local j
    j=$(sbatch --parsable --time=06:00:00 --job-name="$name" jobs/exp_cpu.slurm train_swarm.py "$@") || true
    j=${j%%;*}
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
        echo "sbatch refused job $name (see the message above); nothing more is submitted" >&2
        exit 1
    fi
    echo "$name -> job $j"
}

for p in $PARTS; do
    case $p in
        long) R=swarm_indep_prox_long; A="--swarm-reward indep --w-prox 0.3" ;;
        s1)   R=swarm_indep_prox_s1;   A="--swarm-reward indep --w-prox 0.3" ;;
        s2)   R=swarm_indep_prox_s2;   A="--swarm-reward indep --w-prox 0.3" ;;
        w06)  R=swarm_indep_prox_w06;  A="--swarm-reward indep --w-prox 0.6" ;;
        marg) R=swarm_marginal_s1;     A="--swarm-reward marginal --w-prox 0.0" ;;
        team) R=swarm_team_long;       A="--swarm-reward team --w-prox 0.0" ;;
        *) echo "unknown part $p" >&2; exit 1 ;;
    esac
    [ -f runs/$R/model.zip ] || { echo "missing runs/$R/model.zip" >&2; exit 1; }
    submit gh_${R#swarm_} $BASE $EVAL $A --init-from runs/$R/model.zip --out runs/gh_${R#swarm_}
done
