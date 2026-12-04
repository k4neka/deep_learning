"""
Head-to-head test of several trained swarms and the greedy baselines on the SAME fresh missions (4 Dec 2026, "v4").

Why: v3 picked its two winners (v3_vor0, v3_lowlr) out of 14 runs on missions 5000-5059. Picking the best of many on
the same missions flatters the winners, so the confirmation uses missions none of them was ever scored on (default
seeds 7000-7099, 100 per map set), and reports every pairwise difference (same missions, paired 95% intervals).

    python compare_swarms.py --model vor0=runs/v3_vor0/model.zip --model lowlr=runs/v3_lowlr/model.zip \
        --model ref=runs/v2_bc_ft/model.zip --out runs/v4_confirm
Each model is run with sampled actions ("name") and with its most likely action ("name_ml"); the baselines are greedy
and lawnmower flying high and greedy at medium altitude, greedy with and without task allocation (_noclaim: every drone
goes to the stalest known fire, nobody sweeps while fire is known). All models must use the same inputs (the environment flags
below); missions run in parallel on all cores. Writes summary.md and results.json (per-mission values).
"""
import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import torch
from stable_baselines3 import PPO

from poc import DEFAULT_W, V5_W
from swarm_poc import PoCSwarm, SwarmGreedy, SwarmLawnmower, SwarmPPO

COLS = [("iou", "IoU", 3), ("iou_fire", "IoU while burning", 3), ("iou_total", "IoU whole mission", 3), ("foci_found", "Foci found", 3), ("forgotten", "Forgotten", 3), ("overlap", "Overlap", 3),
        ("seen_frac", "Map seen", 3), ("fire_age", "Fire age", 0)]
_MODELS = {}


def _policy(name, models):
    if name == "greedy_high":
        return SwarmGreedy(2)
    if name == "greedy_high_noclaim":
        return SwarmGreedy(2, claims=False)
    if name == "greedy_noclaim":
        return SwarmGreedy(1, claims=False)
    if name == "lawnmower_high":
        return SwarmLawnmower(2)
    if name == "greedy":
        return SwarmGreedy(1)
    base = name[:-3] if name.endswith("_ml") else name
    if base not in _MODELS:
        _MODELS[base] = PPO.load(models[base], device="cpu")
    return SwarmPPO(_MODELS[base], name.endswith("_ml"))


def _run(job):
    name, split, maps, seed, core_kw, models = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)                                       # sampled actions: same draw for a mission every run
    pol = _policy(name, models)
    core = PoCSwarm(**dict(core_kw, map_types=maps))
    core.reset(seed=seed)
    pol.reset(core)
    done = False
    while not done:
        _, done, _ = core.step(pol.act(core))
    return name, split, seed, {k: float(v) for k, v in core.metrics().items()}


def _ci(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path/to/model.zip (repeat)")
    ap.add_argument("--seed-start", type=int, default=7000)
    ap.add_argument("--episodes", type=int, default=100, help="missions per map set")
    ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
    ap.add_argument("--test-maps", default="lake_shore,urban_interface")
    ap.add_argument("--n-drones", type=int, default=3)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fire-every", type=float, default=1.0)
    ap.add_argument("--new-rate", type=float, default=0.01)
    ap.add_argument("--fire-age-obs", action="store_true")
    ap.add_argument("--others-trail", action="store_true")
    ap.add_argument("--agent-id", action="store_true")
    ap.add_argument("--burnout", type=int, default=0, help="burn-out map rule for every policy (0 = off)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--baselines", default="greedy_high,greedy_high_noclaim,greedy,greedy_noclaim,lawnmower_high",
                    help="greedy_high / greedy = with task allocation (claims, others sweep); *_noclaim = without")
    ap.add_argument("--skip-missing", action="store_true", help="leave out models whose file is missing (failed runs)")
    ap.add_argument("--out", default="runs/v4_confirm")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    models = dict(m.split("=", 1) for m in args.model)
    for k, p in list(models.items()):
        if not os.path.isfile(p):
            if not args.skip_missing:
                raise SystemExit(f"missing model {k}: {p}")
            print(f"leaving out {k}: {p} not found", flush=True)
            del models[k]
    # the environment of the v2/v3 swarms: preset v5 with belief, confidence channel, strong wind and wind inputs
    w = dict(DEFAULT_W, **V5_W)
    w["belief"], w["blur"] = 1.0, 0.0
    core_kw = dict(size=args.size, max_steps=args.max_steps, fire_every=args.fire_every, new_rate=args.new_rate,
                   weights=w, altitude=True, conf_channel=True, wind=True, wind_obs=True, n_drones=args.n_drones,
                   swarm_reward="indep", fire_age_obs=args.fire_age_obs, others_trail=args.others_trail,
                   agent_id=args.agent_id, burnout=args.burnout)
    n_ch = PoCSwarm(**core_kw).n_ch
    for k, p in models.items():
        c = PPO.load(p, device="cpu").observation_space.shape[0]
        if c != n_ch:
            raise SystemExit(f"model {k} has {c} input channels, these environment flags give {n_ch}")

    names = list(models) + [m + "_ml" for m in models] + args.baselines.split(",")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    splits = [("train_maps", args.maps), ("unseen_maps", args.test_maps)]
    jobs = [(nm, sp, mp, s, core_kw, models) for sp, mp in splits for nm in names for s in seeds]
    workers = args.workers or max(1, len(os.sched_getaffinity(0)) - 1)
    print(f"{len(jobs)} missions ({len(names)} policies x {len(splits)} map sets x {len(seeds)} seeds) on {workers} "
          f"workers", flush=True)
    t0 = time.time()
    res = {sp: {nm: {} for nm in names} for sp, _ in splits}
    with get_context("fork").Pool(workers) as pool:
        for k, (nm, sp, s, m) in enumerate(pool.imap_unordered(_run, jobs, chunksize=2)):
            res[sp][nm][s] = m
            if (k + 1) % 200 == 0:
                print(f"[{(time.time() - t0) / 60:5.1f} min] {k + 1}/{len(jobs)}", flush=True)
    per = {sp: {nm: {key: [res[sp][nm][s][key] for s in seeds] for key in res[sp][nm][seeds[0]]}
                for nm in names} for sp, _ in splits}

    lines = [f"Head-to-head on fresh missions (seeds {seeds[0]}-{seeds[-1]}, {len(seeds)} per map set; none of the models "
             f"was trained, selected or scored on these). {args.n_drones} drones, size {args.size}, {args.max_steps} "
             f"steps, new fire rate {args.new_rate}{f", burn-out map rule {args.burnout} steps for every policy" if args.burnout else ""}. IoU = mean per-step IoU (the main number); IoU while burning = mean over the steps with fire; IoU whole mission = all overlap / all union. name = sampled actions, name_ml = most likely action. Mean +- 95% "
             f"interval. Models: " + ", ".join(f"{k} = {p}" for k, p in models.items()) + ".", ""]
    for sp, _ in splits:
        lines += [f"### {sp}", "", "| Policy | " + " | ".join(c[1] for c in COLS) + " |",
                  "| --- |" + " --- |" * len(COLS)]
        for nm in names:
            cells = []
            for key, _, dec in COLS:
                x = per[sp][nm].get(key)
                cells.append("-" if x is None else f"{np.mean(x):.{dec}f} +- {_ci(x):.{dec}f}")
            lines.append(f"| {nm} | " + " | ".join(cells) + " |")
        lines += ["", "Paired IoU difference, row - column (same missions; positive = row better):", "",
                  "| | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
        for a in names:
            cells = []
            for b in names:
                if a == b:
                    cells.append("")
                    continue
                d = np.array(per[sp][a]["iou"]) - np.array(per[sp][b]["iou"])
                cells.append(f"{d.mean():+.3f} +- {_ci(d):.3f}")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(dict(args=vars(args), seeds=seeds, per_mission=per, minutes=round((time.time() - t0) / 60, 1)), f)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
