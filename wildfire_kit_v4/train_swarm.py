"""
Swarm training (2 Dec 2026): N drones, one shared policy, one shared confidence map (swarm_poc.py).

Start from a single-drone model: its weights drive every drone; the extra input (where the other drones look) starts
with zero weights, so the swarm begins exactly as N copies of the single drone and learns to coordinate.
    python train_swarm.py --preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 \
        --n-drones 3 --swarm-reward marginal --w-prox 0.3 --fire-every 1 \
        --init-from runs/big_confwind_s0_fe1/model.zip --out runs/swarm_marginal_prox
Rewards: --swarm-reward team | marginal | indep, plus --w-prox (penalty for overlapping views); --no-others hides
the other drones from the observation. Final evaluation: random, lawnmower in strips, greedy with task allocation,
the single-drone model copied to every drone ("copies", no coordination) and the trained swarm, on the same missions.

v2 options (2 Dec 2026, see swarm_poc.py; all off by default): --w-refresh (each drone's own credit for refreshing
known fire), --fire-age-obs and --others-trail (two more input channels), --critic-warmup N (first N steps train only
the value head, for a start model whose critic does not match the reward, e.g. one imitating greedy: bc_swarm.py).
--init-from accepts a model with fewer input channels than the swarm needs: the missing ones (always the last) get
zero weights. With --n-drones 1 --no-others the same evaluation compares the single-drone model with greedy.

v3 options (3 Dec 2026; off by default): --w-acc sets the reward weight of the map's IoU with the real fire at each
step (the evaluated IoU is exactly the mean of that over the mission; the presets give it 0.3 next to the proxies
fix / age / forgetting). --keep-best checks the model after each of --chunks pieces of training on --val-episodes
validation missions (training maps, seeds 3000+, sampled actions; never the test seeds 5000+) and evaluates the best
of these checkpoints at the end instead of the last one (saved as model.zip; the last one as last_model.zip).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from poc import DEFAULT_W, V3_W, V4_W, V5_W
from swarm_poc import (SwarmVecEnv, SwarmPPO, SwarmRandom, SwarmLawnmower, SwarmGreedy, evaluate_swarm)
from train_ppo import SmallCNN
from train_poc import METRICS, ALT_METRICS, FRACTION, HEADERS, ci

SWARM_METRICS = METRICS + ["overlap"]
HEADERS = dict(HEADERS, overlap="Overlap")
FRACTION = FRACTION + ("overlap",)


def _load_adding_channel(model, path, device):
    """Copy a model into `model`, which has MORE input channels (the new ones are the last): zero weights on them."""
    old = PPO.load(path, device=device)
    src, dst = old.policy.state_dict(), model.policy.state_dict()
    for name, w in src.items():
        if dst[name].shape == w.shape:
            dst[name] = w.clone()
        else:                                                     # first convolution: (out, channels, 3, 3)
            new = torch.zeros_like(dst[name])
            new[:, :w.shape[1]] = w
            dst[name] = new
    model.policy.load_state_dict(dst)
    return old


def _train_actor(model, on):
    """on=False freezes everything but the value head (critic warm-up); on=True unfreezes all."""
    for name, p in model.policy.named_parameters():
        if not (name.startswith("value_net") or name.startswith("mlp_extractor.value_net")
                or name.startswith("vf_features_extractor")):
            p.requires_grad_(on)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-drones", type=int, default=3)
    ap.add_argument("--swarm-reward", choices=["team", "marginal", "indep"], default="marginal")
    ap.add_argument("--w-prox", type=float, default=0.0, help="penalty x share of the own view another drone also covers")
    ap.add_argument("--no-others", action="store_true", help="drones do not observe where the others are")
    ap.add_argument("--team-spirit", type=float, default=0.0,
                    help="blend each drone's reward with the team mean: (1 - tau) own + tau mean (0 = own only)")
    ap.add_argument("--steps", type=int, default=3_000_000, help="drone steps (all drones together)")
    ap.add_argument("--n-worlds", type=int, default=8, help="parallel worlds (x n-drones PPO slots)")
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fire-every", type=float, default=1.0)
    ap.add_argument("--new-rate", type=float, default=0.03)
    ap.add_argument("--eval-new-rate", type=float, default=0.01)
    ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
    ap.add_argument("--test-maps", default="lake_shore,urban_interface")
    ap.add_argument("--preset", choices=["v3", "v4", "v5", "v6"], default="v5")
    ap.add_argument("--belief", action="store_true")
    ap.add_argument("--conf-channel", action="store_true")
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--wind-obs", action="store_true")
    ap.add_argument("--greedy-high", action="store_true",
                    help="also evaluate greedy and lawnmower flying at high altitude (baselines greedy_high, lawnmower_high)")
    ap.add_argument("--w-refresh", type=float, default=0.0,
                    help="each drone's own credit x the drop of the forgotten-fire value its look caused")
    ap.add_argument("--fire-age-obs", action="store_true", help="extra channel: age of the stalest known fire per block")
    ap.add_argument("--others-trail", action="store_true", help="extra channel: the other drones' recent trails")
    ap.add_argument("--w-acc", type=float, default=None, help="reward weight of the per-step IoU (preset: 0.3)")
    ap.add_argument("--w-ghost", type=float, default=0.0,
                    help="penalty x burnt-out fire still on the map, plus own credit for clearing it")
    ap.add_argument("--voronoi", type=float, default=None,
                    help="indep credit outside the drone's own Voronoi region counts x this (0 = only own region)")
    ap.add_argument("--agent-id", action="store_true", help="extra channel: the drone's index")
    ap.add_argument("--burnout", type=int, default=0,
                    help="map rule: fire nobody looked at for more than this many steps leaves the map (0 = off; 40)")
    ap.add_argument("--w-fire", type=float, default=0.0,
                    help="penalty per known fire nobody looked at for 20+ steps, own credit for refreshing one")
    ap.add_argument("--keep-best", action="store_true", help="evaluate the best validation checkpoint, not the last")
    ap.add_argument("--val-episodes", type=int, default=12, help="validation missions per check (--keep-best)")
    ap.add_argument("--chunks", type=int, default=8, help="training pieces; the model is checked after each")
    ap.add_argument("--critic-warmup", type=int, default=0,
                    help="drone steps that train only the value head before normal training (not counted in --steps)")
    ap.add_argument("--blur", type=float, default=0.0,
                    help="coarse view higher up: fire edges smeared 1 / 2 cells at medium / high with this probability")
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="single-drone (or swarm) model to start from")
    ap.add_argument("--single-model", default=None,
                    help="single-drone model for the 'copies' baseline (default: --init-from if it is one)")
    ap.add_argument("--subproc", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/swarm")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cores = len(os.sched_getaffinity(0))
    torch.set_num_threads(max(1, min(4, cores)))

    weights = dict(DEFAULT_W, **{"v3": V3_W, "v4": V4_W, "v5": V5_W, "v6": V5_W}[args.preset])
    altitude = args.preset in ("v5", "v6")
    if args.preset == "v6":
        args.belief, args.conf_channel = True, True
        weights["forget_on"] = "real"
    if args.belief:
        weights["belief"] = 1.0
    weights["blur"] = args.blur
    if args.w_acc is not None:
        weights["acc"] = args.w_acc
    core_kw = dict(size=args.size, max_steps=args.max_steps, fire_every=args.fire_every, new_rate=args.new_rate,
                   weights=weights, altitude=altitude, conf_channel=args.conf_channel, wind=args.wind,
                   wind_obs=args.wind_obs, n_drones=args.n_drones, swarm_reward=args.swarm_reward,
                   w_prox=args.w_prox, others_channel=not args.no_others, team_spirit=args.team_spirit,
                   w_refresh=args.w_refresh, fire_age_obs=args.fire_age_obs, others_trail=args.others_trail,
                   w_ghost=args.w_ghost, voronoi=args.voronoi, agent_id=args.agent_id, burnout=args.burnout,
                   w_fire=args.w_fire)
    n_extra = (0 if args.no_others else 1) + int(args.fire_age_obs) + int(args.others_trail) + int(args.agent_id)
    metrics = SWARM_METRICS + (ALT_METRICS if altitude else [])
    print(f"Swarm | {args.n_drones} drones | reward {args.swarm_reward} | overlap penalty {args.w_prox} | "
          f"others {'hidden' if args.no_others else 'observed'} | team spirit {args.team_spirit} | "
          f"refresh credit {args.w_refresh} | fire-age channel {args.fire_age_obs} | trails {args.others_trail} | "
          f"critic warm-up {args.critic_warmup} | size {args.size} | {args.max_steps} steps | "
          f"fire every {args.fire_every} | wind {'strong' if args.wind else 'light'} | weights {weights} | "
          f"worlds {args.n_worlds} x {args.n_drones} drones x {args.n_steps} | cores {cores}", flush=True)

    env = SwarmVecEnv(args.n_worlds, dict(core_kw, map_types=args.maps, end_on_loss=False), subproc=args.subproc,
                      seed=args.seed)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=args.gamma)
    policy_kwargs = dict(features_extractor_class=SmallCNN, features_extractor_kwargs=dict(features_dim=128),
                         normalize_images=False)
    ppo_kw = dict(n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=4, gamma=args.gamma,
                  gae_lambda=args.gae_lambda, learning_rate=args.lr, ent_coef=args.ent_coef)
    single = None
    if args.init_from:
        c_old = PPO.load(args.init_from, device=args.device).observation_space.shape[0]
        c_new = env.observation_space.shape[0]
        if c_old == c_new:
            model = PPO.load(args.init_from, env=env, device=args.device,
                             custom_objects=dict(policy_kwargs=policy_kwargs, **ppo_kw))
            print(f"starting from {args.init_from}", flush=True)
        elif c_old < c_new and c_old >= c_new - n_extra:
            model = PPO("CnnPolicy", env, seed=args.seed, verbose=0, device=args.device, policy_kwargs=policy_kwargs,
                        **ppo_kw)
            old = _load_adding_channel(model, args.init_from, args.device)
            if c_old == c_new - n_extra:                          # a single-drone model: also the "copies" baseline
                single = old
            print(f"starting from {args.init_from} ({c_new - c_old} new input channel(s) added with zero weights)",
                  flush=True)
        else:
            raise SystemExit(f"--init-from has {c_old} input channels, this swarm needs {c_new - n_extra} to {c_new}")
    else:
        model = PPO("CnnPolicy", env, seed=args.seed, verbose=0, device=args.device, policy_kwargs=policy_kwargs,
                    **ppo_kw)
    if args.single_model:
        single = PPO.load(args.single_model, device=args.device)
    elif single is None and args.init_from:                       # the starting model, if it is a single-drone one
        cand = PPO.load(args.init_from, device=args.device)
        if cand.observation_space.shape[0] == env.observation_space.shape[0] - n_extra:
            single = cand

    eval_kw = dict(core_kw, map_types=args.maps, new_rate=args.eval_new_rate)
    t0, log, done = time.time(), [], 0
    if args.critic_warmup > 0 and args.steps > 0:
        _train_actor(model, False)
        model.learn(args.critic_warmup, reset_num_timesteps=False)
        _train_actor(model, True)
        m = evaluate_swarm(SwarmPPO(model, True), range(2000, 2006), **eval_kw)
        print(f"[{(time.time() - t0) / 60:5.1f} min] critic warm-up {args.critic_warmup} steps done (policy unchanged)  "
              f"IoU={np.mean(m['iou']):.3f}", flush=True)
    chunk = max(args.steps // max(1, args.chunks), env.num_envs * args.n_steps)
    best, best_steps = -1.0, None
    val_seeds = range(3000, 3000 + args.val_episodes)
    while done < args.steps:
        model.learn(chunk, reset_num_timesteps=False)
        done += chunk
        model.save(os.path.join(args.out, "model"))
        m = evaluate_swarm(SwarmPPO(model, True), range(2000, 2006), **eval_kw)
        row = dict(steps=done, minutes=round((time.time() - t0) / 60, 1), **{k: float(np.mean(v)) for k, v in m.items()})
        if args.keep_best:
            torch.manual_seed(0)
            v = float(np.mean(evaluate_swarm(SwarmPPO(model, False), val_seeds, **eval_kw)["iou"]))
            row["val_iou"] = v
            if v > best:
                best, best_steps = v, done
                model.save(os.path.join(args.out, "best_model"))
            print(f"            validation IoU (sampled, {args.val_episodes} missions) {v:.3f}  best {best:.3f} "
                  f"at {best_steps} steps", flush=True)
        log.append(row)
        print(f"[{row['minutes']:5.1f} min] {done:8d} steps  IoU={row['iou']:.3f}  foci found={row['foci_found']:.2f}  "
              f"forgotten={row['forgotten']:.2f}  overlap={row['overlap']:.2f}  hover={row['hover_frac']:.2f}  "
              f"seen={row['seen_frac']:.2f}  altitude low/med/high={row['alt_low']:.2f}/{row['alt_med']:.2f}/"
              f"{row['alt_high']:.2f}  lost={row['lost']:.2f}", flush=True)
    if args.steps > 0:
        model.save(os.path.join(args.out, "model"))
        if args.keep_best and best_steps is not None:
            model.save(os.path.join(args.out, "last_model"))
            model = PPO.load(os.path.join(args.out, "best_model"), device=args.device)
            model.save(os.path.join(args.out, "model"))
            print(f"evaluating the best checkpoint: {best_steps} steps (validation IoU {best:.3f})", flush=True)
    train_min = round((time.time() - t0) / 60, 1)

    seeds = range(5000, 5000 + args.eval_episodes)
    pols = [("random", SwarmRandom()), ("lawnmower", SwarmLawnmower()), ("greedy", SwarmGreedy())]
    if args.greedy_high:
        pols += [("lawnmower_high", SwarmLawnmower(2)), ("greedy_high", SwarmGreedy(2))]
    if single is not None and args.n_drones > 1:                  # with one drone "copies" would be the model itself
        pols.append(("copies", SwarmPPO(single, True, single=True)))
    pols += [("ppo", SwarmPPO(model, True)), ("ppo_stoch", SwarmPPO(model, False))]
    final = {}
    for split, maps in [("train_maps", args.maps), ("unseen_maps", args.test_maps)]:
        kw = dict(eval_kw, map_types=maps)
        final[split] = {name: evaluate_swarm(pol, seeds, **kw) for name, pol in pols}

    bases = [b for b in ("random", "lawnmower", "greedy", "lawnmower_high", "greedy_high", "copies")
             if b in final["train_maps"]]
    head = (f"Single drone (--n-drones 1): the model and greedy / lawnmower with one drone, same missions. "
            if args.n_drones == 1 else
            f"Swarm of {args.n_drones} drones sharing one confidence map, one shared policy. Reward: "
            f"{args.swarm_reward}, overlap penalty {args.w_prox}, team spirit {args.team_spirit}, refresh credit "
            f"{args.w_refresh}, other drones {'hidden' if args.no_others else 'observed'}"
            f"{', fire-age channel' if args.fire_age_obs else ''}{', trails' if args.others_trail else ''}"
            f"{f', IoU reward weight {args.w_acc}' if args.w_acc is not None else ''}"
            f"{f', burnt-out fire penalty {args.w_ghost}' if args.w_ghost else ''}"
            f"{f', Voronoi ownership (outside x {args.voronoi})' if args.voronoi is not None else ''}"
            f"{', drone id' if args.agent_id else ''}"
            f"{f', burn-out map rule {args.burnout} steps (for every policy)' if args.burnout else ''}"
            f"{f', per-fire attention {args.w_fire}' if args.w_fire else ''}"
            f"{f', best validation checkpoint ({best_steps} steps)' if args.keep_best and best_steps else ''}. ")
    lines = [head + f"Size {args.size}, {args.max_steps} steps, fire every "
             f"{args.fire_every}, wind {'strong' if args.wind else 'light'}, new fire rate {args.eval_new_rate}, "
             f"{args.eval_episodes} missions per cell (seeds {seeds[0]}-{seeds[-1]}), mean +- 95% interval. IoU of the "
             f"shared map with the real fire. Overlap = mean share of a drone's view also covered by another drone. "
             f"Baselines: lawnmower in N strips, greedy with task allocation (each drone takes a different fire), "
             f"copies = the single-drone model on every drone (no coordination). Altitude / hover / lost are per drone.",
             ""]
    for split, res in final.items():
        lines += [f"### {split}", "", "| Policy | " + " | ".join(HEADERS[k] for k in metrics) + " |",
                  "| --- " * (len(metrics) + 1) + "|"]
        for name, r in res.items():
            lines.append(f"| {name} | " + " | ".join(f"{np.mean(r[k]):.3f} +- {ci(r[k]):.3f}" if k in FRACTION
                                                      else f"{np.mean(r[k]):.0f} +- {ci(r[k]):.0f}" for k in metrics) + " |")
        lines += ["", "Paired IoU difference (PPO - baseline, same missions; positive = PPO better):", "",
                  "| Policy | " + " | ".join(f"vs {b}" for b in bases) + " |", "| --- " * (len(bases) + 1) + "|"]
        for name in ("ppo", "ppo_stoch"):
            cells = []
            for b in bases:
                d = np.asarray(res[name]["iou"]) - np.asarray(res[b]["iou"])
                cells.append(f"{d.mean():+.3f} +- {ci(d):.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": vars(args), "train_minutes": train_min, "curve": log, "final": final,
                   "best_steps": best_steps if args.keep_best else None}, f, indent=1)


if __name__ == "__main__":
    main()
