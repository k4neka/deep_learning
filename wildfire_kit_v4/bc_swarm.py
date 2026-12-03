"""
Imitation start for the swarm (2 Dec 2026, "v2"): teach the shared policy to copy greedy flying high, then let PPO
improve it (train_swarm.py --init-from <this model> --critic-warmup ...).

Why: greedy flying high (each drone takes a different known fire, the one seen longest ago) beat every trained
swarm, while the swarms find fires as well as greedy but forget the old ones. Starting PPO from a copy of greedy means
RL does not have to discover task allocation by itself; it only has to improve on it (behaviour cloning + RL, e.g.
Rajeswaran et al. 2018; AlphaStar, Vinyals et al. 2019).

How (DAgger, Ross et al. 2011): round 0 records missions flown by greedy (its action for every drone at every step).
Later rounds let the network fly (sampled actions, mixed with greedy with probability beta) and still record
greedy's action in the states the network reaches, so it learns to recover from its own mistakes. After every
round the network is trained on everything recorded so far (cross-entropy on greedy's actions).
Greedy's targets depend on the whole map and on drone order, which the network only sees through its channels, so
the copy is not exact; the accuracy is printed.

    python bc_swarm.py --preset v5 --belief --conf-channel --wind --wind-obs --size 128 --max-steps 600 \
        --fire-every 1 --fire-age-obs --others-trail --init-from runs/swarm_indep_prox_long/model.zip \
        --out runs/v2_bc
Missions use seeds 10000+ (evaluation uses 2000-2005 and 5000-5029) on the training maps at the training fire rate.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import torch
from stable_baselines3 import PPO

from poc import DEFAULT_W, V3_W, V4_W, V5_W
from swarm_poc import PoCSwarm, SwarmVecEnv, SwarmGreedy, SwarmPPO, evaluate_swarm
from train_ppo import SmallCNN
from train_swarm import _load_adding_channel


def _rollout(job):
    """One mission. Returns (observations uint8 (n, C, 32, 32), greedy's actions (n,), IoU)."""
    seed, core_kw, model_path, beta, keep_every = job
    torch.set_num_threads(1)
    core = PoCSwarm(**core_kw)
    core.reset(seed=seed)
    expert = SwarmGreedy(2)
    expert.reset(core)
    model = PPO.load(model_path, device="cpu") if model_path else None
    rng = np.random.default_rng(seed + 7)
    torch.manual_seed(seed)
    obs_l, act_l, done, t = [], [], False, 0
    while not done:
        obs = np.stack([core.observe_drone(i) for i in range(core.n_drones)])
        a_exp = expert.act(core)
        if t % keep_every == 0:
            obs_l.append(np.round(obs * 255).astype(np.uint8))
            act_l.append(np.asarray(a_exp, dtype=np.int64))
        if model is None or rng.random() < beta:
            a = a_exp
        else:
            a, _ = model.predict(obs, deterministic=False)
        _, done, _ = core.step([int(x) for x in a])
        t += 1
    return np.concatenate(obs_l), np.concatenate(act_l), core.metrics()["iou"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-drones", type=int, default=3)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fire-every", type=float, default=1.0)
    ap.add_argument("--new-rate", type=float, default=0.03)
    ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
    ap.add_argument("--preset", choices=["v3", "v4", "v5", "v6"], default="v5")
    ap.add_argument("--belief", action="store_true")
    ap.add_argument("--conf-channel", action="store_true")
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--wind-obs", action="store_true")
    ap.add_argument("--fire-age-obs", action="store_true")
    ap.add_argument("--others-trail", action="store_true")
    ap.add_argument("--agent-id", action="store_true", help="extra channel: the drone's index (greedy assigns by order)")
    ap.add_argument("--no-others", action="store_true")
    ap.add_argument("--blur", type=float, default=0.0)
    ap.add_argument("--expert-missions", type=int, default=24, help="round 0: missions flown by greedy")
    ap.add_argument("--dagger-rounds", type=int, default=4)
    ap.add_argument("--dagger-missions", type=int, default=16, help="missions per DAgger round")
    ap.add_argument("--betas", default="0.5,0.25,0,0", help="share of greedy's actions in each DAgger round")
    ap.add_argument("--keep-every", type=int, default=2, help="record every k-th step (consecutive steps are alike)")
    ap.add_argument("--epochs", type=int, default=3, help="passes over all recorded data after each round")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0, help="parallel missions (0 = all cores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mission-seed", type=int, default=10000, help="first mission seed (held-out mission: this - 1)")
    ap.add_argument("--init-from", default=None, help="start the network from this model (fewer channels: zeros)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/v2_bc")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cores = len(os.sched_getaffinity(0))
    workers = args.workers or max(1, cores - 1)
    torch.set_num_threads(max(1, min(8, cores)))
    torch.manual_seed(args.seed)

    weights = dict(DEFAULT_W, **{"v3": V3_W, "v4": V4_W, "v5": V5_W, "v6": V5_W}[args.preset])
    altitude = args.preset in ("v5", "v6")
    if args.preset == "v6":
        args.belief, args.conf_channel = True, True
        weights["forget_on"] = "real"
    if args.belief:
        weights["belief"] = 1.0
    weights["blur"] = args.blur
    core_kw = dict(size=args.size, max_steps=args.max_steps, fire_every=args.fire_every, new_rate=args.new_rate,
                   weights=weights, altitude=altitude, conf_channel=args.conf_channel, wind=args.wind,
                   wind_obs=args.wind_obs, n_drones=args.n_drones, swarm_reward="indep",
                   others_channel=not args.no_others, fire_age_obs=args.fire_age_obs,
                   others_trail=args.others_trail, agent_id=args.agent_id, map_types=args.maps)

    ctx = get_context("fork")                                     # workers forked before torch does any work here
    pool = ctx.Pool(workers)
    # the network: same architecture as train_swarm.py, so PPO can continue from it
    env = SwarmVecEnv(1, dict(core_kw, end_on_loss=False), subproc=False, seed=args.seed)
    policy_kwargs = dict(features_extractor_class=SmallCNN, features_extractor_kwargs=dict(features_dim=128),
                         normalize_images=False)
    model = PPO("CnnPolicy", env, seed=args.seed, verbose=0, device=args.device, policy_kwargs=policy_kwargs,
                n_steps=256, batch_size=1024, n_epochs=4, gamma=0.98, gae_lambda=0.95, learning_rate=3e-4,
                ent_coef=0.01)
    if args.init_from:
        c_old = PPO.load(args.init_from, device="cpu").observation_space.shape[0]
        c_new = env.observation_space.shape[0]
        if c_old == c_new:
            model.policy.load_state_dict(PPO.load(args.init_from, device=args.device).policy.state_dict())
        elif c_old < c_new:
            _load_adding_channel(model, args.init_from, args.device)
        else:
            raise SystemExit(f"--init-from has {c_old} input channels, this network has {c_new}")
        print(f"network starts from {args.init_from} ({c_old} -> {c_new} channels)", flush=True)
    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    path_now = os.path.join(args.out, "model")
    print(f"BC from greedy flying high | {args.n_drones} drones | channels {env.observation_space.shape[0]} | "
          f"workers {workers} | expert missions {args.expert_missions} | DAgger {args.dagger_rounds} x "
          f"{args.dagger_missions} betas {args.betas}", flush=True)

    held = None                                                   # held-out greedy mission for the accuracy
    X, Y, log, t0 = [], [], [], time.time()
    betas = [float(b) for b in args.betas.split(",")]
    seed = args.mission_seed
    try:
        held = pool.map(_rollout, [(args.mission_seed - 1, core_kw, None, 1.0, args.keep_every)])[0]
        for rnd in range(args.dagger_rounds + 1):
            if rnd == 0:
                jobs = [(seed + k, core_kw, None, 1.0, args.keep_every) for k in range(args.expert_missions)]
                seed += args.expert_missions
                beta = 1.0
            else:
                beta = betas[min(rnd - 1, len(betas) - 1)]
                model.save(path_now)
                jobs = [(seed + k, core_kw, path_now + ".zip", beta, args.keep_every)
                        for k in range(args.dagger_missions)]
                seed += args.dagger_missions
            res = pool.map(_rollout, jobs)
            X += [r[0] for r in res]
            Y += [r[1] for r in res]
            fly_iou = float(np.mean([r[2] for r in res]))
            Xa, Ya = np.concatenate(X), np.concatenate(Y)
            n = len(Ya)
            policy.train()
            for ep in range(args.epochs):
                perm = np.random.default_rng(args.seed + 100 * rnd + ep).permutation(n)
                tot, cnt = 0.0, 0
                for b in range(0, n, args.batch_size):
                    idx = perm[b:b + args.batch_size]
                    obs = torch.as_tensor(Xa[idx], dtype=torch.float32, device=args.device) / 255.0
                    act = torch.as_tensor(Ya[idx], device=args.device)
                    logp = policy.get_distribution(obs).log_prob(act)
                    loss = -logp.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()
                    tot += float(loss.detach()) * len(idx)
                    cnt += len(idx)
            policy.eval()
            with torch.no_grad():
                hx = torch.as_tensor(held[0], dtype=torch.float32, device=args.device) / 255.0
                pred = policy.get_distribution(hx).distribution.probs.argmax(-1).cpu().numpy()
            acc = float((pred == held[1]).mean())
            row = dict(round=rnd, beta=beta, samples=n, loss=tot / cnt, heldout_acc=acc, flown_iou=fly_iou,
                       minutes=round((time.time() - t0) / 60, 1))
            log.append(row)
            print(f"[{row['minutes']:5.1f} min] round {rnd} (greedy share {beta:.2f}): {n} samples  loss {row['loss']:.3f}  "
                  f"held-out agreement with greedy {acc:.3f}  IoU of the missions flown this round {fly_iou:.3f}",
                  flush=True)
            del Xa, Ya
    finally:
        pool.close()
        pool.join()
    model.save(path_now)
    m = evaluate_swarm(SwarmPPO(model, True), range(2000, 2006), **dict(core_kw, new_rate=0.01))
    g = evaluate_swarm(SwarmGreedy(2), range(2000, 2006), **dict(core_kw, new_rate=0.01))
    print(f"check on 6 missions (seeds 2000-2005): BC network IoU {np.mean(m['iou']):.3f}, greedy flying high "
          f"{np.mean(g['iou']):.3f}", flush=True)
    with open(os.path.join(args.out, "bc_log.json"), "w") as f:
        json.dump(dict(args=vars(args), log=log, check=dict(bc_iou=float(np.mean(m["iou"])),
                                                            greedy_high_iou=float(np.mean(g["iou"])))), f, indent=1)


if __name__ == "__main__":
    main()
