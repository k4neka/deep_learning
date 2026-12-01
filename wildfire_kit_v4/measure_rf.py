"""
measure_rf.py - how big is the forgotten-fire cost R_F next to the other reward terms? (B7 step 1; evaluation only, 0 credits)

Needs env.py patched with patch_forget.py (info["R_F"]). Runs saved PPO models (deterministic) and the baselines on the same
missions (6 maps, medium, rothermel, seeds 5000 + ...) and prints, per policy:
  table 1: mean of every reward component PER STEP (R_E, R_D, R_C, R_P, R_F, P_FP, P_FN) over all steps, and R_F over the
           steps in which something burns
  table 2: the same components multiplied by the B4 TRAINING weights (E=20, D=3, C=1, FP=0.5, FN=0.5) = what the agent
           actually sees per step; R_F is shown for weight 1 (so you can read off which --forget-weight makes it comparable)
  alt0/alt1/alt2: share of steps per altitude (whole episode)
Nothing is trained and no file except the optional csv is written.

usage (from the wildfire_kit_v4 folder):
    python measure_rf.py --models B4=runs\\B4_re20\\model.zip B5=runs\\B5_rc5\\model.zip B6=runs\\B6_rp5\\model.zip --episodes 5
"""
import argparse
import io
import csv
import numpy as np
import torch
from stable_baselines3 import PPO

from env import SingleDroneEnv
import train_ppo  # noqa: F401  (SmallCNN must be importable)
from baselines import RandomPolicy, Lawnmower, Greedy

_orig_load = torch.load


def _load(f, *a, **k):
    if hasattr(f, "read") and not isinstance(f, io.BytesIO):
        f = io.BytesIO(f.read())
    return _orig_load(f, *a, **k)


torch.load = _load

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=[], help="LABEL=path\\to\\model.zip")
ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland,lake_shore,urban_interface")
ap.add_argument("--episodes", type=int, default=5, help="episodes per map")
ap.add_argument("--seed0", type=int, default=5000)
ap.add_argument("--no-baselines", action="store_true")
ap.add_argument("--csv", default="")
args = ap.parse_args()
maps = args.maps.split(",")
KEYS = ["R_E", "R_D", "R_C", "R_P", "R_F", "P_FP", "P_FN"]
W = dict(R_E=20.0, R_D=3.0, R_C=1.0, R_P=0.0, R_F=1.0, P_FP=-0.5, P_FN=-0.5)   # B4 training weights (R_F: weight 1)


def load_model(path):
    return PPO.load(path, device="cpu", custom_objects=dict(
        policy_kwargs=dict(features_extractor_class=train_ppo.SmallCNN,
                           features_extractor_kwargs=dict(features_dim=128), normalize_images=False)))


def ppo_factory(model):
    def make(core, seed):
        torch.manual_seed(seed)

        def act(obs):
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                return int(model.policy.get_distribution(obs_t).get_actions(deterministic=True).reshape(-1)[0])
        return act
    return make


def baseline_factory(policy):
    def make(core, seed):
        policy.reset(core)
        return lambda obs: int(policy.act(core, 0))
    return make


policies = []
for item in args.models:
    label, path = item.split("=", 1)
    policies.append((f"{label}_det", ppo_factory(load_model(path))))
if not args.no_baselines:
    for name, pol in [("random", RandomPolicy(seed=0)), ("lawnmower", Lawnmower()), ("greedy", Greedy())]:
        policies.append((name, baseline_factory(pol)))


def episode(factory, map_name, seed):
    env = SingleDroneEnv(size=128, max_steps=300, map_types=map_name, difficulty="medium", fire_models="rothermel")
    obs, _ = env.reset(seed=seed)
    core = env.core
    act = factory(core, seed)
    sums = {k: 0.0 for k in KEYS}
    fire_steps, rf_fire, steps, done = 0, 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(act(obs))
        done = term or trunc
        steps += 1
        for k in KEYS:
            sums[k] += float(info[k])
        if (core._F > 0).any():
            fire_steps += 1
            rf_fire += float(info["R_F"])
    alt = core.alt_counts / max(core.alt_counts.sum(), 1)
    return dict(steps=steps, fire_steps=fire_steps, rf_fire=rf_fire, alt=alt, **sums)


rows = []
for name, factory in policies:
    for m in maps:
        for i in range(args.episodes):
            e = episode(factory, m, args.seed0 + i)
            e.update(policy=name, map=m, seed=args.seed0 + i)
            rows.append(e)
    print(f"koncano: {name}", flush=True)

names = [p[0] for p in policies]
print(f"\n===== Povprecje na KORAK (vsi koraki; {len(maps) * args.episodes} epizod na politiko) =====")
print(f"{'politika':<13}" + "".join(f"{k:>9}" for k in KEYS) + f"{'R_F|ogenj':>11}{'alt0':>7}{'alt1':>7}{'alt2':>7}")
table2 = []
for n in names:
    sel = [r for r in rows if r["policy"] == n]
    st = sum(r["steps"] for r in sel)
    fs = sum(r["fire_steps"] for r in sel)
    per = {k: sum(r[k] for r in sel) / st for k in KEYS}
    rf_f = sum(r["rf_fire"] for r in sel) / max(fs, 1)
    alt = np.mean([r["alt"] for r in sel], axis=0)
    print(f"{n:<13}" + "".join(f"{per[k]:9.4f}" for k in KEYS) + f"{rf_f:11.3f}" + "".join(f"{a:7.2f}" for a in alt))
    table2.append((n, per))

print("\n===== Kar agent vidi na korak: povprecje x utez B4 (E=20, D=3, C=1, FP=FN=0,5 kot kazen); R_F za utez 1 =====")
print(f"{'politika':<13}" + "".join(f"{k:>9}" for k in KEYS))
for n, per in table2:
    print(f"{n:<13}" + "".join(f"{W[k] * per[k]:9.4f}" for k in KEYS))

if args.csv:
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "map", "seed", "steps", "fire_steps", "rf_fire"] + KEYS + ["alt0", "alt1", "alt2"])
        for r in rows:
            w.writerow([r["policy"], r["map"], r["seed"], r["steps"], r["fire_steps"], r["rf_fire"]]
                       + [r[k] for k in KEYS] + list(r["alt"]))
    print(f"\nPo-epizodni podatki: {args.csv}")
