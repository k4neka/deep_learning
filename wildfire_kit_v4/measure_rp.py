"""measure_rp.py: mean per-step reward components (R_E, R_C, R_P) for the baselines and for trained models.
No training. Used to choose the weight of R_P (so that it is comparable to the other terms).
Usage (folder with env.py):   python measure_rp.py --models B5=path/to/model.zip [B4=path/to/model.zip] --episodes 20
Same seeds (5000...), map types 'all', medium, rothermel as in the final evaluation of train_ppo.py."""
import argparse
import numpy as np
from env import SwarmCore
from baselines import Greedy, Lawnmower, RandomPolicy

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=[], help="NAME=path/to/model.zip (deterministic policy)")
ap.add_argument("--episodes", type=int, default=20)
args = ap.parse_args()

pols = [("random", RandomPolicy()), ("lawnmower", Lawnmower()), ("greedy", Greedy())]
if args.models:
    from stable_baselines3 import PPO
    import train_ppo
    for item in args.models:
        name, path = item.split("=", 1)
        pols.append((name, train_ppo.PPOPolicyWrapper(PPO.load(path, device="cpu"), deterministic=True)))

core = SwarmCore(size=128, n_drones=1, max_steps=300, start_alt=1, map_types="all",
                 difficulty="medium", fire_models="rothermel")
print(f"{'politika':10s} {'R_E':>8s} {'R_C':>8s} {'R_P':>8s} {'20*R_E/R_P':>11s} {'R_C/R_P':>8s}   alt0/1/2", flush=True)
for name, pol in pols:
    s, steps, alt = dict(R_E=0.0, R_C=0.0, R_P=0.0), 0, np.zeros(3)
    for seed in range(5000, 5000 + args.episodes):
        core.reset(seed=seed)
        pol.reset(core)
        done = False
        while not done:
            r, done, info = core.step([pol.act(core, 0)])
            for k in s:
                s[k] += info[k]
            steps += 1
        alt += core.alt_counts
    m = {k: v / steps for k, v in s.items()}
    a = alt / max(alt.sum(), 1)
    ratio_e = 20 * m["R_E"] / m["R_P"] if m["R_P"] > 0 else float("nan")
    ratio_c = m["R_C"] / m["R_P"] if m["R_P"] > 0 else float("nan")
    print(f"{name:10s} {m['R_E']:8.4f} {m['R_C']:8.4f} {m['R_P']:8.4f} {ratio_e:11.1f} {ratio_c:8.1f}   "
          f"{a[0]:.2f}/{a[1]:.2f}/{a[2]:.2f}", flush=True)
