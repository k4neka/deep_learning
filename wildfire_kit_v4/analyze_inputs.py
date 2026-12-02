"""
Which inputs does a single-drone model use? (2 Dec 2026)
1) Weight size: norm of the first-convolution weights that read each input channel (a channel added at zero weight,
   like the wind channels of runs/big_confwind_*, shows how much the training made of it).
2) Ablation: the same 30 missions again with one group of channels replaced by a neutral value (e.g. wind = 0.5 =
   "no wind"); the IoU drop says how much the policy relies on that input. Paired, so the difference is exact
   per mission.
    python analyze_inputs.py runs/big_confwind_s0_fe1/model.zip --size 128 --max-steps 600 --wind --out runs/inputs_confwind
"""
import argparse
import json
import os

import numpy as np
from stable_baselines3 import PPO

from poc import PoCCore, DEFAULT_W, V5_W
from train_poc import ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fire-every", type=float, default=1.0)
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default="runs/inputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = PPO.load(args.model, device="cpu")
    C = model.observation_space.shape[0]
    wind_obs = C in (13,)
    assert C in (11, 13), "expects a v5 conf model (11 channels) or one with wind channels (13)"
    groups = {"local map (fire, age, burnt, inside)": ([0, 1, 2, 3], None),
              "global map (fire, age, unseen, own position)": ([4, 5, 6, 7], None),
              "altitude and health": ([8, 9], None),
              "confidence": ([C - 1], 0.5)}
    if wind_obs:
        groups["wind"] = ([10, 11], 0.5)

    sd = model.policy.state_dict()
    w = sd["features_extractor.net.0.weight"].abs().numpy()           # (out, channels, k, k)
    per_ch = w.reshape(w.shape[0], C, -1).sum(axis=(0, 2))
    lines = ["Weight of each input channel in the first convolution (sum of |w|, share of the total):", ""]
    for g, (chs, _) in groups.items():
        lines.append(f"- {g}: " + ", ".join(f"ch{c} {per_ch[c]:.1f} ({per_ch[c] / per_ch.sum():.1%})" for c in chs))

    W = dict(DEFAULT_W, **V5_W, belief=1.0)
    kw = dict(size=args.size, max_steps=args.max_steps, fire_every=args.fire_every, new_rate=0.01, weights=W,
              altitude=True, conf_channel=True, wind=args.wind, wind_obs=wind_obs, map_types=args.maps)

    def run(mask=None, value=0.0):
        core, ious = PoCCore(**kw), []
        for s in range(5000, 5000 + args.episodes):
            core.reset(seed=s)
            done = False
            while not done:
                o = core.observe()
                if mask is not None:
                    o[mask] = value
                a, _ = model.predict(o, deterministic=True)
                _, done, _ = core.step(int(a))
            ious.append(core.metrics()["iou"])
        return np.array(ious)

    base = run()
    res = {"baseline": base.tolist()}
    lines += ["", f"Ablation on {args.episodes} missions (seeds 5000-), IoU {base.mean():.3f}. IoU change when a group "
              f"is replaced by a neutral value (negative = the policy needs it):", ""]
    for g, (chs, val) in groups.items():
        v = 0.0 if val is None else val
        r = run(chs, v)
        d = r - base
        res[g] = r.tolist()
        lines.append(f"- {g} set to {v}: {d.mean():+.3f} +- {ci(d):.3f}")
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": vars(args), "weight_per_channel": per_ch.tolist(), "iou": res}, f, indent=1)


if __name__ == "__main__":
    main()
