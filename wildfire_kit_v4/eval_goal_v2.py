"""
Goal-aligned evaluation (v2): after the fire is found, does the drone keep an up-to-date picture of the WHOLE fire,
in particular of its front?

New file, nothing else is changed. It runs saved PPO models (deterministic and stochastic) and the baselines on the
same missions as diag_ppo.py / diag_baselines.py (6 maps, medium, rothermel, seeds 5000-5019 by default).

Change against v1: the printed tables use only the steps AFTER the first detection of the fire (the time before it
is spent searching and dominates the all-steps averages: every policy then shows an age close to the cap of 60).
The all-steps versions are still in the CSV (columns without the _post suffix) and can be printed with --all-steps.

Metrics (averaged over the steps in which something is burning; front metrics skip steps without a front):
  ret          return with the standard (old) reward weights -> reproduces diag_ppo.py / diag_baselines.py
  fire_age     mean age (steps since the cell was last in the drone's view, capped at 60) of the burning cells; lower = fresher
  front_age    the same, only for FRONT cells (burning cells that touch a non-burning cell; the map edge is not a front)
  fire_seen    share of burning cells seen within the last N steps (N = --seen-n, default 10)
  front_seen   the same for the front cells
  front_view   share of steps in which at least one front cell is inside the drone's view window
  hover        share of HOVER actions (whole episode)
  detected     number of episodes in which the fire was detected (core.detected_ever)
  lost         number of episodes with a lost drone
  n_post       number of episodes that have post-detection steps (the _post metrics use only these episodes)

usage (from the wildfire_kit_v4 folder):
    python eval_goal_v2.py --models B4=runs\\B4_re20\\model.zip B5=runs\\B5_rc5\\model.zip --episodes 2 --maps mountain_valley
    python eval_goal_v2.py --models B4=runs\\B4_re20\\model.zip B5=runs\\B5_rc5\\model.zip --csv eval_goal_v2.csv
"""
import argparse
import csv
import io
import numpy as np
import torch
from stable_baselines3 import PPO

from env import SingleDroneEnv, VIEW_RADIUS
import train_ppo  # noqa: F401  (SmallCNN must be importable, as in diag_ppo.py)

try:
    from baselines import RandomPolicy, Lawnmower, Greedy
except ImportError:
    from baseline import RandomPolicy, Lawnmower, Greedy

# torch cannot read straight from a zip stream (which stable-baselines3 passes it): read it into memory first.
_orig_load = torch.load


def _load(f, *a, **k):
    if hasattr(f, "read") and not isinstance(f, io.BytesIO):
        f = io.BytesIO(f.read())
    return _orig_load(f, *a, **k)


torch.load = _load

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=[], help="LABEL=path\\to\\model.zip  (one or more)")
ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland,lake_shore,urban_interface")
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--seed0", type=int, default=5000)
ap.add_argument("--difficulty", default="medium")
ap.add_argument("--seen-n", type=int, default=10, help="a cell counts as 'seen recently' if its age <= N steps")
ap.add_argument("--no-baselines", action="store_true")
ap.add_argument("--all-steps", action="store_true", help="print the all-steps metrics instead of the post-detection ones")
ap.add_argument("--csv", default="eval_goal_v2.csv")
args = ap.parse_args()

AGE_CAP = 60
HOVER = 6  # N, S, E, W, UP, DOWN, HOVER
KEYS = ["fire_age", "fire_seen", "front_age", "front_seen", "front_view"]
maps = args.maps.split(",")


class Hover:
    def reset(self, core):
        pass

    def act(self, core, i):
        return HOVER


# ---------------------------------------------------------------- policies
# every policy is a pair (name, factory); factory(core, seed) -> function obs -> action
def load_model(path):
    # the model stores SmallCNN as a by-value copy from the cluster's Python 3.13: use the local class instead
    return PPO.load(path, device="cpu", custom_objects=dict(
        policy_kwargs=dict(features_extractor_class=train_ppo.SmallCNN,
                           features_extractor_kwargs=dict(features_dim=128),
                           normalize_images=False)))


def ppo_factory(model, deterministic):
    def make(core, seed):
        torch.manual_seed(seed)

        def act(obs):
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                dist = model.policy.get_distribution(obs_t)
                return int(dist.get_actions(deterministic=deterministic).reshape(-1)[0])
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
    model = load_model(path)
    policies.append((f"{label}_det", ppo_factory(model, True)))
    policies.append((f"{label}_stoch", ppo_factory(model, False)))
if not args.no_baselines:
    # one policy object per name, reused across missions (as in diag_baselines.py). NOTE: the random policy has one
    # random stream; it reproduces the old random numbers only when all 6 maps x 20 episodes are run in the same order.
    for name, pol in [("random", RandomPolicy(seed=0)), ("hover", Hover()),
                      ("lawnmower", Lawnmower()), ("greedy", Greedy())]:
        policies.append((name, baseline_factory(pol)))


# ---------------------------------------------------------------- one mission
def front_of(burning):
    """Burning cells that touch (4-neighbourhood) a non-burning cell. Outside the map counts as burning (no wrap-around)."""
    p = np.pad(burning, 1, constant_values=True)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return burning & ~inner


def episode(name, factory, map_name, seed):
    env = SingleDroneEnv(size=128, max_steps=300, map_types=map_name,
                         difficulty=args.difficulty, fire_models="rothermel")
    obs, _ = env.reset(seed=seed)
    core = env.core
    n = core.size
    act = factory(core, seed)
    acc = {k: [] for k in KEYS}
    acc_post = {k: [] for k in KEYS}
    ret, hover, steps, done = 0.0, 0, 0, False
    n_post_steps = 0
    while not done:
        a = act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        ret += r
        steps += 1
        hover += int(a == HOVER)
        burning = np.asarray(core.world.burning, dtype=bool)
        if not burning.any():
            continue
        age = np.minimum(AGE_CAP, core.t - core.last_seen)
        vals = {"fire_age": float(age[burning].mean()),
                "fire_seen": float((age[burning] <= args.seen_n).mean())}
        front = front_of(burning)
        if front.any():
            vals["front_age"] = float(age[front].mean())
            vals["front_seen"] = float((age[front] <= args.seen_n).mean())
            x, y = int(core.pos[0][0]), int(core.pos[0][1])
            rr = VIEW_RADIUS[int(core.alt[0])]
            vals["front_view"] = float(front[max(0, y - rr):min(n, y + rr + 1),
                                             max(0, x - rr):min(n, x + rr + 1)].any())
        targets = [acc]
        if core.detected_ever.any():
            targets.append(acc_post)
            n_post_steps += 1
        for dct in targets:
            for k, v in vals.items():
                dct[k].append(v)
    out = dict(policy=name, map=map_name, seed=seed, ret=ret, hover=hover / max(steps, 1),
               detected=int(core.detected_ever.any()), lost=int(bool(core.lost_reason[0])), t_end=core.t,
               post_steps=n_post_steps)
    for k in KEYS:
        out[k] = float(np.mean(acc[k])) if acc[k] else None
        out[k + "_post"] = float(np.mean(acc_post[k])) if acc_post[k] else None
    return out


rows = []
for name, factory in policies:
    for m in maps:
        for i in range(args.episodes):
            rows.append(episode(name, factory, m, args.seed0 + i))
        print(f"koncano: {name} map={m}", flush=True)

with open(args.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ---------------------------------------------------------------- summary
suffix = "" if args.all_steps else "_post"
METRICS = [("ret", "return"), ("fire_age" + suffix, "fire_age"), ("front_age" + suffix, "front_age"),
           ("fire_seen" + suffix, "fire_seen"), ("front_seen" + suffix, "front_seen"),
           ("front_view" + suffix, "front_view"), ("hover", "hover")]
names = [p[0] for p in policies]


def mse(v):
    v = np.asarray([u for u in v if u is not None], float)
    if len(v) == 0:
        return "n/a"
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return f"{v.mean():.2f}+-{se:.2f}"


which = "VSI KORAKI" if args.all_steps else "SAMO KORAKI PO PRVI ZAZNAVI (return in hover: cela epizoda)"
print(f"\n===== SKUPNO ({which}; vse mape, {len(maps) * args.episodes} epizod na politiko; SE = std/sqrt(n); seen-n = {args.seen_n}) =====")
print("nizka starost (fire_age, front_age) = bolje; visoke vrednosti fire_seen, front_seen, front_view = bolje")
print("pri post-metrikah je povprecje samo cez epizode, v katerih je bil ogenj zaznan (n_post)")
print(f"{'politika':<13}" + "".join(f"{h:>14}" for _, h in METRICS) + f"{'zaznan':>9}{'n_post':>8}{'izgub.':>8}")
for nme in names:
    sel = [r for r in rows if r["policy"] == nme]
    n_post = sum(1 for r in sel if r["post_steps"] > 0)
    print(f"{nme:<13}" + "".join(f"{mse([r[k] for r in sel]):>14}" for k, _ in METRICS)
          + f"{sum(r['detected'] for r in sel):>9}{n_post:>8}{sum(r['lost'] for r in sel):>8}")


def paired(a, b):
    ka = {(r["map"], r["seed"]): r for r in rows if r["policy"] == a}
    kb = {(r["map"], r["seed"]): r for r in rows if r["policy"] == b}
    keys = sorted(set(ka) & set(kb))
    cells = []
    for k, _ in METRICS:
        d = np.asarray([ka[q][k] - kb[q][k] for q in keys if ka[q][k] is not None and kb[q][k] is not None], float)
        if len(d) < 2:
            cells.append("n/a")
            continue
        se = d.std(ddof=1) / np.sqrt(len(d))
        cells.append(f"{d.mean():+.2f}+-{2 * se:.2f}{'*' if abs(d.mean()) > 2 * se else ''}")
    print(f"{a + ' - ' + b:<26}" + "".join(f"{c:>16}" for c in cells))


print("\n===== PARJENA RAZLIKA (isti epizodi; razlika +- 2 SE; * = razlika nad pragom 2 SE) =====")
print("post-metrike: samo epizode, kjer sta obe politiki zaznali ogenj")
print(f"{'primerjava':<26}" + "".join(f"{h:>16}" for _, h in METRICS))
labels = [item.split("=", 1)[0] for item in args.models]
for lab in labels:
    for mode in ("det", "stoch"):
        if "greedy" in names:
            paired(f"{lab}_{mode}", "greedy")
if len(labels) >= 2:
    for mode in ("det", "stoch"):
        paired(f"{labels[1]}_{mode}", f"{labels[0]}_{mode}")

print(f"\nPo-epizodni podatki: {args.csv}")
