"""
v4 = v3 + MACRO models: in --models write LABEL=macro:path\\to\\model.zip for a model trained with --action-mode macro
(--macro-grid / --macro-horizon must match the training, defaults 8 / 8). Everything else is identical to eval_goal_v3.py.
Goal-aligned evaluation (v3): does the drone PATROL the fire front, or does it just sit high above the fire?

New file, nothing else is changed (env.py, train_ppo.py, baselines.py, eval_goal_v2.py stay as they are). It runs saved PPO
models (deterministic and stochastic) and the baselines on the same missions as eval_goal_v2.py / diag_ppo.py
(6 maps, medium, rothermel, seeds 5000-5019 by default), so the returns must reproduce the earlier numbers.

Why v3: core.last_seen is refreshed for the whole view window whatever the altitude, so a drone that flies at altitude 2
(window 31 x 31, quality 0.3) looks "fresh". v3 keeps its OWN map last_good that is refreshed only by looks from altitude
<= --good-max-alt (default 1: altitude 0 and 1, quality 1.0 and 0.6). The environment is not touched.

Block 1 = the v2 metrics (unchanged, same definitions, steps after the first detection).
Block 2 = new, all computed only over steps AFTER the first detection in which something burns:
  good_age / good_seen     like fire_age / fire_seen, but from looks at altitude 0/1 only
  goodf_age / goodf_seen   the same for FRONT cells only
  alt0 alt1 alt2           share of those steps spent at altitude 0 / 1 / 2
  rev_gap                  a "return" = a front cell enters the drone's low/medium view again after being out of it for at least
                           --min-out steps in a row (default 5; short slips over the window edge do not count), having been seen
                           like that before; rev_gap = mean number of steps since its previous good look (lower = more often)
  rev_frac                 share of the returns whose gap is <= --revisit-t (default 30)
  near_share               share of steps in which the drone is within --near cells (default 3, Chebyshev) of a front cell
  move_near                mean distance moved per step (|dx| + |dy|, cells) in those near-front steps
Caveats: the post metrics use only episodes in which the fire was detected (see 'zaznan' and 'n_post'); paired differences use
only the episodes where both policies detected it; rev_gap / rev_frac / move_near are n/a for episodes without such events.
The metrics are not the training reward, but good_* and front metrics are close to what R_C rewards: read them together with alt0-2.

usage (from the wildfire_kit_v4 folder):
    python eval_goal_v3.py --models B4=runs\\B4_re20\\model.zip B5=runs\\B5_rc5\\model.zip --episodes 2 --maps mountain_valley
    python eval_goal_v3.py --models B4=runs\\B4_re20\\model.zip B5=runs\\B5_rc5\\model.zip --csv eval_goal_v3_full.csv
"""
import argparse
import csv
import io
import numpy as np
import torch
from stable_baselines3 import PPO

from env import SingleDroneEnv, VIEW_RADIUS
from macro import MacroPolicyWrapper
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
ap.add_argument("--good-max-alt", type=int, default=1, help="looks from altitude <= this count as good (0 = only the lowest)")
ap.add_argument("--revisit-t", type=int, default=30, help="a return counts as timely if the gap <= T steps")
ap.add_argument("--min-out", type=int, default=5, help="a return needs the cell to be out of the good view for at least this many steps in a row")
ap.add_argument("--near", type=int, default=3, help="'near the front' = Chebyshev distance <= this many cells")
ap.add_argument("--no-baselines", action="store_true")
ap.add_argument("--all-steps", action="store_true", help="block 1: print the all-steps metrics instead of the post-detection ones")
ap.add_argument("--macro-grid", type=int, default=8, help="grid of the macro models (as in training)")
ap.add_argument("--macro-horizon", type=int, default=8, help="horizon of the macro models (as in training)")
ap.add_argument("--csv", default="eval_goal_v4.csv")
ap.add_argument("--from-csv", default="", help="do not run anything: only print the tables from an existing per-episode CSV (--models is then used only for the labels)")
args = ap.parse_args()

AGE_CAP = 60
HOVER = 6  # N, S, E, W, UP, DOWN, HOVER
V2_KEYS = ["fire_age", "fire_seen", "front_age", "front_seen", "front_view"]
NEW_KEYS = ["good_age", "good_seen", "goodf_age", "goodf_seen", "alt0", "alt1", "alt2",
            "rev_gap", "rev_frac", "near_share", "move_near"]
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


def macro_factory(model, deterministic):
    """Macro model: MacroPolicyWrapper turns the sector/altitude choice into one primitive action per step."""
    def make(core, seed):
        torch.manual_seed(seed)
        w = MacroPolicyWrapper(model, deterministic=deterministic, grid=args.macro_grid, horizon=args.macro_horizon)
        w.reset(core)
        return lambda obs: int(w.act(core, 0))
    return make


def baseline_factory(policy):
    def make(core, seed):
        policy.reset(core)
        return lambda obs: int(policy.act(core, 0))
    return make


policies = []
for item in args.models:
    label, path = item.split("=", 1)
    if args.from_csv:
        continue
    if path.startswith("macro:"):
        model = load_model(path[len("macro:"):])
        policies.append((f"{label}_det", macro_factory(model, True)))
        policies.append((f"{label}_stoch", macro_factory(model, False)))
        continue
    model = load_model(path)
    policies.append((f"{label}_det", ppo_factory(model, True)))
    policies.append((f"{label}_stoch", ppo_factory(model, False)))
if not args.no_baselines and not args.from_csv:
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
    acc = {k: [] for k in V2_KEYS}
    acc_post = {k: [] for k in V2_KEYS + NEW_KEYS}
    gaps = []                                       # steps since the previous good look, one per "return" (post-detection)
    last_good = np.full((n, n), -10 ** 6)           # last step a cell was in a GOOD look (altitude <= --good-max-alt)
    out_count = np.zeros((n, n), dtype=int)         # consecutive steps a cell has been OUT of the good view
    prev_xy = (int(core.pos[0][0]), int(core.pos[0][1]))
    ret, hover, steps, done = 0.0, 0, 0, False
    n_post_steps = 0
    while not done:
        a = act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        ret += r
        steps += 1
        hover += int(a == HOVER)
        x, y = int(core.pos[0][0]), int(core.pos[0][1])
        alt = int(core.alt[0])
        move = abs(x - prev_xy[0]) + abs(y - prev_xy[1])
        prev_xy = (x, y)

        # drone's GOOD view this step (as in v2, the window is centred on the position after the step)
        inview = np.zeros((n, n), dtype=bool)
        rr = VIEW_RADIUS[alt]
        if alt <= args.good_max_alt:
            inview[max(0, y - rr):min(n, y + rr + 1), max(0, x - rr):min(n, x + rr + 1)] = True
        post = bool(core.detected_ever.any())
        burning = np.asarray(core.world.burning, dtype=bool)
        front = front_of(burning) if burning.any() else None

        # returns: front cells that enter the good view again after >= --min-out steps out of it, with an earlier good look
        if front is not None and post and inview.any():
            ev = front & inview & (out_count >= args.min_out) & (last_good > -10 ** 5)
            if ev.any():
                gaps.extend((core.t - last_good[ev]).tolist())
        last_good[inview] = core.t
        out_count[inview] = 0
        out_count[~inview] += 1

        if front is None:
            continue
        age = np.minimum(AGE_CAP, core.t - core.last_seen)
        vals = {"fire_age": float(age[burning].mean()),
                "fire_seen": float((age[burning] <= args.seen_n).mean())}
        age_g = np.minimum(AGE_CAP, core.t - last_good)
        new = {"good_age": float(age_g[burning].mean()),
               "good_seen": float((age_g[burning] <= args.seen_n).mean()),
               "alt0": float(alt == 0), "alt1": float(alt == 1), "alt2": float(alt == 2)}
        if front.any():
            vals["front_age"] = float(age[front].mean())
            vals["front_seen"] = float((age[front] <= args.seen_n).mean())
            xr = VIEW_RADIUS[alt]
            vals["front_view"] = float(front[max(0, y - xr):min(n, y + xr + 1),
                                             max(0, x - xr):min(n, x + xr + 1)].any())
            new["goodf_age"] = float(age_g[front].mean())
            new["goodf_seen"] = float((age_g[front] <= args.seen_n).mean())
            fy, fx = np.nonzero(front)
            dist = int(np.maximum(np.abs(fy - y), np.abs(fx - x)).min())
            near = dist <= args.near
            new["near_share"] = float(near)
            if near:
                new["move_near"] = float(move)
        for k, v in vals.items():
            acc[k].append(v)
        if post:
            n_post_steps += 1
            for k, v in {**vals, **new}.items():
                acc_post[k].append(v)
    out = dict(policy=name, map=map_name, seed=seed, ret=ret, hover=hover / max(steps, 1),
               detected=int(core.detected_ever.any()), lost=int(bool(core.lost_reason[0])), t_end=core.t,
               post_steps=n_post_steps, n_returns=len(gaps))
    for k in V2_KEYS:
        out[k] = float(np.mean(acc[k])) if acc[k] else None
    for k in V2_KEYS + NEW_KEYS:
        out[k + "_post"] = float(np.mean(acc_post[k])) if acc_post[k] else None
    out["rev_gap_post"] = float(np.mean(gaps)) if gaps else None
    out["rev_frac_post"] = float(np.mean([g <= args.revisit_t for g in gaps])) if gaps else None
    return out


rows = []
for name, factory in policies:
    for m in maps:
        for i in range(args.episodes):
            rows.append(episode(name, factory, m, args.seed0 + i))
        print(f"koncano: {name} map={m}", flush=True)

if args.from_csv:
    rows = []
    with open(args.from_csv, newline="") as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if k in ("policy", "map"):
                    continue
                if k in ("seed", "detected", "lost", "t_end", "post_steps", "n_returns"):
                    r[k] = int(float(v))
                else:
                    r[k] = float(v) if v != "" else None
            rows.append(r)
else:
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

# ---------------------------------------------------------------- summary
names = list(dict.fromkeys(r["policy"] for r in rows))
labels = [item.split("=", 1)[0] for item in args.models]


def mse(v):
    v = np.asarray([u for u in v if u is not None], float)
    if len(v) == 0:
        return "n/a"
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return f"{v.mean():.2f}+-{se:.2f}"


def paired(a, b, metrics):
    ka = {(r["map"], r["seed"]): r for r in rows if r["policy"] == a}
    kb = {(r["map"], r["seed"]): r for r in rows if r["policy"] == b}
    keys = sorted(set(ka) & set(kb))
    cells = []
    for k, _ in metrics:
        d = np.asarray([ka[q][k] - kb[q][k] for q in keys if ka[q][k] is not None and kb[q][k] is not None], float)
        if len(d) < 2:
            cells.append("n/a")
            continue
        se = d.std(ddof=1) / np.sqrt(len(d))
        cells.append(f"{d.mean():+.2f}+-{2 * se:.2f}{'*' if abs(d.mean()) > 2 * se else ''}")
    print(f"{a + ' - ' + b:<26}" + "".join(f"{c:>16}" for c in cells))


def tables(title, metrics, note):
    print(f"\n===== SKUPNO: {title} ({len(maps) * args.episodes} epizod na politiko; SE = std/sqrt(n); seen-n = {args.seen_n}) =====")
    print(note)
    print(f"{'politika':<13}" + "".join(f"{h:>14}" for _, h in metrics) + f"{'zaznan':>9}{'n_post':>8}{'izgub.':>8}" + (f"{'n_vrnitev':>11}" if metrics is M2 else ""))
    for nme in names:
        sel = [r for r in rows if r["policy"] == nme]
        n_post = sum(1 for r in sel if r["post_steps"] > 0)
        print(f"{nme:<13}" + "".join(f"{mse([r[k] for r in sel]):>14}" for k, _ in metrics)
              + f"{sum(r['detected'] for r in sel):>9}{n_post:>8}{sum(r['lost'] for r in sel):>8}"
              + (f"{sum(r['n_returns'] for r in sel):>11}" if metrics is M2 else ""))
    print(f"\n----- PARJENA RAZLIKA: {title} (isti epizodi; razlika +- 2 SE; * = nad pragom 2 SE; samo epizode, kjer sta obe politiki imeli vrednost) -----")
    print(f"{'primerjava':<26}" + "".join(f"{h:>16}" for _, h in metrics))
    for lab in labels:
        for mode in ("det", "stoch"):
            if "greedy" in names:
                paired(f"{lab}_{mode}", "greedy", metrics)
    if len(labels) >= 2:
        for mode in ("det", "stoch"):
            paired(f"{labels[1]}_{mode}", f"{labels[0]}_{mode}", metrics)


M2 = [(k + "_post", k) for k in NEW_KEYS]
suffix = "" if args.all_steps else "_post"
M1 = [("ret", "return")] + [(k + suffix, k) for k in V2_KEYS] + [("hover", "hover")]
which = "VSI KORAKI" if args.all_steps else "SAMO KORAKI PO PRVI ZAZNAVI (return in hover: cela epizoda)"
tables(f"BLOK 1, metrike iz v2 ({which})", M1,
       "nizka starost (fire_age, front_age) = bolje; visoke vrednosti fire_seen, front_seen, front_view = bolje")

tables("BLOK 2, samo pogledi z visine 0/1 in patruljiranje (samo koraki po zaznavi)", M2,
       "good_*/goodf_* = kot fire_*/front_*, a samo iz pogledov z visine 0/1 (nizka starost, visok seen = bolje);\n"
       "alt0-2 = delez casa na visini; rev_gap = koraki med ponovnima pogledoma iste celice fronte, po vsaj "+str(args.min_out)+" korakih izven pogleda (nizko = bolje);\n"
       f"rev_frac = delez ponovnih pogledov v <= {args.revisit_t} korakih; near_share = delez korakov znotraj {args.near} celic od fronte;\n"
       "move_near = povprecen premik drona na korak (celice), ko je blizu fronte")

print(f"\nPo-epizodni podatki: {args.from_csv or args.csv}")
