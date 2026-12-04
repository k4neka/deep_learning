"""
Video of one mission flown by several trained swarms and greedy flying high, side by side (4 Dec 2026, "v4").
Run from wildfire_kit_v4 (needs ffmpeg):
    python render_compare.py --model "Voronoi ownership (v3_vor0)=runs/v3_vor0/model.zip" \
        --model "Small learning rate (v3_lowlr)=runs/v3_lowlr/model.zip" --fire-age-obs --others-trail \
        --seed 5019 --maps lake_shore,urban_interface --out compare_5019.mp4
Top: each policy on the real map (fire, burnt, its shared fire map as a black outline, each drone with its view and
trail). Middle: what that team knows - its own shared map: red = sure fire, blue = sure no fire, faded = not looked at
for a while, grey = never seen; black outline = fire on its map, dashed = the real fire. Bottom: the map's IoU with the
real fire at each step, and its mean so far (the evaluated number). --greedy picks the greedy versions to show
(high, high_noclaim, medium, medium_noclaim; noclaim = without task allocation). Models use
sampled actions (as in the reported results) unless --most-likely. Also writes PNG frames of steps 150, 300, 450 and
the last one.
"""
import argparse, os, sys; sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import torch
from stable_baselines3 import PPO
from poc import DEFAULT_W, V5_W, R_ALT
from swarm_poc import PoCSwarm, SwarmPPO, SwarmGreedy
from maps_gallery import hillshade
from world import TERRAIN_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--model", action="append", required=True, help='"label=path/to/model.zip" (repeat)')
ap.add_argument("--seed", type=int, default=5019)
ap.add_argument("--n-drones", type=int, default=3)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--max-steps", type=int, default=600)
ap.add_argument("--maps", default="lake_shore,urban_interface")
ap.add_argument("--fire-age-obs", action="store_true")
ap.add_argument("--others-trail", action="store_true")
ap.add_argument("--agent-id", action="store_true")
ap.add_argument("--burnout", type=int, default=0, help="burn-out map rule for every policy (0 = off)")
ap.add_argument("--most-likely", action="store_true", help="most likely action instead of sampled actions")
ap.add_argument("--title", default=None)
ap.add_argument("--greedy", default="high", help="comma list of greedy versions: high, high_noclaim, medium, medium_noclaim")
ap.add_argument("--frames", default="150,300,450", help="steps saved as PNG (the last step is always saved)")
ap.add_argument("--no-video", action="store_true", help="only the PNG frames (faster)")
ap.add_argument("--out", default="compare.mp4")
args = ap.parse_args()

TERRAIN_COLORS = ["#5b9bd5", "#9e9e9e", "#b9ad94", "#d6e8a8", "#3f7d3b", "#7b2cbf", "#e9c46a"]
FIRE_CMAP = LinearSegmentedColormap.from_list("fire", ["#ffe066", "#ff9f1c", "#e63946", "#7a0010"])
DRONE_COLORS = ["#00b4d8", "#f72585", "#ffd60a", "#80ed99", "#ff7b00"]
LINE_COLORS = ["#0077b6", "#d62828", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
CONF_CMAP = LinearSegmentedColormap.from_list("conf", ["#1d4e89", "#9cc3e6", "#f7f7f7", "#f4a582", "#b2182b"])
ALT_NAMES = ["low", "med", "high"]
TRAIL = 50

W = dict(DEFAULT_W, **V5_W, belief=1.0)
kw = dict(size=args.size, max_steps=args.max_steps, fire_every=1.0, new_rate=0.01, weights=W, altitude=True,
          conf_channel=True, wind=True, wind_obs=True, n_drones=args.n_drones, swarm_reward="indep", map_types=args.maps,
          fire_age_obs=args.fire_age_obs, others_trail=args.others_trail, agent_id=args.agent_id, burnout=args.burnout)
pols = []
for spec in args.model:
    label, path = spec.rsplit("=", 1)
    pols.append((label, SwarmPPO(PPO.load(path, device="cpu"), args.most_likely)))
GREEDY = {"high": ("Greedy flying high (one fire per drone)", 2, True),
          "high_noclaim": ("Greedy flying high, no task allocation", 2, False),
          "medium": ("Greedy, medium altitude (one fire per drone)", 1, True),
          "medium_noclaim": ("Greedy, medium altitude, no task allocation", 1, False)}
for g in [x for x in args.greedy.split(",") if x]:
    label, alt, claims = GREEDY[g]
    pols.append((label, SwarmGreedy(alt, claims=claims)))

runs = []
for name, pol in pols:
    torch.manual_seed(args.seed)
    c = PoCSwarm(**kw).reset(seed=args.seed)
    pol.reset(c)
    fr, iou, paths, done = [], [], [[] for _ in range(args.n_drones)], False
    while not done:
        _, done, parts = c.step(pol.act(c))
        iou.append(parts[0]["acc"])
        for i, d in enumerate(c.drones):
            paths[i].append(d["pos"].copy())
        age = np.where(c.seen, np.minimum(255, c.t - c.last_seen), 255).astype(np.uint8)
        conf = np.round(255 / (1 + np.exp(-c.L))).astype(np.uint8)
        fr.append(dict(fire=c.world.fire_map().copy(), burnt=c.world.burnt.copy(), B=c.B.copy(), age=age, conf=conf,
                       seen=c.seen.copy(), ghost=int((c.B & ~c.world.burning).sum()),
                       missed=int((c.world.burning & ~c.B).sum()),
                       drones=[dict(pos=d["pos"].copy(), alt=d["alt"], alive=d["alive"]) for d in c.drones],
                       paths=[np.array(p[-TRAIL:]) for p in paths], found=sum(f[3] >= 0 for f in c.foci),
                       foci=len(c.foci), m=c.metrics(), wind=(c.world.wind_dir, c.world.wind_speed)))
    runs.append(dict(name=name, fr=fr, iou=np.array(iou), world=c.world))

K, T, n, N = len(runs), len(runs[0]["fr"]), args.size, args.n_drones
fig = plt.figure(figsize=(5.2 * K, 15.6), dpi=85)
gs = fig.add_gridspec(3, K, height_ratios=[1.5, 1.5, 1], left=0.035, right=0.985, top=0.905, bottom=0.075,
                      wspace=0.10, hspace=0.30)
fig.suptitle(args.title or f"Same mission, {K} ways to fly {N} drones", fontsize=15, fontweight="bold")
UNSEEN = all(m in ("lake_shore", "urban_interface") for m in args.maps.split(","))
fig.text(0.5, 0.95, f"Mission {args.seed} on a map type {'never seen in training' if UNSEEN else 'used in training'}. Black outline = the swarm's shared "
         f"fire map; squares = each drone's view (bigger = higher). Swarms: {'most likely' if args.most_likely else 'sampled'} actions.",
         ha="center", fontsize=10.5, style="italic")


def base(ax, w):
    rgb = np.array([to_rgb(x) for x in TERRAIN_COLORS])[w.terrain] * (0.65 + 0.35 * hillshade(w.elev, w.cell_m))[..., None]
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    bar = 100 / w.cell_m
    ax.add_patch(Rectangle((3, n - 7), bar, 1.4, color="black", zorder=6))
    ax.text(3 + bar / 2, n - 8, "100 m", ha="center", va="bottom", fontsize=8, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))


def world_panel(ax, run, col):
    base(ax, run["world"])
    a = dict(ax=ax)
    a["burnt"] = ax.imshow(np.ma.masked_all((n, n)), cmap=ListedColormap(["#2f2f2f"]), alpha=0.88, interpolation="nearest")
    a["fire"] = ax.imshow(np.ma.masked_all((n, n)), cmap=FIRE_CMAP, vmin=0.3, vmax=1, interpolation="nearest")
    a["known"] = ax.contour(np.zeros((n, n)), levels=[0.5])
    a["drones"] = []
    for i in range(N):
        dc = DRONE_COLORS[i % len(DRONE_COLORS)]
        trail, = ax.plot([], [], "-", color=dc, lw=1.4, alpha=0.9, zorder=8)
        dot, = ax.plot([], [], "o", ms=9, mfc=dc, mec="black", mew=1.3, zorder=10)
        rect = Rectangle((0, 0), 1, 1, fill=False, ec=dc, lw=2.0, zorder=9)
        ax.add_patch(rect)
        a["drones"].append((trail, dot, rect))
    a["title"] = ax.set_title("", fontsize=11, fontweight="bold", color=col)
    for s in ax.spines.values():
        s.set_edgecolor(col); s.set_linewidth(3)
    a["txt"] = ax.text(0.01, -0.03, "", transform=ax.transAxes, va="top", ha="left", fontsize=9.5, family="monospace")
    a["arrow"] = None
    return a


P = [world_panel(fig.add_subplot(gs[0, k]), r, LINE_COLORS[k]) for k, r in enumerate(runs)]


def map_panel(ax, col):
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(3)
    a = dict(ax=ax, img=ax.imshow(np.ones((n, n, 3)), interpolation="nearest"))
    a["known"] = ax.contour(np.zeros((n, n)), levels=[0.5])
    a["real"] = ax.contour(np.zeros((n, n)), levels=[0.5])
    a["drones"] = []
    for i in range(N):
        dc = DRONE_COLORS[i % len(DRONE_COLORS)]
        dot, = ax.plot([], [], "o", ms=7, mfc=dc, mec="black", mew=1.1, zorder=10)
        rect = Rectangle((0, 0), 1, 1, fill=False, ec=dc, lw=1.6, zorder=9)
        ax.add_patch(rect)
        a["drones"].append((None, dot, rect))
    a["title"] = ax.set_title("", fontsize=10.5)
    return a


CONF_LUT = (CONF_CMAP(np.linspace(0, 1, 256))[:, :3]).astype(np.float32)


def map_rgb(f):
    rgb = CONF_LUT[f["conf"]]
    fade = (np.minimum(f["age"], 60) / 60.0 * 0.75)[..., None]
    rgb = rgb * (1 - fade) + fade                                   # not looked at for a while -> washed out
    rgb[~f["seen"]] = 0.55                                          # never seen -> grey
    return rgb


M = [map_panel(fig.add_subplot(gs[1, k]), LINE_COLORS[k]) for k in range(K)]
axI = fig.add_subplot(gs[2, :max(1, K - 1)])
axM = fig.add_subplot(gs[2, K - 1]) if K > 1 else None
lines = [axI.plot([], [], color=LINE_COLORS[k], lw=1.6, alpha=0.9, label=r["name"])[0] for k, r in enumerate(runs)]
axI.set_xlim(0, T); axI.set_ylim(0, 1.02); axI.grid(alpha=0.3); axI.legend(loc="upper right", fontsize=9)
axI.set_title("Accuracy of the shared fire map at each step (IoU with the real fire)", fontsize=11)
axI.set_xlabel("step"); axI.set_ylabel("IoU")
cum = [np.cumsum(r["iou"]) / np.arange(1, T + 1) for r in runs]
if axM is not None:
    mlines = [axM.plot([], [], color=LINE_COLORS[k], lw=2.2)[0] for k in range(K)]
    lo = min(c[min(T - 1, 60):].min() for c in cum)
    axM.set_xlim(0, T); axM.set_ylim(max(0, lo - 0.05), min(1.0, max(c.max() for c in cum) + 0.05)); axM.grid(alpha=0.3)
    axM.set_title("Mean IoU so far (the evaluated number)", fontsize=11)
    axM.set_xlabel("step")
    mtxt = [axM.text(0.98, 0.04 + 0.08 * k, "", transform=axM.transAxes, ha="right", fontsize=10, fontweight="bold",
                     color=LINE_COLORS[k]) for k in range(K)]

handles = [Patch(fc=TERRAIN_COLORS[k], ec="grey", label=TERRAIN_NAMES[k]) for k in range(7)]
handles += [Patch(fc="#2f2f2f", label="burnt"), Patch(fc="#e63946", label="fire"),
            Line2D([], [], color="black", lw=1.5, label="shared fire map"),
            Line2D([], [], color=DRONE_COLORS[0], lw=2, marker="o", mec="black", label="drone, view and trail")]
fig.legend(handles=handles, loc="lower center", ncol=11, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.003))
fig.legend(handles=[Patch(fc="#b2182b", label="own map: sure fire"), Patch(fc="#1d4e89", label="sure no fire"),
                    Patch(fc="#f7f7f7", ec="grey", label="unsure / not looked at for 60+ steps"),
                    Patch(fc="#8c8c8c", label="never seen"), Line2D([], [], color="black", lw=1.5, label="fire on its map"),
                    Line2D([], [], color="#e63946", lw=1.5, ls="--", label="real fire")],
           loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.017))
fig.text(0.5, 0.596, "What each team knows: its own shared map", ha="center", fontsize=12, fontweight="bold")

import contextlib
save_at = {int(x) for x in args.frames.split(",") if x} | {T}
writer = FFMpegWriter(fps=15, bitrate=4000)
with (contextlib.nullcontext() if args.no_video else writer.saving(fig, args.out, dpi=85)):
    for t in range(T):
        if args.no_video and t + 1 not in save_at:
            continue
        for k, run in enumerate(runs):
            f, a = run["fr"][t], P[k]
            a["burnt"].set_data(np.ma.masked_where(~f["burnt"], f["burnt"].astype(float)))
            a["fire"].set_data(np.ma.masked_where(f["fire"] <= 0, np.maximum(f["fire"], 0.3)))
            a["known"].remove()
            a["known"] = (a["ax"].contour(f["B"].astype(float), levels=[0.5], colors="black", linewidths=1.2, zorder=7)
                          if f["B"].any() else a["ax"].contour(np.zeros((n, n)), levels=[0.5]))
            for (trail, dot, rect), d, p in zip(a["drones"], f["drones"], f["paths"]):
                trail.set_data(p[:, 0], p[:, 1])
                dot.set_data([d["pos"][0]], [d["pos"][1]])
                dot.set_marker("o" if d["alive"] else "x")
                r = R_ALT[d["alt"]]
                rect.set_bounds(d["pos"][0] - r - 0.5, d["pos"][1] - r - 0.5, 2 * r + 1, 2 * r + 1)
            a["title"].set_text(f"{run['name']}\nIoU now {run['iou'][t]:.2f}   mean so far {cum[k][t]:.3f}")
            m = f["m"]
            a["txt"].set_text(f"fires found {f['found']}/{f['foci']}   fire age {m['fire_age']:4.1f}\n"
                              f"forgotten {m['forgotten']:.2f}   map seen {m['seen_frac']:.2f}")
            if a["arrow"] is not None:
                a["arrow"].remove()
            ang, spd = f["wind"]
            L, c0 = (4 + 8 * spd) * n / 64, 8 * n / 64
            x0, y0 = c0 - 0.5 * L * np.cos(ang), c0 - 0.5 * L * np.sin(ang)
            a["arrow"] = a["ax"].annotate("", xy=(x0 + L * np.cos(ang), y0 + L * np.sin(ang)), xytext=(x0, y0),
                                          arrowprops=dict(arrowstyle="-|>", color="white", lw=3, mutation_scale=22,
                                                          path_effects=[pe.withStroke(linewidth=5, foreground="black")]),
                                          zorder=11)
            mp = M[k]
            mp["img"].set_data(map_rgb(f))
            for key in ("known", "real"):
                mp[key].remove()
            mp["known"] = (mp["ax"].contour(f["B"].astype(float), levels=[0.5], colors="black", linewidths=1.2, zorder=7)
                           if f["B"].any() else mp["ax"].contour(np.zeros((n, n)), levels=[0.5]))
            real = (f["fire"] > 0).astype(float)
            mp["real"] = (mp["ax"].contour(real, levels=[0.5], colors="#e63946", linewidths=1.3, linestyles="--",
                                           zorder=7) if real.any() else mp["ax"].contour(np.zeros((n, n)), levels=[0.5]))
            for (_, dot, rect), d in zip(mp["drones"], f["drones"]):
                dot.set_data([d["pos"][0]], [d["pos"][1]])
                r = R_ALT[d["alt"]]
                rect.set_bounds(d["pos"][0] - r - 0.5, d["pos"][1] - r - 0.5, 2 * r + 1, 2 * r + 1)
            mp["title"].set_text(f"on its map but not burning: {f['ghost']}   burning but not on its map: {f['missed']}")
            lines[k].set_data(np.arange(t + 1), run["iou"][:t + 1])
            if axM is not None:
                mlines[k].set_data(np.arange(t + 1), cum[k][:t + 1])
                mtxt[k].set_text(f"{run['name'].split(' (')[0]}: {cum[k][t]:.3f}")
        if not args.no_video:
            writer.grab_frame()
        if t + 1 in save_at:
            fig.savefig(args.out.replace(".mp4", f"_step{t + 1}.png"), dpi=85)
for r, c in zip(runs, cum):
    print(f"{r['name']}: mean IoU {c[-1]:.3f}", {k: round(v, 3) for k, v in r["fr"][-1]["m"].items()
                                                 if k in ("foci_found", "forgotten", "seen_frac", "fire_age")})
