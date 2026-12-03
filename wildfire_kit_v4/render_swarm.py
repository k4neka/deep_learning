"""
Video of one swarm mission: the trained swarm next to greedy with task allocation, same mission (2 Dec 2026).
Run from wildfire_kit_v4 (needs ffmpeg):
    python render_swarm.py runs/swarm_indep_prox_long/model.zip --seed 5008 --out swarm_5008.mp4
Panels: the swarm on the real map (fire, burnt, the shared fire map as a black outline, each drone with its view and
trail; the view grows with altitude), the swarm's shared confidence map (blue = sure no fire, red = sure fire, dashed =
real fire), greedy, the IoU of both over time and how much the drones' views overlap. Also writes PNG frames of steps
150, 300, 450 and the last one.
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
from stable_baselines3 import PPO
from poc import DEFAULT_W, V5_W, R_ALT
from swarm_poc import PoCSwarm, SwarmPPO, SwarmGreedy
from maps_gallery import hillshade
from world import TERRAIN_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--seed", type=int, default=5008)
ap.add_argument("--n-drones", type=int, default=3)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--max-steps", type=int, default=600)
ap.add_argument("--fire-every", type=float, default=1.0)
ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
ap.add_argument("--out", default="swarm.mp4")
ap.add_argument("--title", default=None)
ap.add_argument("--sampled", action="store_true", help="sample actions from the policy instead of taking the most likely one")
ap.add_argument("--fire-age-obs", action="store_true", help="the model was trained with --fire-age-obs")
ap.add_argument("--others-trail", action="store_true", help="the model was trained with --others-trail")
ap.add_argument("--greedy-high", action="store_true", help="compare with greedy flying high instead of medium")
ap.add_argument("--agent-id", action="store_true", help="the model was trained with --agent-id")
args = ap.parse_args()

TERRAIN_COLORS = ["#5b9bd5", "#9e9e9e", "#b9ad94", "#d6e8a8", "#3f7d3b", "#7b2cbf", "#e9c46a"]
FIRE_CMAP = LinearSegmentedColormap.from_list("fire", ["#ffe066", "#ff9f1c", "#e63946", "#7a0010"])
CONF_CMAP = LinearSegmentedColormap.from_list("conf", ["#1d4e89", "#9cc3e6", "#f7f7f7", "#f4a582", "#b2182b"])
DRONE_COLORS = ["#00b4d8", "#f72585", "#ffd60a", "#80ed99", "#ff7b00"]
ALT_NAMES = ["low", "med", "high"]
TRAIL = 50

model = PPO.load(args.model, device="cpu")
n_ch = model.observation_space.shape[0] - int(args.fire_age_obs) - int(args.others_trail) - int(args.agent_id)
W = dict(DEFAULT_W, **V5_W, belief=1.0)
kw = dict(size=args.size, max_steps=args.max_steps, fire_every=args.fire_every, new_rate=0.01, weights=W, altitude=True,
          conf_channel=True, wind=True, wind_obs=n_ch in (13, 14), n_drones=args.n_drones, swarm_reward="indep",
          others_channel=n_ch in (12, 14), map_types=args.maps, fire_age_obs=args.fire_age_obs,
          others_trail=args.others_trail, agent_id=args.agent_id)

runs = []
import torch
torch.manual_seed(args.seed)
swarm_name = "Swarm (PPO, sampled actions)" if args.sampled else "Swarm (PPO, shared policy)"
for name, pol in [(swarm_name, SwarmPPO(model, not args.sampled)), ("Greedy flying high, one fire per drone" if args.greedy_high else "Greedy, one fire per drone",
                    SwarmGreedy(2 if args.greedy_high else 1))]:
    c = PoCSwarm(**kw).reset(seed=args.seed)
    pol.reset(c)
    fr, iou, ov, paths, done = [], [], [], [[] for _ in range(args.n_drones)], False
    while not done:
        _, done, parts = c.step(pol.act(c))
        iou.append(parts[0]["acc"])
        alive = [d["alive"] for d in c.drones]
        ov.append(float(np.mean([p["overlap"] for p, a in zip(parts, alive) if a])) if any(alive) else 0.0)
        for i, d in enumerate(c.drones):
            paths[i].append(d["pos"].copy())
        fr.append(dict(fire=c.world.fire_map().copy(), burnt=c.world.burnt.copy(), B=c.B.copy(), L=c.L.copy(),
                       drones=[dict(pos=d["pos"].copy(), alt=d["alt"], alive=d["alive"]) for d in c.drones],
                       paths=[np.array(p[-TRAIL:]) for p in paths], found=sum(f[3] >= 0 for f in c.foci),
                       foci=len(c.foci), m=c.metrics(), wind=(c.world.wind_dir, c.world.wind_speed)))
    runs.append(dict(name=name, fr=fr, iou=np.array(iou), ov=np.array(ov), world=c.world))

T, n, N = len(runs[0]["fr"]), args.size, args.n_drones
fig = plt.figure(figsize=(15, 9.6), dpi=85)
gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], left=0.03, right=0.985, top=0.855, bottom=0.12, wspace=0.12, hspace=0.32)
fig.suptitle(args.title or f"Swarm of {N} drones vs. greedy with task allocation — 128 × 128 map, strong wind, fire every step",
             fontsize=14, fontweight="bold")
fig.text(0.5, 0.925, f"Same mission (seed {args.seed}). The drones share one confidence map; each square is a drone's view "
         "(bigger = higher, noisier). Trained reward: own look + overlap penalty.", ha="center", fontsize=10, style="italic")


def base(ax, w):
    rgb = np.array([to_rgb(x) for x in TERRAIN_COLORS])[w.terrain] * (0.65 + 0.35 * hillshade(w.elev, w.cell_m))[..., None]
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    bar = 100 / w.cell_m
    ax.add_patch(Rectangle((3, n - 7), bar, 1.4, color="black", zorder=6))
    ax.text(3 + bar / 2, n - 8, "100 m", ha="center", va="bottom", fontsize=8, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))


def drones_artists(ax):
    arts = []
    for i in range(N):
        col = DRONE_COLORS[i % len(DRONE_COLORS)]
        trail, = ax.plot([], [], "-", color=col, lw=1.4, alpha=0.9, zorder=8)
        dot, = ax.plot([], [], "o", ms=9, mfc=col, mec="black", mew=1.3, zorder=10)
        rect = Rectangle((0, 0), 1, 1, fill=False, ec=col, lw=2.0, zorder=9)
        ax.add_patch(rect)
        arts.append((trail, dot, rect))
    return arts


def world_panel(ax, run):
    base(ax, run["world"])
    a = dict(ax=ax)
    a["burnt"] = ax.imshow(np.ma.masked_all((n, n)), cmap=ListedColormap(["#2f2f2f"]), alpha=0.88, interpolation="nearest")
    a["fire"] = ax.imshow(np.ma.masked_all((n, n)), cmap=FIRE_CMAP, vmin=0.3, vmax=1, interpolation="nearest")
    a["known"] = ax.contour(np.zeros((n, n)), levels=[0.5])
    a["drones"] = drones_artists(ax)
    a["title"] = ax.set_title("", fontsize=11, fontweight="bold")
    a["txt"] = ax.text(0.01, -0.035, "", transform=ax.transAxes, va="top", ha="left", fontsize=9.5, family="monospace")
    a["arrow"] = None
    return a


def place(a, f):
    for (trail, dot, rect), d, p in zip(a["drones"], f["drones"], f["paths"]):
        trail.set_data(p[:, 0], p[:, 1])
        dot.set_data([d["pos"][0]], [d["pos"][1]])
        dot.set_marker("o" if d["alive"] else "x")
        r = R_ALT[d["alt"]]
        rect.set_bounds(d["pos"][0] - r - 0.5, d["pos"][1] - r - 0.5, 2 * r + 1, 2 * r + 1)


P = [world_panel(fig.add_subplot(gs[0, 0]), runs[0]), None, world_panel(fig.add_subplot(gs[0, 2]), runs[1])]
axC = fig.add_subplot(gs[0, 1])
axC.set_xlim(-0.5, n - 0.5); axC.set_ylim(n - 0.5, -0.5); axC.set_xticks([]); axC.set_yticks([])
cimg = axC.imshow(np.zeros((n, n)), cmap=CONF_CMAP, vmin=0, vmax=1, interpolation="nearest")
creal = axC.contour(np.zeros((n, n)), levels=[0.5])
cdr = drones_artists(axC)
axC.set_title("Swarm's shared confidence map\n(fire enters the map only at maximum confidence)", fontsize=11, fontweight="bold")
cb = fig.colorbar(cimg, cax=axC.inset_axes([0.06, -0.09, 0.88, 0.035]), orientation="horizontal")
cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["sure: no fire", "unknown", "sure: fire"]); cb.ax.tick_params(labelsize=8)

axI = fig.add_subplot(gs[1, 0:2])
lines = [axI.plot([], [], color=cc, lw=2.2, label=r["name"])[0] for cc, r in zip(["#0077b6", "#2ca02c"], runs)]
axI.set_xlim(0, T); axI.set_ylim(0, 1.02); axI.grid(alpha=0.3); axI.legend(loc="upper right", fontsize=9)
axI.set_title("Accuracy of the shared fire map at each step (IoU with the real fire)", fontsize=10.5)
axI.set_xlabel("step")
axO = fig.add_subplot(gs[1, 2])
ovl = [axO.plot([], [], color=cc, lw=1.8, label=lab)[0] for cc, lab in zip(["#0077b6", "#2ca02c"], ["Swarm", "Greedy"])]
axO.set_xlim(0, T); axO.set_ylim(0, 1.02); axO.grid(alpha=0.3); axO.legend(fontsize=8, loc="upper right")
axO.set_title("Overlap: share of a drone's view another drone also sees\n(running mean over 20 steps)", fontsize=10)
axO.set_xlabel("step")

handles = [Patch(fc=TERRAIN_COLORS[k], ec="grey", label=TERRAIN_NAMES[k]) for k in range(7)]
handles += [Patch(fc="#2f2f2f", label="burnt"), Patch(fc="#e63946", label="fire"),
            Line2D([], [], color="black", lw=1.5, label="shared fire map"),
            Line2D([], [], color="black", lw=1.3, ls="--", label="real fire (middle)"),
            Line2D([], [], color=DRONE_COLORS[0], lw=2, marker="o", mec="black", label="drone, view and trail")]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))


def smooth(x, k=20):
    c = np.cumsum(np.insert(x, 0, 0.0))
    return np.array([(c[t + 1] - c[max(0, t + 1 - k)]) / min(k, t + 1) for t in range(len(x))])


ov_s = [smooth(r["ov"]) for r in runs]
writer = FFMpegWriter(fps=15, bitrate=3500)
with writer.saving(fig, args.out, dpi=85):
    for t in range(T):
        for k, run in enumerate(runs):
            f, a = run["fr"][t], P[2 * k]
            a["burnt"].set_data(np.ma.masked_where(~f["burnt"], f["burnt"].astype(float)))
            a["fire"].set_data(np.ma.masked_where(f["fire"] <= 0, np.maximum(f["fire"], 0.3)))
            a["known"].remove()
            a["known"] = (a["ax"].contour(f["B"].astype(float), levels=[0.5], colors="black", linewidths=1.2, zorder=7)
                          if f["B"].any() else a["ax"].contour(np.zeros((n, n)), levels=[0.5]))
            place(a, f)
            alts = " ".join(ALT_NAMES[d["alt"]] if d["alive"] else "LOST" for d in f["drones"])
            a["title"].set_text(f"{run['name']}\nIoU {run['iou'][t]:.2f}   altitudes: {alts}")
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
            lines[k].set_data(np.arange(t + 1), run["iou"][:t + 1])
            ovl[k].set_data(np.arange(t + 1), ov_s[k][:t + 1])
        f = runs[0]["fr"][t]
        cimg.set_data(1 / (1 + np.exp(-f["L"])))
        creal.remove()
        real = (f["fire"] > 0).astype(float)
        creal = (axC.contour(real, levels=[0.5], colors="black", linewidths=1.2, linestyles="--", zorder=7)
                 if real.any() else axC.contour(np.zeros((n, n)), levels=[0.5]))
        place(dict(drones=cdr), f)
        writer.grab_frame()
        if t + 1 in (150, 300, 450, T):
            fig.savefig(args.out.replace(".mp4", f"_step{t + 1}.png"), dpi=85)
for r in runs:
    print(r["name"], "mean IoU %.3f" % r["iou"].mean(), "overlap %.2f" % r["ov"].mean(),
          {k: round(v, 3) for k, v in r["fr"][-1]["m"].items() if k in ("iou", "foci_found", "forgotten", "seen_frac")})
