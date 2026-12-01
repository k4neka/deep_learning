"""
Video of one mission: Strategy A with altitude and the confidence map (v5 "conf" or v6) next to the greedy baseline.
Run from wildfire_kit_v4:
    python render_poc_v5.py runs/v5_conf_s0_fe1/model.zip --seed 5017 --fire-every 1 --out conf_5017.mp4
    python render_poc_v5.py runs/v6_wind_s0_fe1/model.zip --wind --seed 5017 --fire-every 1 --out wind_5017.mp4
    python render_poc_v5.py runs/big_confwind_s0_fe1/model.zip --size 128 --wind --out big_5017.mp4
Also writes PNG frames of steps 100, 200 and the last one next to the video. Needs ffmpeg.
Panels: PPO on the real map (fire, burnt, its fire map as a black outline, its view; the view grows with altitude),
the confidence map of PPO (blue = sure there is no fire, red = sure there is fire, dashed = real fire), greedy,
the IoU of both over time and the altitude chosen by PPO.
"""
import argparse, sys, os; sys.path.insert(0, os.getcwd())
import io, numpy as np, torch
_o = torch.load
torch.load = lambda f,*a,**k: _o(io.BytesIO(f.read()) if hasattr(f,'read') and not isinstance(f,io.BytesIO) else f,*a,**k)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from stable_baselines3 import PPO
import train_ppo, train_poc
from poc import PoCCore, Greedy, DEFAULT_W, V5_W, R_ALT, LMAX
from maps_gallery import hillshade
from world import TERRAIN_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--seed", type=int, default=5017, help="mission (the final evaluation uses 5000-5029)")
ap.add_argument("--fire-every", type=float, default=1.0)
ap.add_argument("--wind", action="store_true", help="strong wind (v6); the wind channels are used if the model has them")
ap.add_argument("--size", type=int, default=64, help="map size (128 for the big-map models)")
ap.add_argument("--max-steps", type=int, default=None, help="mission length (default 300 on 64, 600 on 128)")
ap.add_argument("--maps", default="rolling_hills,mountain_valley,dense_forest,farmland")
ap.add_argument("--out", default="poc_v5.mp4")
ap.add_argument("--title", default=None)
args = ap.parse_args()
MODEL, SEED, FE, OUT = args.model, args.seed, args.fire_every, args.out
TITLE = args.title or ("Strategy A with altitude and a confidence map vs. greedy" + (", strong wind" if args.wind else "")
                       + f" — fire every {FE:g} step(s)")
TERRAIN_COLORS = ["#5b9bd5", "#9e9e9e", "#b9ad94", "#d6e8a8", "#3f7d3b", "#7b2cbf", "#e9c46a"]
FIRE_CMAP = LinearSegmentedColormap.from_list("fire", ["#ffe066", "#ff9f1c", "#e63946", "#7a0010"])
CONF_CMAP = LinearSegmentedColormap.from_list("conf", ["#1d4e89", "#9cc3e6", "#f7f7f7", "#f4a582", "#b2182b"])
ALT_NAMES = ["low", "medium", "high"]
W = dict(DEFAULT_W, **V5_W); W['belief'] = 1.0
pk = dict(features_extractor_class=train_ppo.SmallCNN, features_extractor_kwargs=dict(features_dim=128), normalize_images=False)
model = PPO.load(MODEL, device='cpu', custom_objects=dict(policy_kwargs=pk))
n_ch = model.observation_space.shape[0]
wind_obs = n_ch == 13
assert n_ch in (11, 13), f"expects a v5 conf / v6 model (11 or 13 input channels), got {n_ch}"
pols = [("PPO (Strategy A, confidence map)", train_poc.PPOPolicy(model, True)), ("Greedy (fixed medium altitude)", Greedy())]
cols = ["#00b4d8", "#2ca02c"]
TRAIL = 40
kw = dict(size=args.size, max_steps=args.max_steps or (300 if args.size == 64 else 600), fire_every=FE, new_rate=0.01, map_types=args.maps, weights=W, altitude=True, conf_channel=True,
          wind=args.wind, wind_obs=wind_obs)

runs = []
for name, pol in pols:
    c = PoCCore(**kw); c.reset(seed=SEED); pol.reset(c)
    fr, done, iou, path = [], False, [], []
    while not done:
        r, done, p = c.step(pol.act(c))
        iou.append(p['acc']); path.append(c.pos.copy())
        fresh = np.clip(1 - (c.t - c.last_seen) / 60.0, 0, 1); fresh[~c.seen] = 0
        fr.append(dict(fire=c.world.fire_map().copy(), burnt=c.world.burnt.copy(), fresh=fresh, B=c.B.copy(),
                       L=c.L.copy(), pos=c.pos.copy(), alt=c.alt, rad=c.radius(), health=c.health, alive=c.alive,
                       path=np.array(path[-TRAIL:]), found=sum(f[3] >= 0 for f in c.foci), foci=len(c.foci),
                       m=c.metrics(), wind=(c.world.wind_dir, c.world.wind_speed, c.world.wind_text()[0])))
    runs.append(dict(name=name, fr=fr, iou=np.array(iou), world=c.world))

T = len(runs[0]['fr']); n = args.size
fig = plt.figure(figsize=(15, 9.6), dpi=85)
gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], left=0.03, right=0.985, top=0.855, bottom=0.12, wspace=0.12, hspace=0.32)
fig.suptitle(TITLE, fontsize=14, fontweight="bold")


def world_panel(ax, run, col):
    w = run['world']
    rgb = np.array([to_rgb(x) for x in TERRAIN_COLORS])[w.terrain] * (0.65 + 0.35 * hillshade(w.elev, w.cell_m))[..., None]
    ax.imshow(rgb, interpolation="nearest")
    a = dict(ax=ax)
    a['burnt'] = ax.imshow(np.ma.masked_all((n, n)), cmap=ListedColormap(["#2f2f2f"]), alpha=0.88, interpolation="nearest")
    a['fire'] = ax.imshow(np.ma.masked_all((n, n)), cmap=FIRE_CMAP, vmin=0.3, vmax=1, interpolation="nearest")
    a['fog'] = ax.imshow(np.zeros((n, n)), cmap="Greys", vmin=0, vmax=1, alpha=0.0, interpolation="nearest")
    a['known'] = ax.contour(np.zeros((n, n)), levels=[0.5])
    finish(ax, a, col, w)
    return a


def finish(ax, a, col, w):
    a['trail'], = ax.plot([], [], "--", color="white", lw=1.6, alpha=0.95, zorder=8)
    a['dot'], = ax.plot([], [], "o", ms=11, mfc=col, mec="black", mew=1.5, zorder=10)
    a['rect'] = Rectangle((0, 0), 15, 15, fill=False, ec=col, lw=2.2, zorder=9); ax.add_patch(a['rect'])
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    bar = 100 / w.cell_m
    ax.add_patch(Rectangle((2, n - 4), bar, 0.8, color="black", zorder=6))
    ax.text(2 + bar / 2, n - 4.6, "100 m", ha="center", va="bottom", fontsize=8, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    a['title'] = ax.set_title("", fontsize=11, fontweight="bold")
    a['txt'] = ax.text(0.01, -0.035, "", transform=ax.transAxes, va="top", ha="left", fontsize=9.5, family="monospace")


P = [world_panel(fig.add_subplot(gs[0, 0]), runs[0], cols[0]), None, world_panel(fig.add_subplot(gs[0, 2]), runs[1], cols[1])]
axC = fig.add_subplot(gs[0, 1]); c_ = dict(ax=axC)
c_['img'] = axC.imshow(np.zeros((n, n)), cmap=CONF_CMAP, vmin=0, vmax=1, interpolation="nearest")
c_['real'] = axC.contour(np.zeros((n, n)), levels=[0.5])
finish(axC, c_, cols[0], runs[0]['world'])
cb = fig.colorbar(c_['img'], cax=axC.inset_axes([0.06, -0.09, 0.88, 0.035]), orientation="horizontal")
cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["sure: no fire", "unknown", "sure: fire"]); cb.ax.tick_params(labelsize=8)
P[1] = c_

axI = fig.add_subplot(gs[1, 0:2])
lines = [axI.plot([], [], color=cc, lw=2.2, label=r['name'])[0] for cc, r in zip(["#0077b6", "#2ca02c"], runs)]
axI.set_xlim(0, T); axI.set_ylim(0, 1.02); axI.grid(alpha=0.3); axI.legend(loc="upper right", fontsize=9)
axI.set_title("Accuracy of the fire map at each step (IoU: overlap of the drone's map with the real fire)", fontsize=10.5)
axI.set_xlabel("step")
axA = fig.add_subplot(gs[1, 2])
altl, = axA.step([], [], where="post", color="#0077b6", lw=2.2, label="PPO altitude")
axA.axhline(1, color="#2ca02c", lw=1.5, ls="--", label="greedy altitude (medium)")
axA.set_xlim(0, T); axA.set_ylim(-0.15, 2.3); axA.set_yticks([0, 1, 2], ["low\n7×7 view\nperfect", "medium\n15×15\n5% miss", "high\n31×31\n15% miss"], fontsize=8)
axA.grid(alpha=0.3); axA.set_xlabel("step"); axA.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
axA.set_title("Altitude chosen by PPO at each step", fontsize=10.5)

handles = [Patch(fc=TERRAIN_COLORS[k], ec="grey", label=TERRAIN_NAMES[k]) for k in range(7)]
handles += [Patch(fc="#2f2f2f", label="burnt"), Patch(fc="#e63946", label="fire"),
            Line2D([], [], color="black", lw=1.5, label="fire on the drone's map (only when confident)"),
            Line2D([], [], color="black", lw=1.3, ls="--", label="real fire (middle panel)"),
            Patch(fc="#9e9e9e", alpha=0.6, label="grey veil = not seen recently"),
            Line2D([], [], color=cols[0], lw=2, marker="o", mec="black", label="drone and its view (size = altitude)")]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
fig.text(0.5, 0.925, f"Same mission (seed {SEED}). Fire advances every {FE:g} drone step(s); new fires can start at any time. "
         "Higher = wider view but noisier sensor; low near hot fire damages the drone.", ha="center", fontsize=10, style="italic")


def place(a, f):
    a['trail'].set_data(f['path'][:, 0], f['path'][:, 1]); a['dot'].set_data([f['pos'][0]], [f['pos'][1]])
    r = f['rad']; a['rect'].set_bounds(f['pos'][0] - r - 0.5, f['pos'][1] - r - 0.5, 2 * r + 1, 2 * r + 1)


writer = FFMpegWriter(fps=12, bitrate=3500)
alts, hs = [], []
with writer.saving(fig, OUT, dpi=85):
    for t in range(T):
        for k, run in enumerate(runs):
            f = run['fr'][t]; a = P[2 * k]
            a['burnt'].set_data(np.ma.masked_where(~f['burnt'], f['burnt'].astype(float)))
            a['fire'].set_data(np.ma.masked_where(f['fire'] <= 0, np.maximum(f['fire'], 0.3)))
            a['fog'].set_data(np.full((n, n), 0.55)); a['fog'].set_alpha(np.clip((1 - f['fresh']) * 0.6, 0, 0.6))
            a['known'].remove()
            a['known'] = a['ax'].contour(f['B'].astype(float), levels=[0.5], colors="black", linewidths=1.3, zorder=7) if f['B'].any() \
                else a['ax'].contour(np.zeros((n, n)), levels=[0.5])
            place(a, f)
            m = f['m']
            state = "LOST" if not f['alive'] else f"{ALT_NAMES[f['alt']]} altitude"
            a['title'].set_text(f"{run['name']}\nIoU {run['iou'][t]:.2f}   {state}")
            a['txt'].set_text(f"fires found {f['found']}/{f['foci']}   fire age {m['fire_age']:4.1f}\n"
                              f"forgotten {m['forgotten']:.2f}   health {f['health']:.2f}"
                              + (f"\nwind blowing to the {f['wind'][2]}, speed {f['wind'][1]:.2f}" if args.wind else ""))
            if args.wind:
                if a.get('arrow') is not None:
                    a['arrow'].remove()
                ang, spd = f['wind'][0], f['wind'][1]
                L, c0 = (4 + 8 * spd) * n / 64, 8 * n / 64
                x0, y0 = c0 - 0.5 * L * np.cos(ang), c0 - 0.5 * L * np.sin(ang)
                a['arrow'] = a['ax'].annotate("", xy=(x0 + L * np.cos(ang), y0 + L * np.sin(ang)), xytext=(x0, y0),
                                              arrowprops=dict(arrowstyle="-|>", color="white", lw=3,
                                                              mutation_scale=22,
                                                              path_effects=[pe.withStroke(linewidth=5, foreground="black")]),
                                              zorder=11)
            lines[k].set_data(np.arange(t + 1), run['iou'][:t + 1])
        f = runs[0]['fr'][t]
        c_['img'].set_data(1 / (1 + np.exp(-f['L'])))
        c_['real'].remove()
        real = (f['fire'] > 0).astype(float)
        c_['real'] = axC.contour(real, levels=[0.5], colors="black", linewidths=1.3, linestyles="--", zorder=7) if real.any() \
            else axC.contour(np.zeros((n, n)), levels=[0.5])
        place(c_, f)
        c_['title'].set_text("What PPO believes: confidence that each cell burns\n(fire enters its map only at maximum confidence)")
        alts.append(f['alt']); hs.append(f['health'])
        altl.set_data(np.arange(t + 1), alts)
        writer.grab_frame()
        if t in (99, 199, T - 1):
            fig.savefig(OUT.replace(".mp4", f"_step{t+1}.png"), dpi=85)
for r in runs: print(r['name'], 'mean IoU %.3f' % r['iou'].mean(), {k: round(v, 3) for k, v in r['fr'][-1]['m'].items()})
