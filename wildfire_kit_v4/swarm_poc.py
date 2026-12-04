"""
Strategy A with a swarm (2 Dec 2026): N drones share one confidence map of the fire (poc.py, v5 "conf" version).

Design (literature in the project notes, section 5):
  - One shared map, as if the drones talk to each other (Julian & Kochenderfer 2019, belief-based approach): every
    drone's look updates the same confidence map B / L and the same "last seen" ages.
  - One policy for all drones (parameter sharing; Julian & Kochenderfer; "copy the single controller" = MSTA,
    Viseras et al. 2021; independent PPO, de Witt et al. 2020). Each drone gets its own egocentric observation
    (the single-drone channels) plus one more channel: where the OTHER drones are looking (2x pooled view
    footprints), so it can spread out.
  - Rewards (swarm_reward):
      "team"      every drone gets the whole team's gain (all drones' corrections and age gains); no competition,
                  but a drone cannot tell what it did itself (Julian & Kochenderfer: "credit for all updated cells").
      "indep"     each drone gets what its look would have added if it had looked alone (before the others this
                  step): two drones on the same spot are both paid in full, nothing discourages overlapping. The
                  "no coordination" reference; with w_prox it is the overlap penalty alone.
      "marginal"  each drone gets only what ITS look added to the shared map: the drones look one after the
                  other in a rotating order, so a cell another drone already refreshed this step gives nothing.
                  Looking at fire nobody watches pays; sitting on top of another drone pays nothing (a difference
                  reward: team result with me minus team result without me, Agogino & Tumer; Yanes Luis et al.
                  2025 split a cell's reward between the agents that cover it).
      team_spirit  tau in [0, 1] blends any of these with the team's mean: r_i <- (1 - tau) r_i + tau mean_j r_j
                  ("team spirit", OpenAI Five, Berner et al. 2019; used with MAPPO for UAV fire teams); tau = 0 keeps
                  the drone's own reward, tau = 1 is a pure team reward.
    plus, for every drone, the shared terms of the single drone (map accuracy, forgotten-fire cost) and its own heat
    damage, and optionally w_prox x (share of its view that another drone also covers) as a penalty for overlapping
    (Julian & Kochenderfer: small proximity penalty with more than two aircraft).
  - Single-drone behaviour is the poc.py code: PoCSwarm swaps each drone's state (position, altitude, health) in
    and runs the same move / look / observe code.

Options added after greedy flying high beat the swarm (2 Dec 2026, "v2"; all off by default = earlier runs):
  - w_refresh: a drone's own credit for keeping the known fire fresh. The forgotten-fire cost is the same number
    for every drone, so no drone learns that IT should go back to an old fire. With w_refresh each drone also gets
    w_refresh x (forgotten-fire value just before its look - just after its look): the drones look one after the
    other, so this is exactly the share of the team's forgotten-fire drop that its own look caused (a difference
    reward on that term, like "marginal" for the other terms).
  - fire_age_obs: one more global channel (2x pooled like the others): for each block, the age of the stalest
    believed-burning cell, min(1, age / 60), 0 where no fire is believed. The drones already see the mean age of all
    cells; this shows directly which known fire nobody has looked at for a while (what greedy goes to).
  - others_trail: one more channel: where each other drone was over its last TRAIL steps (newest = 1, fading), so a
    drone can see where the others are heading, not only where they are (greedy hands out fires; ours cannot talk).
  - w_ghost (3 Dec 2026, "v3"): burnt-out fire still on the map. Each step every drone pays w_ghost x (cells the
    map shows burning that no longer burn) / z, the same z as the fix credit (burning cells, at least z_min); on 6
    test missions such cells were 13% of the map's errors-plus-hits, against 44% for missed fire. The drone whose look
    clears them also gets w_ghost x GHOST_CREDIT x (drop of that value caused by its own look), so the drone that
    goes back to check knows it was its look that helped (like w_refresh).
  - voronoi (3 Dec 2026, only with swarm_reward="indep"): spatial ownership (Voronoi regions, as in classic coverage
    control and region-conditioned multi-UAV planning). A drone's own fix / age credit counts in full only for the
    share of its view that is closer to it than to any other drone (cells at equal distance are shared); the rest
    counts x voronoi (0 = only own region pays). Two drones on top of each other then each get half, so one of them
    gains by moving away. None = off.
  - agent_id: one more channel, constant = drone index / (N - 1). With one shared network the drones otherwise cannot
    tell themselves apart (usual remedy in parameter-shared multi-agent RL, e.g. MAPPO); greedy's task allocation
    also depends on drone order, which the imitation can then copy.
  Options added 4 Dec 2026 ("v5", after watching the videos; off by default):
  - burnout=T: a map rule for the whole team (and the baselines): a cell the shared map shows burning that nobody has
    looked at for more than T steps leaves the map (its confidence goes back to "unknown"). A cell burns at most 40
    steps in this fire model (BURN_TIME, fire every step), so after T = 40 it has burnt out for sure; without the rule
    burnt-out fire stays on the map until someone looks again, and once all fire is out a few such cells make the
    IoU 0 for the rest of the mission.
  - w_fire: per-fire attention. The fire on the map is split into fires (connected groups, fragments within 2 cells
    joined); every step each drone pays w_fire x (number of fires none of whose cells anyone has looked at for more
    than FIRE_STALE steps), and the drone whose look makes such a fire fresh again gets w_fire x FIRE_CREDIT. The cell
    rewards make a big fire worth more than a small one, so the drones bunched on one fire; this counts fires.
  - metrics iou_fire (mean IoU over the steps with fire burning) and iou_total (all overlap / all union over the
    mission), next to iou (mean per-step IoU, 1 when nothing burns and nothing is on the map).
  Channel order: single-drone channels, other drones, fire age, trails, drone id (new channels last, so an older model can be
  loaded with zero weights on them).

Training (train_swarm.py): every drone of every world is one slot of an SB3 VecEnv (SwarmVecEnv), so plain PPO
trains the shared policy on all drones' experience.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv, SubprocVecEnv, DummyVecEnv

from scipy.ndimage import label as nd_label, binary_dilation, minimum as nd_minimum
from poc import (PoCCore, MOVES, MOVE, HOVER, UP, DOWN, HEAT, DMG_RATE, OBS, R, R_ALT, AGE_CAP, Lawnmower,
                 step_towards, E_, W_, N_, S_)

TRAIL = 12                                                        # steps of the other drones' trails (others_trail)
GHOST_CREDIT = 10.0                                               # own credit for clearing burnt-out fire (w_ghost)
FIRE_STALE = 20                                                   # a known fire nobody looked at for longer is stale
FIRE_CREDIT = 10.0                                                # own credit for making a stale fire fresh (w_fire)


class PoCSwarm(PoCCore):
    def __init__(self, n_drones=3, swarm_reward="marginal", w_prox=0.0, others_channel=True, team_spirit=0.0,
                 w_refresh=0.0, fire_age_obs=False, others_trail=False, w_ghost=0.0, voronoi=None, agent_id=False,
                 burnout=0, w_fire=0.0, **kw):
        super().__init__(**kw)
        assert swarm_reward in ("team", "marginal", "indep")
        self.n_drones, self.swarm_reward, self.w_prox = n_drones, swarm_reward, w_prox
        self.others_channel = others_channel
        self.team_spirit = team_spirit
        self.w_refresh, self.fire_age_obs, self.others_trail = w_refresh, fire_age_obs, others_trail
        self.w_ghost, self.voronoi, self.agent_id = w_ghost, voronoi, agent_id
        self.burnout, self.w_fire = int(burnout), float(w_fire)
        assert voronoi is None or swarm_reward == "indep", "voronoi works on the indep credit"
        self.n_ch_single = self.n_ch
        self.n_ch = (self.n_ch + (1 if others_channel else 0) + (1 if fire_age_obs else 0) + (1 if others_trail else 0)
                     + (1 if agent_id else 0))

    # ------------------------------------------------------------------ per-drone state
    def _load(self, i):
        d = self.drones[i]
        self.pos, self.alt, self.health, self.alive, self.prev_dir = d["pos"], d["alt"], d["health"], d["alive"], d["prev_dir"]

    def _store(self, i):
        self.drones[i].update(pos=self.pos.copy(), alt=self.alt, health=self.health, alive=self.alive,
                              prev_dir=self.prev_dir)

    def reset(self, seed=None):
        super().reset(seed)                                       # world, shared map, counters (one look at start)
        n, N = self.size, self.n_drones
        xs = [int(round(n * (k + 1) / (N + 1))) for k in range(N)]  # spread along the bottom edge
        self.drones = [dict(pos=np.array([x, n - 2]), alt=1, health=1.0, alive=True, prev_dir=None) for x in xs]
        self.drone_alt_steps = np.zeros((N, 3))
        self.overlap_sum = 0.0
        self.trails = [[d["pos"].copy()] for d in self.drones]
        self.inter_sum = self.union_sum = self.fire_iou_sum = 0.0
        self.fire_iou_n = 0
        for i in range(N):
            self._load(i)
            self._sense()
            self._store(i)
        self._load(0)
        self.order = 0
        return self

    _SNAP = ("B", "L", "det_ever", "burnt_known", "seen", "last_seen")

    def _snapshot(self):
        return ({k: getattr(self, k).copy() for k in self._SNAP}, [f[:] for f in self.foci], self.t_first,
                self.gap_sum, self.gap_n, self.sense_rng.bit_generator.state)

    def _restore(self, snap):
        arrays, foci, self.t_first, self.gap_sum, self.gap_n, rng_state = snap
        for k, v in arrays.items():
            setattr(self, k, v)
        self.foci = foci
        self.sense_rng.bit_generator.state = rng_state

    def _views(self):
        out = []
        for d in self.drones:
            x, y = d["pos"]
            r = R_ALT[d["alt"]] if self.altitude else R
            out.append((max(0, y - r), min(self.size, y + r + 1), max(0, x - r), min(self.size, x + r + 1), d["alive"]))
        return out

    def _overlap(self, views):
        """Share of each drone's view that at least one other drone also covers."""
        n = self.size
        cover = np.zeros((len(views), n, n), dtype=bool)
        for k, (y0, y1, x0, x1, alive) in enumerate(views):
            if alive:
                cover[k, y0:y1, x0:x1] = True
        tot = cover.sum(axis=0)
        out = np.zeros(len(views))
        for k, (y0, y1, x0, x1, alive) in enumerate(views):
            if alive:
                out[k] = float((tot[y0:y1, x0:x1] > 1).mean())
        return out

    def step(self, actions):
        """actions: one action per drone. Returns (rewards per drone, done, parts per drone)."""
        w, wt, n, N = self.world, self.w, self.size, self.n_drones
        rev = np.zeros(N)
        for i in range(N):                                        # 1) every drone moves
            self._load(i)
            a = int(actions[i]) if self.alive else HOVER
            if a in (UP, DOWN):
                self.alt = int(np.clip(self.alt + (1 if a == UP else -1), 0, 2))
                dx, dy = 0, 0
            else:
                dx, dy = MOVES[a]
                old = self.pos.copy()
                self.pos = np.clip(self.pos + MOVE * np.array([dx, dy]), 0, n - 1)
                self.hover += int((self.pos == old).all())
            if (dx, dy) != (0, 0):
                self.moves += 1
                if self.prev_dir is not None and (dx, dy) == (-self.prev_dir[0], -self.prev_dir[1]):
                    rev[i] = 1
                    self.reversals += 1
                self.prev_dir = (dx, dy)
            self._store(i)
            self.trails[i] = (self.trails[i] + [self.pos.copy()])[-TRAIL:]
        self.t += 1                                               # 2) the fire advances once
        self._fire_acc += 1.0 / self.fire_every
        while self._fire_acc >= 1.0 - 1e-9:
            self._fire_acc -= 1.0
            before = self.F_ever.copy()
            w.step()
            self.F_ever |= w.burning
            self._track_foci(before)
        if self.burnout:                                          # burnt out for sure: off the map
            stale = self.B & ((self.t - self.last_seen) > self.burnout)
            if stale.any():
                self.B[stale] = False
                self.L[stale] = np.minimum(self.L[stale], 0.0)
        fix, age_r, dmg, lost = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        order = [(self.order + k) % N for k in range(N)]          # 3) drones look one after the other (rotating)
        self.order = (self.order + 1) % N
        if self.swarm_reward == "indep":                          # credit as if each drone looked alone
            fix_alone, age_alone = np.zeros(N), np.zeros(N)
            for i in range(N):
                self._load(i)
                if self.alive:
                    snap = self._snapshot()
                    fix_alone[i], _, age_alone[i], _ = self._sense()
                    self._restore(snap)
            if self.voronoi is not None:
                own = self._own_share()
                k = own + self.voronoi * (1.0 - own)
                fix_alone, age_alone = fix_alone * k, age_alone * k
        refresh, cleared, freshened = np.zeros(N), np.zeros(N), np.zeros(N)
        for i in order:
            self._load(i)
            if self.alive:
                self.alt_steps[self.alt] += 1
                self.drone_alt_steps[i, self.alt] += 1
                if self.w_refresh:
                    before = self._forget_value()
                if self.w_ghost:
                    g_before = self._ghost_value()
                if self.w_fire:
                    s_before = self._stale_fires()
                f, _nov, a_r, dwell = self._sense()
                if self.w_fire:
                    freshened[i] = s_before - self._stale_fires()
                if self.w_refresh:
                    refresh[i] = before - self._forget_value()
                if self.w_ghost:
                    cleared[i] = g_before - self._ghost_value()
                fix[i], age_r[i] = f, a_r
                self.dwell += int(dwell)
                if self.altitude and self.alt == 0:
                    x, y = self.pos
                    heat = (w.intensity * w.burning)[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max()
                    if heat > HEAT:
                        dmg[i] = min(self.health, DMG_RATE * float(heat))
                        self.health -= dmg[i]
                        self.damage_sum += dmg[i]
                        if self.health <= 1e-9:
                            self.alive, lost[i] = False, 1
            self._store(i)
        self._load(0)
        overlap = self._overlap(self._views())
        self.overlap_sum += float(overlap[[d["alive"] for d in self.drones]].mean()) if any(d["alive"] for d in self.drones) else 0.0
        acc = self.acc()                                          # 4) shared terms
        Fb = w.burning
        self.inter_sum += float((self.B & Fb).sum())
        self.union_sum += float((self.B | Fb).sum())
        if Fb.any():
            self.fire_iou_sum += acc
            self.fire_iou_n += 1
        if w.burning.any():
            self.fire_age_sum += float(np.minimum(60, self.t - self.last_seen[w.burning]).mean())
            self.fire_steps += 1
        forgotten = self._forgotten()
        z = max(float(w.burning.sum()), wt["z_min"])
        if self.swarm_reward == "team":
            fix_c, age_c = np.full(N, fix.sum()), np.full(N, age_r.sum())
        elif self.swarm_reward == "indep":
            fix_c, age_c = fix_alone, age_alone
        else:
            fix_c, age_c = fix, age_r
        r = (wt["acc"] * acc + wt["fix"] * fix_c / z + wt["age"] * age_c - wt["rev"] * rev - wt["forget"] * forgotten
             - wt["dmg"] * dmg - wt["loss"] * lost - self.w_prox * overlap + self.w_refresh * refresh)
        ghost = 0.0
        if self.w_ghost:
            ghost = self._ghost_value()
            r = r - self.w_ghost * ghost + self.w_ghost * GHOST_CREDIT * cleared
        stale_fires = 0
        if self.w_fire:
            stale_fires = self._stale_fires()
            r = r - self.w_fire * stale_fires + self.w_fire * FIRE_CREDIT * freshened
        if self.team_spirit:
            r = (1.0 - self.team_spirit) * r + self.team_spirit * r.mean()
        self.acc_sum += acc
        parts = [dict(acc=acc, fix=fix_c[i] / z, age=age_c[i], rev=rev[i], forget=forgotten, dmg=dmg[i],
                      loss=lost[i], overlap=overlap[i], refresh=refresh[i], ghost=ghost, cleared=cleared[i],
                      stale_fires=stale_fires, freshened=freshened[i])
                 for i in range(N)]
        done = self.t >= self.max_steps or (self.end_on_loss and not any(d["alive"] for d in self.drones))
        return r, done, parts

    def _forget_value(self):
        """The forgotten-fire value of the shared map (mean over believed-burning cells of min(1, age / t_forget)),
        without touching the metric counters; used for each drone's own refresh credit (w_refresh)."""
        if not self.B.any():
            return 0.0
        age = np.minimum(AGE_CAP, self.t - self.last_seen[self.B])
        return float(np.minimum(1.0, age / self.w["t_forget"]).mean())

    def _own_share(self):
        """Per drone: share of its view closer to it than to any other living drone (ties shared equally)."""
        N = self.n_drones
        pos = np.array([d["pos"] for d in self.drones], dtype=float)
        alive = np.array([d["alive"] for d in self.drones])
        out = np.ones(N)
        for i, (y0, y1, x0, x1, a) in enumerate(self._views()):
            if not a:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.stack([np.where(alive[k], (xx - pos[k, 0]) ** 2 + (yy - pos[k, 1]) ** 2, np.inf) for k in range(N)])
            near = d == d.min(axis=0)
            out[i] = float((near[i] / near.sum(axis=0)).mean())
        return out

    def _stale_fires(self):
        """Number of fires on the shared map (connected groups, fragments within 2 cells joined) none of whose cells
        anyone has looked at for more than FIRE_STALE steps."""
        if not self.B.any():
            return 0
        lab, n = nd_label(binary_dilation(self.B, iterations=2), structure=np.ones((3, 3)))
        lab = np.where(self.B, lab, 0)
        ids = np.unique(lab[lab > 0])
        fresh_age = np.asarray(nd_minimum(self.t - self.last_seen, labels=lab, index=ids))
        return int((fresh_age > FIRE_STALE).sum())

    def _ghost_value(self):
        """Cells the shared map shows burning that do not burn (any more), over z (as the fix credit)."""
        z = max(float(self.world.burning.sum()), self.w["z_min"])
        return float((self.B & ~self.world.burning).sum()) / z

    def _others_map(self, i):
        n, f = self.size, self.size // OBS
        m = np.zeros((n, n), dtype=np.float32)
        for k, (y0, y1, x0, x1, alive) in enumerate(self._views()):
            if k != i and alive:
                m[y0:y1, x0:x1] = 1.0
        return m.reshape(OBS, f, OBS, f).mean(axis=(1, 3))

    def _fire_age_map(self):
        n, f = self.size, self.size // OBS
        a = np.where(self.B, np.minimum(1.0, (self.t - self.last_seen) / AGE_CAP), 0.0).astype(np.float32)
        return a.reshape(OBS, f, OBS, f).max(axis=(1, 3))

    def _trail_map(self, i):
        f = self.size // OBS
        m = np.zeros((OBS, OBS), dtype=np.float32)
        for k, d in enumerate(self.drones):
            if k == i or not d["alive"]:
                continue
            tr = self.trails[k]
            for j, (x, y) in enumerate(tr):                       # oldest first; the newest position counts 1
                w = (j + 1) / len(tr)
                cy, cx = min(OBS - 1, y // f), min(OBS - 1, x // f)
                m[cy, cx] = max(m[cy, cx], w)
        return m

    def observe_drone(self, i, single=False):
        """Observation of drone i. single=True: only the single-drone channels (to run a single-drone model)."""
        self._load(i)
        n_ch, self.n_ch = self.n_ch, self.n_ch_single             # PoCCore.observe sizes its array by n_ch
        try:
            o = PoCCore.observe(self)
        finally:
            self.n_ch = n_ch
        if single:
            return o
        extra = []
        if self.others_channel:
            extra.append(self._others_map(i))
        if self.fire_age_obs:
            extra.append(self._fire_age_map())
        if self.others_trail:
            extra.append(self._trail_map(i))
        if self.agent_id:
            extra.append(np.full((OBS, OBS), i / max(1, self.n_drones - 1), dtype=np.float32))
        if not extra:
            return o
        return np.concatenate([o, np.stack(extra)], axis=0)

    def observe(self):
        return np.stack([self.observe_drone(i) for i in range(self.n_drones)])

    def metrics(self):
        m = super().metrics()
        T, N = max(self.t, 1), self.n_drones
        m.update(hover_frac=self.hover / (T * N),
                 alt_low=self.alt_steps[0] / (T * N), alt_med=self.alt_steps[1] / (T * N),
                 alt_high=self.alt_steps[2] / (T * N), dwell_frac=self.dwell / (T * N),
                 lost=float(np.mean([not d["alive"] for d in self.drones])),
                 overlap=self.overlap_sum / T,
                 iou_fire=self.fire_iou_sum / self.fire_iou_n if self.fire_iou_n else 1.0,
                 iou_total=self.inter_sum / self.union_sum if self.union_sum > 0 else 1.0)
        return m


# ---------------------------------------------------------------------- gym / vec env
class SwarmWorldEnv(gym.Env):
    """One world with N drones; observation (N, C, 32, 32), action one per drone, reward one per drone."""

    def __init__(self, **kw):
        self.core = PoCSwarm(**kw)
        N, C = self.core.n_drones, self.core.n_ch
        self.observation_space = spaces.Box(0.0, 1.0, (N, C, OBS, OBS), np.float32)
        self.action_space = spaces.MultiDiscrete([self.core.n_actions] * N)

    def reset(self, seed=None, options=None):
        self.core.reset(seed=None if seed is None else int(seed))
        return self.core.observe(), {}

    def step(self, action):
        r, done, parts = self.core.step(action)
        info = dict(parts=parts, rewards=np.asarray(r, dtype=np.float32))   # SB3 vec envs carry one scalar reward
        if done:
            info["episode_metrics"] = self.core.metrics()
        return self.core.observe(), float(np.sum(r)), False, done, info


class SwarmVecEnv(VecEnv):
    """Every drone of every world is one slot: PPO sees n_worlds x N single-drone environments sharing one policy.
    All drones of a world end their episode together."""

    def __init__(self, n_worlds, env_kwargs, subproc=True, seed=0):
        fns = [(lambda k=k: SwarmWorldEnv(**env_kwargs)) for k in range(n_worlds)]
        self.venv = SubprocVecEnv(fns) if subproc else DummyVecEnv(fns)
        self.venv.seed(seed)
        N, C, H, W = self.venv.observation_space.shape
        self.N, self.n_worlds = N, n_worlds
        n_act = int(self.venv.action_space.nvec[0])
        super().__init__(n_worlds * N, spaces.Box(0.0, 1.0, (C, H, W), np.float32), spaces.Discrete(n_act))

    def reset(self):
        return self.venv.reset().reshape(self.num_envs, *self.observation_space.shape)

    def step_async(self, actions):
        self.venv.step_async(np.asarray(actions).reshape(self.n_worlds, self.N))

    def step_wait(self):
        obs, rew, dones, infos = self.venv.step_wait()
        obs = obs.reshape(self.num_envs, *self.observation_space.shape)
        rew = np.concatenate([info["rewards"] for info in infos]).astype(np.float32)
        dones_f = np.repeat(dones, self.N)
        infos_f = []
        for k, info in enumerate(infos):
            for i in range(self.N):
                d = {key: v for key, v in info.items() if key not in ("terminal_observation", "parts", "rewards")}
                d.update(info.get("parts", [{}] * self.N)[i])
                if "terminal_observation" in info:
                    d["terminal_observation"] = info["terminal_observation"][i]
                infos_f.append(d)
        return obs, rew, dones_f, infos_f

    def close(self):
        self.venv.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kw):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return self.venv.seed(seed)


# ---------------------------------------------------------------------- swarm policies (evaluation)
class SwarmPPO:
    """The shared policy drives every drone. single=True: a single-drone model copied to every drone (it does not
    see the other drones; MSTA in Viseras et al.)."""

    def __init__(self, model, deterministic=True, single=False):
        self.model, self.det, self.single = model, deterministic, single

    def reset(self, core):
        pass

    def act(self, core):
        obs = np.stack([core.observe_drone(i, single=self.single) for i in range(core.n_drones)])
        a, _ = self.model.predict(obs, deterministic=self.det)
        return [int(x) for x in a]


class SwarmRandom:
    def reset(self, core):
        self.rng = np.random.default_rng(12345)

    def act(self, core):
        return [int(self.rng.integers(core.n_actions)) for _ in range(core.n_drones)]


class SwarmLawnmower:
    """The map is cut into N vertical strips; each drone sweeps its own strip (medium altitude by default;
    alt=2 climbs first and spaces the lanes for the high view)."""

    def __init__(self, alt=1):
        self.alt = alt

    def reset(self, core):
        r = R_ALT[self.alt] if self.alt != 1 else R
        n, N, lane = core.size, core.n_drones, 2 * r + 1
        self.wps, self.k = [], [0] * N
        for i in range(N):
            a, b = n * i // N, n * (i + 1) // N
            xs = list(range(a + r, b, lane)) or [(a + b) // 2]
            wp = []
            for j, x in enumerate(xs):
                ys = (n - 1 - r, r) if j % 2 == 0 else (r, n - 1 - r)
                wp += [(x, ys[0]), (x, ys[1])]
            self.wps.append(wp)

    def act(self, core):
        out = []
        for i, d in enumerate(core.drones):
            if d["alt"] != self.alt:
                out.append(UP if d["alt"] < self.alt else DOWN)
                continue
            a = HOVER
            for _ in range(len(self.wps[i])):
                tx, ty = self.wps[i][self.k[i]]
                if abs(d["pos"][0] - tx) <= 1 and abs(d["pos"][1] - ty) <= 1:
                    self.k[i] = (self.k[i] + 1) % len(self.wps[i])
                else:
                    a = step_towards(d["pos"], (tx, ty))
                    break
            out.append(a)
        return out


class SwarmGreedy:
    """Greedy with task allocation: each drone goes to the known burning cell seen longest ago that no other drone
    has claimed (claims are cells within 2R of a target already taken); with no free target it sweeps its own
    strip. Medium altitude by default; alt=2 flies high (climbs first, claims scaled to the high view).
    claims=False (4 Dec 2026): no task allocation: every drone goes to the stalest known fire cell (the nearest one
    among equally stale cells) and nobody sweeps while fire is known; the drones then stay on the fire, like the
    single-drone greedy."""

    def __init__(self, alt=1, claims=True):
        self.alt, self.claims = alt, claims

    def reset(self, core):
        self.sweep = SwarmLawnmower(self.alt)
        self.sweep.reset(core)

    def act(self, core):
        sweep = self.sweep.act(core)
        out = []
        if not core.B.any() or any(d["alt"] != self.alt for d in core.drones):
            return sweep
        r = R_ALT[self.alt] if self.alt != 1 else R
        ys, xs = np.nonzero(core.B)
        age = core.t - core.last_seen[ys, xs]
        claimed = []
        for i, d in enumerate(core.drones):
            free = np.ones(len(xs), dtype=bool)
            for cx, cy in (claimed if self.claims else []):
                free &= (np.abs(xs - cx) > 2 * r) | (np.abs(ys - cy) > 2 * r)
            if not free.any():
                out.append(sweep[i])
                continue
            dist = np.abs(xs - d["pos"][0]) + np.abs(ys - d["pos"][1])
            idx = np.nonzero(free)[0]
            k = idx[np.lexsort((dist[idx], -age[idx]))[0]]
            claimed.append((xs[k], ys[k]))
            out.append(step_towards(d["pos"], (xs[k], ys[k])))
        return out


def evaluate_swarm(policy, seeds, **core_kw):
    core = PoCSwarm(**core_kw)
    out = {}
    for s in seeds:
        core.reset(seed=s)
        policy.reset(core)
        done = False
        while not done:
            _, done, _ = core.step(policy.act(core))
        for k, v in core.metrics().items():
            out.setdefault(k, []).append(float(v))
    return out
