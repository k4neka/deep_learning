"""
patch_forget.py - adds the FORGOTTEN-FIRE COST (R_F) to env.py and train_ppo.py (B7 step 1).
Run from the wildfire_kit_v4 folder:   python patch_forget.py
Backups: env.py.bak_forget, train_ppo.py.bak_forget. The script refuses to run twice (and stops without writing
anything if one of the expected code pieces is not found exactly once).

What it adds (nothing changes while the new weights are at their defaults, so B4/B5/B6 settings behave as before):
  env.py
    REWARD_W gets  F=0.0  (weight of the forgotten-fire cost)  and  end_on_loss=1.0  (1 = the episode ends when
                   the last drone is lost, as before; 0 = the episode goes on, see below)
    SwarmCore._forgotten(): R_F = mean over the cells that burn NOW of  stale = clip(1 - fresh / QUALITY[1], 0, 1).
        * 'fresh' is the quality-weighted freshness map. A look from altitude 0 or 1 refreshes it to >= 0.6 -> stale 0;
          a look from altitude 2 only to 0.3 -> stale 0.5, so a drone parked at altitude 2 cannot get rid of its cost.
        * the cost does not grow beyond 'a good (medium-quality) look is 0.6/(1/60) = 36 steps old' -> stale 1.
        * a burning cell that was never found has fresh 0 -> stale 1 (not finding fire is not a way to avoid the cost).
        * the medium look (altitude 1) is enough to remove the cost, so there is no extra push towards altitude 0
          (heat losses), unlike R_P of B6, which kept rewarding freshness up to 1.0.
    reward = old reward - F * R_F ;  info["R_F"] is logged every step.
    done: with end_on_loss = 0 a lost drone does NOT end the episode (the fire goes on, the cost keeps coming), because
          with a cost that is negative almost every step ending the episode early would be a way out.
  train_ppo.py
    --forget-weight (default 0 = off)   weight of R_F in TRAINING only
    --train-end-on-loss                 with --forget-weight > 0 keep ending the TRAINING episode at the loss of the drone
                                        (by default the episode then goes on). evaluate() always uses the old weights
                                        (F = 0, end_on_loss = 1), so returns stay comparable with B1-B6.
"""
import os
import shutil
import sys


def read(p):
    with open(p, newline="") as f:
        return f.read()


def apply(path, edits, marker):
    s = read(path)
    crlf = "\r\n" in s
    if marker in s:
        print(f"{path}: already patched, skipping")
        return None
    for old, new in edits:
        if crlf:
            old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
        if s.count(old) != 1:
            print(f"ERROR in {path}: expected piece found {s.count(old)} times (need exactly 1):\n{old[:120]}...")
            sys.exit(1)
        s = s.replace(old, new)
    return s


ENV = [
    ("REWARD_W = dict(E=2.0, D=3.0, C=1.0, FP=0.5, FN=0.5, loss=5.0, stag=0.0, P=0.0)",
     "REWARD_W = dict(E=2.0, D=3.0, C=1.0, FP=0.5, FN=0.5, loss=5.0, stag=0.0, P=0.0,\n"
     "                F=0.0, end_on_loss=1.0)      # F = forgotten-fire cost (B7); end_on_loss 0 = training episode goes on after a loss"),
    ("    def _end_stats(self):\n",
     "    def _forgotten(self):\n"
     "        \"\"\"R_F (B7): mean 'forgottenness' of the cells that burn NOW. stale = clip(1 - fresh / QUALITY[1], 0, 1):\n"
     "        0 after a look from altitude 0/1 (quality >= 0.6), 0.5 at most after a look from altitude 2 (quality 0.3),\n"
     "        and 1 for fire that was never found or not seen for ~36 steps. Used as a cost (reward -= F * R_F).\"\"\"\n"
     "        burning = self._F > 0\n"
     "        if not burning.any():\n"
     "            return 0.0\n"
     "        stale = np.clip(1.0 - self.fresh[burning] / QUALITY[1], 0.0, 1.0)\n"
     "        return float(stale.mean())\n"
     "\n"
     "    def _end_stats(self):\n"),
    ("            R_P=self._patrol(crit, q),\n",
     "            R_P=self._patrol(crit, q),\n            R_F=self._forgotten(),\n"),
    ("                  + rw[\"P\"] * comp[\"R_P\"])",
     "                  + rw[\"P\"] * comp[\"R_P\"]\n                  - rw[\"F\"] * comp[\"R_F\"])"),
    ("        done = self.t >= self.max_steps or not self.alive.any()",
     "        done = self.t >= self.max_steps or (rw[\"end_on_loss\"] > 0 and not self.alive.any())"),
]

TRAIN = [
    ("    ap.add_argument(\"--loss-weight\", type=float, default=5.0,",
     "    ap.add_argument(\"--forget-weight\", type=float, default=0.0,\n"
     "                    help=\"weight of R_F (forgotten-fire cost: mean over burning cells of 1 - fresh / QUALITY[1], clipped) \"\n"
     "                         \"in TRAINING only; 0 = off (B1-B6). With it > 0 the training episode does not end at the loss of \"\n"
     "                         \"the drone unless --train-end-on-loss is given\")\n"
     "    ap.add_argument(\"--train-end-on-loss\", action=\"store_true\",\n"
     "                    help=\"with --forget-weight > 0: still end the TRAINING episode when the drone is lost\")\n"
     "    ap.add_argument(\"--loss-weight\", type=float, default=5.0,"),
    ("    reward_w[\"loss\"] = args.loss_weight\n",
     "    reward_w[\"loss\"] = args.loss_weight\n"
     "    reward_w[\"F\"] = args.forget_weight\n"
     "    reward_w[\"end_on_loss\"] = 0.0 if (args.forget_weight > 0 and not args.train_end_on_loss) else 1.0\n"),
]

if not (os.path.exists("env.py") and os.path.exists("train_ppo.py")):
    print("Run this from the wildfire_kit_v4 folder (env.py and train_ppo.py must be here).")
    sys.exit(1)
new_env = apply("env.py", ENV, "def _forgotten(self)")
new_train = apply("train_ppo.py", TRAIN, "--forget-weight")
for path, new in (("env.py", new_env), ("train_ppo.py", new_train)):
    if new is None:
        continue
    shutil.copy2(path, path + ".bak_forget")
    with open(path, "w", newline="") as f:
        f.write(new)
    print(f"{path}: patched (backup {path}.bak_forget)")
print("done")
