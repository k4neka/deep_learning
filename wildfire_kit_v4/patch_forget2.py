"""
patch_forget2.py - changes R_F so that ONLY GOOD LOOKS (altitude 0 or 1) reduce the forgotten-fire cost (B7 step 1b).
Run from the wildfire_kit_v4 folder AFTER patch_forget.py:   python patch_forget2.py
Backups: env.py.bak_forget2, train_ppo.py.bak_forget2. Refuses to run twice.

Before: stale = clip(1 - fresh / QUALITY[1], 0, 1)          -> a look from altitude 2 (fresh 0.3) still lowered the cost to 0.5,
                                                              and its 31 x 31 window covers 4x more cells than altitude 1.
Now:    stale = clip(1 - (fresh - QUALITY[2]) / (QUALITY[1] - QUALITY[2]), 0, 1)
        fresh <= 0.3 (never seen, or only seen from altitude 2, or too old)  -> stale 1  (full cost)
        fresh >= 0.6 (a fresh look from altitude 0 or 1)                      -> stale 0
        in between                                                            -> linear; after a look from altitude 1 the cell
                                                                                 is fully 'forgotten' again after 0.3 / (1/60) = 18 steps.
A drone at altitude 2 therefore cannot lower the cost at all; it has to come down to altitude 1 (or 0) and come back to every part
of the fire within about 18 steps.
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
            print(f"ERROR in {path}: expected piece found {s.count(old)} times (need exactly 1; was patch_forget.py run first?):\n{old[:120]}...")
            sys.exit(1)
        s = s.replace(old, new)
    return s


ENV = [
    ("        stale = np.clip(1.0 - self.fresh[burning] / QUALITY[1], 0.0, 1.0)\n",
     "        stale = np.clip(1.0 - (self.fresh[burning] - QUALITY[2]) / (QUALITY[1] - QUALITY[2]), 0.0, 1.0)   # only good looks count\n"),
    ("stale = clip(1 - fresh / QUALITY[1], 0, 1):\n        0 after a look from altitude 0/1 (quality >= 0.6), 0.5 at most after a look from altitude 2 (quality 0.3),\n        and 1 for fire that was never found or not seen for ~36 steps.",
     "stale = clip(1 - (fresh - QUALITY[2]) / (QUALITY[1] - QUALITY[2]), 0, 1):\n        0 after a look from altitude 0/1 (fresh >= 0.6), 1 when fresh <= 0.3, i.e. never found, only seen from altitude 2\n        (a high look never gets above 0.3) or not seen well for ~18 steps."),
]
TRAIN = [
    ("mean over burning cells of 1 - fresh / QUALITY[1], clipped",
     "mean over burning cells of 1 - (fresh - 0.3) / 0.3, clipped; only looks from altitude 0/1 lower it"),
]
if not (os.path.exists("env.py") and os.path.exists("train_ppo.py")):
    print("Run this from the wildfire_kit_v4 folder (env.py and train_ppo.py must be here).")
    sys.exit(1)
new_env = apply("env.py", ENV, "(self.fresh[burning] - QUALITY[2])")
new_train = apply("train_ppo.py", TRAIN, "only looks from altitude 0/1 lower it")
for path, new in (("env.py", new_env), ("train_ppo.py", new_train)):
    if new is None:
        continue
    shutil.copy2(path, path + ".bak_forget2")
    with open(path, "w", newline="") as f:
        f.write(new)
    print(f"{path}: patched (backup {path}.bak_forget2)")
print("done")
