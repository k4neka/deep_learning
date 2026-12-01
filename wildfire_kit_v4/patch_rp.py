"""Adds the optional patrol reward R_P (weight P, default 0 = old behaviour) to env.py and --rp-weight to train_ppo.py.
Run once from the folder that contains env.py and train_ppo.py:   python3 patch_rp.py
Nothing is written unless every replacement matches exactly once. Backups: env.py.bak, train_ppo.py.bak"""
import shutil

EDITS = {
    "env.py": [
        ('REWARD_W = dict(E=2.0, D=3.0, C=1.0, FP=0.5, FN=0.5, loss=5.0, stag=0.0)',
         'REWARD_W = dict(E=2.0, D=3.0, C=1.0, FP=0.5, FN=0.5, loss=5.0, stag=0.0, P=0.0)'),
        ('    def _end_stats(self):\n',
         '    def _patrol(self, crit, q):\n'
         '        """R_P (patrol): re-looking at burning cells that were unseen for a while, weighted by look quality.\n'
         '        A cell looked at every step pays ~0; after REVISIT_T steps unseen it pays the full quality of the look."""\n'
         '        seen_before = self._ls_prev > -10 ** 5          # never-seen cells are paid by R_D, not here\n'
         '        age = np.minimum(1.0, (self.t - self._ls_prev) / REVISIT_T)\n'
         '        return float((crit * q * seen_before * age).sum() / (crit.sum() + 1.0))\n'
         '\n'
         '    def _end_stats(self):\n'),
        ('            R_C=cov,\n',
         '            R_C=cov,\n'
         '            R_P=self._patrol(crit, q),\n'),
        ('- rw["loss"] * lost_now - rw["stag"] * stag)',
         '- rw["loss"] * lost_now - rw["stag"] * stag\n'
         '                  + rw["P"] * comp["R_P"])'),
    ],
    "train_ppo.py": [
        ('    ap.add_argument("--loss-weight", type=float, default=5.0,',
         '    ap.add_argument("--rp-weight", type=float, default=0.0,\n'
         '                    help="reward weight of R_P (patrol: re-looking at fire cells unseen for REVISIT_T steps) in "\n'
         '                         "TRAINING only; 0 = off (B1-B5). Only used with --reward-preset v6")\n'
         '    ap.add_argument("--loss-weight", type=float, default=5.0,'),
        ('        reward_w["C"] = args.rc_weight\n',
         '        reward_w["C"] = args.rc_weight\n'
         '        reward_w["P"] = args.rp_weight\n'),
    ],
}

new_texts = {}
for path, edits in EDITS.items():
    raw = open(path, newline="").read()
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if "R_P" in text or "rp-weight" in text:
        raise SystemExit(f"{path}: ze popravljeno (najden R_P / rp-weight), ne spreminjam nicesar")
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{path}: pricakovano mesto najdeno {n}x (mora biti 1x), ne spreminjam nicesar:\n{old}")
        text = text.replace(old, new)
    new_texts[path] = text.replace("\n", "\r\n") if crlf else text

for path, text in new_texts.items():
    shutil.copy(path, path + ".bak")
    with open(path, "w", newline="") as f:
        f.write(text)
import py_compile
for path in new_texts:
    py_compile.compile(path, doraise=True)
print("OK: env.py in train_ppo.py popravljena (6 mest), sintaksa v redu")
