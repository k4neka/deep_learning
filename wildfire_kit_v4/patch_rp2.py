"""Variant a2 of the patrol reward R_P in env.py: pay only the freshness of burning cells ABOVE the floor that a wide
high-altitude look gives (QUALITY[2]). Replaces the body of SwarmCore._patrol (added by patch_rp.py).
Run once from the folder with env.py:   python3 patch_rp2.py          Backup: env.py.bak2
Nothing is written unless the old _patrol block is found exactly once."""
import re
import shutil
import py_compile

PATH = "env.py"
NEW = (
    '    def _patrol(self, crit, q):\n'
    '        """R_P (a2): freshness of burning cells ABOVE the floor that a wide high-altitude look gives (QUALITY[2]).\n'
    '        A drone parked at high altitude keeps fresh at QUALITY[2] and earns 0; sharp low looks have to be renewed."""\n'
    '        return float((crit * np.maximum(0.0, self.fresh - QUALITY[2])).sum() / (crit.sum() + 1.0))\n'
)

raw = open(PATH, newline="").read()
crlf = "\r\n" in raw
text = raw.replace("\r\n", "\n")
if "(a2)" in text:
    raise SystemExit("env.py: varianta a2 je ze uvedena, ne spreminjam nicesar")
pattern = re.compile(r"    def _patrol\(self, crit, q\):\n.*?"
                     r"        return float\(\(crit \* q \* seen_before \* age\)\.sum\(\) / \(crit\.sum\(\) \+ 1\.0\)\)\n",
                     re.DOTALL)
new_text, n = pattern.subn(lambda m: NEW, text)
if n != 1:
    raise SystemExit(f"env.py: stari blok _patrol najden {n}x (mora biti 1x; je bil patch_rp.py uporabljen?), ne spreminjam nicesar")
if crlf:
    new_text = new_text.replace("\n", "\r\n")
shutil.copy(PATH, PATH + ".bak2")
with open(PATH, "w", newline="") as f:
    f.write(new_text)
py_compile.compile(PATH, doraise=True)
print("OK: env.py popravljen (R_P = varianta a2), sintaksa v redu")
