"""Check which stem carries the pitch contour in the hybrid (2026-12-01)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
WORK = Path(__file__).resolve().parents[1] / "work/pilot3/u1"
tch = T.Teacher()
text = (WORK / "text.txt").read_text(encoding="utf-8")
base = tch.render(text, (WORK / "input.score").read_text(encoding="utf-8"))
up = tch.render(text, (WORK / "pitch_plus_70hz.score").read_text(encoding="utf-8"))
f = {k: T.lead_f0(v) for k, v in {"carrier": base["carrier"], "robot": base["robot"], "lead": base["lead_pre"],
                                   "robot_edit": up["robot"], "lead_edit": up["lead_pre"]}.items()}
ok = (f["carrier"] > 0) & (f["lead"] > 0)
print("frames voiced in both carrier+lead:", int(ok.sum()))
print("corr(log carrier F0, log lead F0): %.3f" % np.corrcoef(np.log(f["carrier"][ok]), np.log(f["lead"][ok]))[0, 1])
print("median lead/carrier F0 ratio: %.3f" % np.median(f["lead"][ok] / f["carrier"][ok]))
l, r = base["events"][2][1:]
a, b = l // 240 + 1, r // 240 - 1
for k in ("robot", "robot_edit", "carrier", "lead", "lead_edit"):
    v = f[k][a:b]; v = v[v > 0]
    print(f"{k:11s} median F0 in edited vowel: {np.median(v) if len(v) else float('nan'):.1f} Hz (n={len(v)})")
