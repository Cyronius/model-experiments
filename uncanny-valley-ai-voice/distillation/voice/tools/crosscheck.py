"""Re-render stored pilot lines on this machine and compare with the stored teacher audio (2026-12-02)."""
import json, sys, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
import metrics as M

PILOT = Path(__file__).resolve().parents[1] / "work/pilot"
ids = sys.argv[1:] or ["train-00", "val-00", "listen-00"]
tch = T.Teacher()
for uid in ids:
    d = next(PILOT.glob(f"*/{uid}"))
    text = (d / "text.txt").read_text(encoding="utf-8")
    score = (d / "input.score").read_text(encoding="utf-8")
    with wave.open(str(d / "teacher.wav")) as w:
        stored = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    new = tch.render(text, score)["final"]
    print(uid, "samples", len(stored), len(new), "max_abs_gap %.4f" % float(np.max(np.abs(stored[:len(new)] - new[:len(stored)]))),
          "logspec_dist %.2f" % M.logspec_dist(stored, new))
