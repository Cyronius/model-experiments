"""Find which stage makes teacher output vary between runs (2026-12-01)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
H = T.H
text = "The optional setting opens in a moment."
a, b = T.Teacher(), T.Teacher()
r1, _ = a.carrier(text); r2, _ = b.carrier(text); r3, _ = b.carrier(text)
print("piper raw: fresh session A vs fresh session B max|diff|", float(np.max(np.abs(r1 - r2))))
print("piper raw: session B call1 vs call2 max|diff|", float(np.max(np.abs(r2 - r3))))
x = np.sin(np.arange(24000) * 2 * np.pi * 150 / 24000) * .3
s1, s2 = H.shift_pitch(x, .5), H.shift_pitch(x, .5)
print("rubberband same input twice max|diff|", float(np.max(np.abs(s1 - s2))))
