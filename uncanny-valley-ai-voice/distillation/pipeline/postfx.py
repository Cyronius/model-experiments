"""Quick post-filter probe (2026-12-04): high-shelf boost on a directory of WAVs. Usage: postfx.py IN OUT DB [FC]"""
import sys, wave
from pathlib import Path
import numpy as np
from scipy import signal
src, dst, db = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
fc = float(sys.argv[4]) if len(sys.argv) > 4 else 3000
dst.mkdir(parents=True, exist_ok=True)
sos = signal.butter(2, fc, "highpass", fs=24000, output="sos")
g = 10 ** (db / 20) - 1
for f in sorted(src.glob("*.wav")):
    with wave.open(str(f)) as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    y = x + g * signal.sosfiltfilt(sos, x)
    y *= min(1, .94 / max(1e-6, np.abs(y).max()))
    with wave.open(str(dst / f.name), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes((y * 32767).astype("<i2").tobytes())
