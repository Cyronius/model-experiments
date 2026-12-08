"""Per-phone spectral distance between a small-voice render and the teacher on identical timing (2026-12-04).
Usage: phone_lsd.py TEACHER_DIR SMALL_DIR  (both hold <id>.wav; TEACHER_DIR holds <id>.score)"""
import json, re, sys, wave
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import signal
def read(p):
    with wave.open(str(p)) as w: return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
T, S = Path(sys.argv[1]), Path(sys.argv[2])
acc, hf = defaultdict(list), defaultdict(list)
for sc in sorted(T.glob("*.score")):
    if not (S / (sc.stem + ".wav")).exists(): continue
    a, b = read(T / (sc.stem + ".wav")), read(S / (sc.stem + ".wav"))
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    f, t, A = signal.stft(a, 24000, nperseg=512, noverlap=384); _, _, B = signal.stft(b, 24000, nperseg=512, noverlap=384)
    LA, LB = 20 * np.log10(np.abs(A) + 1e-5), 20 * np.log10(np.abs(B) + 1e-5)
    pos = 0
    for line in sc.read_text().splitlines():
        m = re.match(r"(?:phone /([^/]+)/|pause) (\d+)ms", line)
        if not m: continue
        ms = int(m.group(2)); lo, hi = pos, pos + ms; pos = hi
        if not m.group(1): continue
        cols = (t * 1000 >= lo) & (t * 1000 < hi)
        if cols.sum() == 0: continue
        d = LA[:, cols] - LB[:, cols]
        acc[m.group(1)].append(np.sqrt(np.mean(d ** 2)))
        hf[m.group(1)].append(np.mean(LB[f > 4000][:, cols]) - np.mean(LA[f > 4000][:, cols]))
rows = sorted(((np.mean(v), k, len(v), np.mean(hf[k])) for k, v in acc.items()), reverse=True)
print("phone  LSD(dB)  n   HF>4k level small-teacher (dB)")
for d, k, n, h in rows: print(f"{k:5s} {d:6.1f} {n:4d} {h:+6.1f}")
