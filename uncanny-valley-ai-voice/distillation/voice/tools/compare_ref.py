"""Compare a repro render with the approved reference clip (2026-12-01)."""
import sys, wave, hashlib, re
import numpy as np
from scipy import signal

def read_wav(p):
    with wave.open(str(p)) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768

def read_score(p):
    rows = []
    for line in open(p, encoding="utf-8").read().replace("\r", "").split("\n"):
        m = re.match(r"(phone /(.+?)/|pause) (\d+)ms", line)
        if m:
            rows.append((m.group(2) or "_", int(m.group(3))))
    return rows

ref_wav, ref_score, new_wav, new_score = sys.argv[1:5]
(sr, a), (_, b) = read_wav(ref_wav), read_wav(new_wav)
ra, rb = read_score(ref_score), read_score(new_score)
print("score rows", len(ra), len(rb), "labels equal", [x[0] for x in ra] == [x[0] for x in rb])
d = np.array([y[1] - x[1] for x, y in zip(ra, rb)])
print("duration diff ms: max abs", np.abs(d).max(), "rows differing", int((d != 0).sum()), "total ms", sum(x[1] for x in ra), sum(x[1] for x in rb))
n = min(len(a), len(b))
print("samples", len(a), len(b))
f, _, A = signal.stft(a[:n], sr, nperseg=1024); _, _, B = signal.stft(b[:n], sr, nperseg=1024)
la, lb = np.log10(np.abs(A) + 1e-5), np.log10(np.abs(B) + 1e-5)
print("log-spectral RMS dist (dB-ish x20): %.2f" % (20 * np.sqrt(np.mean((la - lb) ** 2))))
print("peak", abs(a).max(), abs(b).max(), "rms", np.sqrt((a**2).mean()), np.sqrt((b**2).mean()))
