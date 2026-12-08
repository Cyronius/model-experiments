"""Small audio comparison helpers (2026-12-01)."""
import numpy as np
from scipy import signal


def logspec_dist(a, b, rate=24000):
    n = min(len(a), len(b))
    _, _, A = signal.stft(a[:n], rate, nperseg=1024)
    _, _, B = signal.stft(b[:n], rate, nperseg=1024)
    return float(20 * np.sqrt(np.mean((np.log10(np.abs(A) + 1e-5) - np.log10(np.abs(B) + 1e-5)) ** 2)))


def region_dist(a, b, start, end, rate=24000):
    return logspec_dist(a[start:end], b[start:end], rate)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
