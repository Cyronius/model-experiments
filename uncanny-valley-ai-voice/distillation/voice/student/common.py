"""Score parsing and frame features shared by data prep, training and the renderer (2026-12-02)."""
import re

import numpy as np

RATE = 24000
HOP = 240                      # 10 ms frames for encoder, F0 and gate
SUB = 2                        # synth parameters every 5 ms
SAMPLES_PER_MS = RATE // 1000
# v1 score phone inventory (score-generator/api.mjs phoneInventory); id 0 = padding, last id = pause.
INVENTORY = ["m", "ɑ", "h", "ə", "l", "oʊ", "ɹ", "b", "t", "i", "ɪ", "ɛ", "æ", "ʌ", "ɔ", "ʊ", "u", "eɪ", "aɪ", "aʊ",
             "ɔɪ", "ɝ", "n", "ŋ", "w", "j", "s", "z", "ʃ", "ʒ", "f", "v", "θ", "ð", "p", "d", "k", "ɡ", "tʃ", "dʒ"]
PHONE_ID = {p: i + 1 for i, p in enumerate(INVENTORY)}
PAUSE_ID = len(INVENTORY) + 1
N_TOKENS = PAUSE_ID + 1
STRESSED_HZ = 155              # preset robotStressedPitchHz: the teacher writes it on stressed vowels
PLATFORM = {"windows": 0, "linux": 1}
LINE = re.compile(r"^(?:phone /(?P<phone>[^/]+)/|(?P<pause>pause)) (?P<ms>\d+)ms(?P<rest>.*)$")
POINT = re.compile(r"(\d+)%=(\d+)Hz")


def parse_score(text):
    """v1 score -> list of dicts: phone ('' for pause), ms, points [(percent, hz)]."""
    lines = [line.rstrip("\r") for line in text.strip().split("\n")]
    if not lines or lines[0] != "score 1 robot" or lines[-1] != "end":
        raise ValueError("Score must start with 'score 1 robot' and end with 'end'.")
    events = []
    for line in lines[1:-1]:
        m = LINE.match(line)
        if not m or int(m["ms"]) < 1:
            raise ValueError(f"Unsupported score line: {line!r}")
        phone = m["phone"] or ""
        if phone and phone not in PHONE_ID:
            raise ValueError(f"Unknown phone /{phone}/")
        events.append({"phone": phone, "ms": int(m["ms"]), "points": [(int(a), int(b)) for a, b in POINT.findall(m["rest"])]})
    if not events or sum(e["ms"] for e in events) > 30_000:
        raise ValueError("Score must hold between 1 ms and 30 s of speech.")
    return events


def score_features(events):
    """Token ids, stress flags, sample boundaries, per-frame token index and the sample-level active mask."""
    tokens = np.array([PHONE_ID[e["phone"]] if e["phone"] else PAUSE_ID for e in events], np.int64)
    stress = np.array([int(any(hz == STRESSED_HZ for _, hz in e["points"])) for e in events], np.int64)
    ms = np.array([e["ms"] for e in events], np.int64)
    bounds = np.concatenate([[0], np.cumsum(ms * SAMPLES_PER_MS)])
    n_samples = int(bounds[-1])
    n_frames = -(-n_samples // HOP)
    centers = np.arange(n_frames) * HOP + HOP // 2
    frame_tok = np.clip(np.searchsorted(bounds, centers, side="right") - 1, 0, len(events) - 1)
    start = bounds[frame_tok]
    pos = (centers - start) / np.maximum(1, ms[frame_tok] * SAMPLES_PER_MS)
    active = np.zeros(n_frames * HOP, np.float32)
    for i, e in enumerate(events):
        if e["phone"]:
            active[bounds[i]:bounds[i + 1]] = 1
    soften_edges(active, active > 0, 72)
    return {"tokens": tokens, "stress": stress, "ms": ms, "bounds": bounds, "n_samples": n_samples,
            "frame_tok": frame_tok.astype(np.int64), "frame_pos": np.clip(pos, 0, 1).astype(np.float32), "active": active}


def soften_edges(x, active, radius):
    """Same taper as hybrid.soften_mask_edges."""
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        size = min(radius, (b - a) // 3)
        if size:
            ramp = np.sin(np.linspace(0, np.pi / 2, size)) ** 2
            x[a:a + size] *= ramp
            x[b - size:b] *= ramp[::-1]


def f0_to_frames(f0_10ms, n_frames):
    """Teacher F0 track (centers at 504 + 240k samples) -> log F0 and voicing at frame centers 240t + 120."""
    k = np.arange(len(f0_10ms))
    src = (504 + HOP * k - HOP // 2) / HOP
    t = np.arange(n_frames)
    voiced_src = f0_10ms > 0
    nearest = np.clip(np.round(np.interp(t, src, k)).astype(int), 0, len(f0_10ms) - 1)
    voiced = voiced_src[nearest] & (t >= src[0] - .5) & (t <= src[-1] + .5)
    if voiced_src.any():
        lf0 = np.interp(t, src[voiced_src], np.log(f0_10ms[voiced_src]))
    else:
        lf0 = np.full(n_frames, np.log(165.0))
    return lf0.astype(np.float32), voiced.astype(np.float32)
