"""Pack the teacher label sets into training caches (2026-12-02).

Reads work/pilot (Windows labels) and work/linux (Linux labels); writes work/cache/<set>.pt.
Sets: train (Windows train + Linux train), val_win, val_lx, listen (Windows listening set).
Usage: python student/prep.py

The octave stem is rescaled from the level the label set was made with (its fingerprint.json) to the
current preset octaveLevel, and final = lead + octave is rebuilt (2026-12-03: 1.0 -> 0.7). Stems are scaled
by the teacher's peak normalization, so the lead/octave ratio is exact; the overall gain can differ from a
fresh teacher render by that normalization step, which the student redoes at render time anyway.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work"
PRESET = json.loads((Path(__file__).resolve().parents[3] / "voice-presets/uncanny-valley-ai-voice/preset.json").read_text(encoding="utf-8"))


def octave_gain(label_set):
    made = json.loads((label_set / "fingerprint.json").read_text(encoding="utf-8"))["preset"]["octaveLevel"]
    return PRESET["octaveLevel"] / made


def load(d, platform, gain):
    events = C.parse_score((d / "input.score").read_text(encoding="utf-8"))
    feats = C.score_features(events)
    stems = np.load(d / "stems.npz")
    n_frames = len(feats["frame_tok"])
    pad = n_frames * C.HOP

    def fit(x):
        x = x.astype(np.float32)
        assert abs(len(x) - feats["n_samples"]) == 0, (d, len(x), feats["n_samples"])
        return np.pad(x, (0, pad - len(x)))

    gate = fit(stems["gate"]).reshape(n_frames, C.HOP).mean(1)
    lf0, voiced = C.f0_to_frames(stems["f0_10ms"].astype(np.float64), n_frames)
    item = {k: feats[k] for k in ("tokens", "stress", "ms", "frame_tok", "frame_pos", "active")}
    item.update(id=d.name, platform=C.PLATFORM[platform], n_samples=feats["n_samples"], lf0=lf0, voiced=voiced,
                gate=gate.astype(np.float32), lead=fit(stems["lead"]), octave=fit(stems["octave"]) * np.float32(gain))
    item["final"] = item["lead"] + item["octave"]
    return item


def main():
    sets = {"train": [], "val_win": [], "val_lx": [], "listen": []}
    g_win, g_lx = octave_gain(WORK / "pilot"), octave_gain(WORK / "linux")
    print("octave gain (current preset / label set): windows", g_win, "linux", g_lx)
    for d in sorted((WORK / "pilot").glob("*/*/")):
        if (d / "meta.json").exists():
            split = d.parent.name
            sets[{"train": "train", "val": "val_win", "listen": "listen"}[split]].append(load(d, "windows", g_win))
    for d in sorted((WORK / "linux").glob("*/*/")):
        if (d / "meta.json").exists():
            sets["train" if d.parent.name == "train" else "val_lx"].append(load(d, "linux", g_lx))
    out = WORK / "cache"
    out.mkdir(exist_ok=True)
    voiced = np.concatenate([i["lf0"][i["voiced"] > 0] for i in sets["train"]])
    stats = {"lf0_mean": float(voiced.mean()), "lf0_std": float(voiced.std())}
    for name, items in sets.items():
        torch.save(items, out / f"{name}.pt")
        print(name, len(items), "utterances", round(sum(i["n_samples"] for i in items) / C.RATE / 60, 2), "min")
    stats["octave_level"] = PRESET["octaveLevel"]
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
