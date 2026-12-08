"""Evaluate an explicit-F0 student checkpoint against the teacher labels (2026-12-02).

Writes <run>/eval.json and listening WAVs in <run>/listen/.
Usage: python student/evaluate.py --ckpt work/student/<run>/ckpt.pt [--threads 4] [--no-rule]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import render as R  # noqa: E402

VOICE = Path(__file__).resolve().parents[1]
WORK = VOICE / "work"


def logspec_dist(a, b, rate=C.RATE):
    """tools/metrics.logspec_dist."""
    n = min(len(a), len(b))
    _, _, A = signal.stft(a[:n], rate, nperseg=1024)
    _, _, B = signal.stft(b[:n], rate, nperseg=1024)
    return float(20 * np.sqrt(np.mean((np.log10(np.abs(A) + 1e-5) - np.log10(np.abs(B) + 1e-5)) ** 2)))


def peak_f0(samples):
    """hybrid.peak_f0 (the teacher's own pitch picker)."""
    samples = samples - np.mean(samples)
    corr = signal.correlate(samples, samples, mode="full", method="fft")[len(samples) - 1:]
    if corr[0] < .015:
        return None
    lo, hi = round(C.RATE / 350), min(len(corr) - 1, round(C.RATE / 105))
    corr = corr[:hi + 1] / corr[0]
    peaks = signal.find_peaks(corr[lo:hi + 1])[0] + lo
    if not len(peaks) or max(corr[peaks]) < .47:
        return None
    lag = next(lag for lag in peaks if corr[lag] >= .92 * max(corr[peaks]))
    curvature = corr[lag - 1] - 2 * corr[lag] + corr[lag + 1]
    fine = .5 * (corr[lag - 1] - corr[lag + 1]) / curvature if abs(curvature) > 1e-7 else 0
    return C.RATE / (lag + np.clip(fine, -.5, .5))


def region_f0(pcm, left, right):
    """Median F0 over the middle 60% of a region, 10 ms steps, 42 ms windows."""
    edge = (right - left) // 5
    vals = [peak_f0(pcm[c - 504:c + 504]) for c in range(left + edge, right - edge, 240) if 504 <= c < len(pcm) - 504]
    vals = [v for v in vals if v]
    return float(np.median(vals)) if vals else None


def compare(item, out):
    n = item["n_samples"]
    teacher = item["final"][:n].astype(np.float64)
    lf0_t, v_t = item["lf0"], item["voiced"] > 0
    both = v_t & (out["voiced"] > 0)
    cents = 1200 * (out["lf0"] - lf0_t)[both] / np.log(2)
    g_t = item["gate"] > .5
    g_s = out["gate"][:len(g_t) * C.HOP].reshape(-1, C.HOP).mean(1) > .5 if len(out["gate"]) >= len(g_t) * C.HOP else \
        np.pad(out["gate"], (0, len(g_t) * C.HOP - len(out["gate"]))).reshape(-1, C.HOP).mean(1) > .5
    gm = np.repeat(item["gate"], C.HOP)[:n] > .5
    lvl = lambda o, l: 20 * np.log10(max(1e-9, np.sqrt(np.mean(o[gm] ** 2))) / max(1e-9, np.sqrt(np.mean(l[gm] ** 2)))) if gm.any() else None
    pauses = item["active"][:n] == 0
    speech = ~pauses
    rms = lambda x: np.sqrt(np.mean(x ** 2)) if len(x) else 0
    return {"lsd": logspec_dist(out["final"], teacher),
            "f0_rmse_cents": float(np.sqrt(np.mean(cents ** 2))) if both.any() else None,
            "f0_bias_cents": float(np.mean(cents)) if both.any() else None,
            "vuv_acc": float(np.mean((out["voiced"] > 0) == v_t)),
            "gate_iou": float((g_t & g_s).sum() / max(1, (g_t | g_s).sum())),
            "octave_level_db_student": lvl(out["octave"], out["lead"]),
            "octave_level_db_teacher": lvl(item["octave"][:n], item["lead"][:n]),
            "pause_to_speech_db": float(20 * np.log10(max(1e-9, rms(out["final"][pauses])) / max(1e-9, rms(out["final"][speech]))))
            if pauses.any() else None}


def mean_rows(rows):
    keys = rows[0].keys()
    return {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 3) for k in keys
            if any(r[k] is not None for r in rows)}


def edit_tests(model, items):
    """Pitch edits (+/-3 semitones on the longest vowel) and a duration edit (+80 ms) per line."""
    rows = []
    for item in items:
        score = item["score_text"]
        events = C.parse_score(score)
        bounds = np.concatenate([[0], np.cumsum([e["ms"] * 24 for e in events])])
        vowels = [i for i, e in enumerate(events) if e["points"]]
        v = max(vowels, key=lambda i: events[i]["ms"])
        torch.manual_seed(0)
        base = R.render(model, score)
        f_base = region_f0(base["lead"], bounds[v], bounds[v + 1])
        row = {"id": item["id"], "vowel": events[v]["phone"], "vowel_ms": events[v]["ms"], "f0_base": f_base}
        for st in (3, -3):
            torch.manual_seed(0)
            out = R.render(model, score, f0_edits=[(v, st)])
            f = region_f0(out["lead"], bounds[v], bounds[v + 1])
            row[f"achieved_semitones_{st:+d}"] = None if not (f and f_base) else round(12 * np.log2(f / f_base), 2)
            # harmonic phase is cumulative, so samples after an F0 edit shift phase; compare spectra, not samples
            a, z = max(0, bounds[v] - 2400), bounds[v + 1] + 2400
            pieces = [(0, a), (z, len(base["final"]))]
            far = [logspec_dist(out["final"][l:r], base["final"][l:r]) for l, r in pieces if r - l >= 4800]
            row[f"lsd_beyond_100ms_{st:+d}"] = round(max(far), 2) if far else None
            row[f"lsd_in_vowel_{st:+d}"] = round(logspec_dist(out["final"][bounds[v]:bounds[v + 1]], base["final"][bounds[v]:bounds[v + 1]]), 2)
        # duration edit: +80 ms on the same vowel
        lines = score.strip().split("\n")
        idx = v + 1
        parts = lines[idx].split(" ")
        parts[2] = f"{int(parts[2][:-2]) + 80}ms"
        lines[idx] = " ".join(parts)
        torch.manual_seed(0)
        longer = R.render(model, "\n".join(lines) + "\n")
        shift = 80 * 24
        tail0, tail1 = bounds[v + 1] + 2400, len(base["final"])
        row["length_delta_ms"] = (len(longer["final"]) - len(base["final"])) / 24
        if tail1 - tail0 > 4800:
            row["tail_dist_shifted"] = round(logspec_dist(longer["final"][tail0 + shift:tail1 + shift], base["final"][tail0:tail1]), 2)
            row["tail_dist_unshifted"] = round(logspec_dist(longer["final"][tail0:tail1], base["final"][tail0:tail1]), 2)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-rule", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.ckpt).parent
    model = R.load(args.ckpt)
    listen_dir = run / "listen"
    listen_dir.mkdir(exist_ok=True)
    result = {"ckpt": str(args.ckpt), "step": torch.load(args.ckpt, weights_only=False, map_location="cpu")["step"],
              "params": sum(p.numel() for p in model.parameters()), "fp32_mb": round(sum(p.numel() for p in model.parameters()) * 4 / 2**20, 2)}
    for name in ("val_win", "listen", "val_lx"):
        items = torch.load(WORK / f"cache/{name}.pt", weights_only=False)
        src = {"val_win": WORK / "pilot/val", "listen": WORK / "pilot/listen", "val_lx": WORK / "linux/val"}[name]
        modes = ("learned",) if args.no_rule or name == "val_lx" else ("learned", "rule")
        per_mode = {m: [] for m in modes}
        timing = []
        for item in items:
            item["score_text"] = (src / item["id"] / "input.score").read_text(encoding="utf-8")
            for m in modes:
                torch.manual_seed(0)
                t = time.time()
                out = R.render(model, item["score_text"], octave=m)
                if m == "learned":
                    timing.append((time.time() - t, item["n_samples"] / C.RATE))
                per_mode[m].append(compare(item, out))
                if name == "listen":
                    R.write_wav(listen_dir / f"{item['id']}_student{'_rule' if m == 'rule' else ''}.wav", out["final"])
            if name == "listen":
                torch.manual_seed(0)
                oracle = R.render(model, item["score_text"], lf0=item["lf0"], voiced=item["voiced"])
                R.write_wav(listen_dir / f"{item['id']}_student_teacher_f0.wav", oracle["final"])
                R.write_wav(listen_dir / f"{item['id']}_teacher.wav", item["final"][:item["n_samples"]])  # at the current octave level
                shutil.copy(src / item["id"] / "piper_raw.wav", listen_dir / f"{item['id']}_piper_raw.wav")
        result[name] = {m: mean_rows(rows) for m, rows in per_mode.items()}
        result[name]["n"] = len(items)
        result[name]["unmeasured_rtf_threads"] = args.threads
        result[name]["unmeasured_rtf"] = round(sum(t for t, _ in timing) / sum(s for _, s in timing), 4)
        print(name, json.dumps(result[name]), flush=True)
    val = torch.load(WORK / "cache/val_win.pt", weights_only=False)
    for item in val:
        item["score_text"] = (WORK / "pilot/val" / item["id"] / "input.score").read_text(encoding="utf-8")
    result["edits"] = edit_tests(model, val)
    for r in result["edits"]:
        print(json.dumps(r), flush=True)
    (run / "eval.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
