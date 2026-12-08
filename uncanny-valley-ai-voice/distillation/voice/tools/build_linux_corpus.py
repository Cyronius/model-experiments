"""Render the Linux expansion label set (2026-12-02). Resumable: finished lines are skipped.

Same files per line as work/pilot/ (input.score, text.txt, teacher.wav, piper_raw.wav, stems.npz, meta.json).
The teacher score comes from teacher_score(), which runs the first half of hybrid.render_text (a fresh Piper
session, then plan_sentence). The stems come from the adapter. Every --check-every-th line also runs the
full unmodified teacher and records the max sample gap to the adapter (must be 0).

Usage: python tools/build_linux_corpus.py [--workers 8] [--limit-seconds 1700] [--check-every 20]
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import teacher as T  # noqa: E402

H = T.H
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/linux"
_TCH = None


def teacher_score(text):
    """First half of hybrid.render_text: the score the unmodified teacher would write."""
    guide_text = re.sub(r"\beSpeak\b", "ee speak", text)
    measured = json.loads(H.node("measure", json.dumps({"text": guide_text, "rate": H.PRESET["guideWordsPerMinute"]}).encode()))
    vowels, averages = set(measured["vowels"]), measured["averages"]
    piper = H.load_piper(T.MODEL)
    config = H.SynthesisConfig(noise_w_scale=0)
    events = []
    for guide in measured["sentences"]:
        spans, offset = [], 0
        for chunk in piper.synthesize(guide["text"], syn_config=config, include_alignments=True):
            spans.extend(H.piper_spans(chunk, offset, averages))
            offset += len(chunk.audio_float_array)
        if spans:
            events.extend(e for e, _ in H.plan_sentence(guide["events"], spans, piper.config.sample_rate, averages))
    length = sum(e.ms for e in events) * 24
    if not length or length > 30_000 * 24:
        raise ValueError("text yields no speech or more than 30 s")
    lines = ["score 1 robot"]
    for event in events:
        if event.phone:
            suffix = ""
            if event.phone in vowels:
                key = "robotStressedPitchHz" if event.stressed else "robotPitchHz"
                suffix = f" 0%={H.PRESET[key]}Hz"
            lines.append(f"phone /{event.phone}/ {event.ms}ms{suffix}")
        else:
            lines.append(f"pause {event.ms}ms")
    return "\n".join([*lines, "end", ""])


def work(job):
    global _TCH
    uid, split, text, check = job
    d = OUT / split / uid
    if (d / "meta.json").exists():
        return json.loads((d / "meta.json").read_text(encoding="utf-8")), "skip"
    if _TCH is None:
        _TCH = T.Teacher()
    t0 = time.time()
    try:
        score = teacher_score(text)
        a = _TCH.render(text, score)
    except Exception as error:  # noqa: BLE001 - record and move on
        return {"id": uid, "split": split, "text": text, "error": repr(error)}, "error"
    seconds = time.time() - t0
    gap = None
    if check:
        ref, ref_score = _TCH.teacher(text)
        gap = float(np.max(np.abs(ref - a["final"]))) if ref_score == score and len(ref) == len(a["final"]) else float("inf")
    f0 = T.lead_f0(a["lead_pre"])
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "stems.npz", final=a["final"].astype(np.float32), lead=a["lead"].astype(np.float32),
                        octave=a["octave"].astype(np.float32), gate=a["gate"].astype(np.float16),
                        carrier=a["carrier"].astype(np.float32), f0_10ms=f0.astype(np.float32))
    (d / "input.score").write_text(score, encoding="utf-8")
    (d / "text.txt").write_text(text, encoding="utf-8")
    T.write_wav(d / "teacher.wav", a["final"])
    T.write_wav(d / "piper_raw.wav", a["piper_raw"], a["piper_rate"])
    meta = {"id": uid, "split": split, "text": text, "platform": "linux", "sample_rate": H.RATE,
            "seconds": round(len(a["final"]) / H.RATE, 3), "build_seconds": round(seconds, 2),
            "adapter_vs_teacher_max_abs": gap, "unaligned_phones": len(a["unaligned"]),
            "gate_fraction": round(float((a["gate"] > 0).mean()), 4),
            "events": [{"phone": ph, "start": int(lo), "end": int(hi)} for ph, lo, hi in a["events"]]}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta, "new"


def versions():
    def out(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[0]
        except (OSError, IndexError):
            return None
    import onnxruntime
    return {"platform": platform.platform(), "python": platform.python_version(), "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__, "node": out(["node", "--version"]), "ffmpeg": out(["ffmpeg", "-version"]),
            "rubberband": out(["pacman", "-Q", "rubberband"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-seconds", type=float, default=0, help="stop submitting new lines after this long")
    ap.add_argument("--check-every", type=int, default=20)
    args = ap.parse_args()
    spec = json.loads((ROOT / "corpus/expand.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    fp = T.fingerprint()
    fp["environment"] = versions()
    (OUT / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False), encoding="utf-8")
    jobs = [(f"lx-{split}-{n:04d}", split, text, n % args.check_every == 0)
            for split in ("train", "val") for n, text in enumerate(spec[split])]
    start, done, errors, new = time.time(), [], [], 0
    pending = [j for j in jobs if not (OUT / j[1] / j[0] / "meta.json").exists()]
    print(f"{len(jobs)} lines, {len(pending)} to render, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures, queue = set(), list(pending)
        while queue or futures:
            while queue and len(futures) < 2 * args.workers and not (args.limit_seconds and time.time() - start > args.limit_seconds):
                futures.add(pool.submit(work, queue.pop(0)))
            if not futures:
                break
            finished = next(as_completed(futures))
            futures.remove(finished)
            meta, state = finished.result()
            if state == "error":
                errors.append(meta)
                print("ERROR", meta["id"], meta["error"], flush=True)
            elif state == "new":
                new += 1
                if new % 25 == 0 or meta["adapter_vs_teacher_max_abs"] is not None:
                    print(f"{meta['id']} {meta['seconds']}s audio, {meta['build_seconds']}s build, check gap "
                          f"{meta['adapter_vs_teacher_max_abs']}, {new} new, {time.time() - start:.0f}s elapsed", flush=True)
    index = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/*/meta.json"))]
    (OUT / "index.json").write_text(json.dumps([{k: v for k, v in m.items() if k != "events"} for m in index],
                                               indent=1, ensure_ascii=False), encoding="utf-8")
    old_errors = json.loads((OUT / "errors.json").read_text()) if (OUT / "errors.json").exists() else []
    (OUT / "errors.json").write_text(json.dumps(old_errors + errors, indent=1, ensure_ascii=False), encoding="utf-8")
    checks = [m["adapter_vs_teacher_max_abs"] for m in index if m.get("adapter_vs_teacher_max_abs") is not None]
    print(f"done: {len(index)} of {len(jobs)} lines, {sum(m['seconds'] for m in index) / 60:.1f} min audio, {new} new this run, "
          f"{len(errors)} errors, {len(checks)} exactness checks, worst gap {max(checks) if checks else None}, "
          f"{time.time() - start:.0f}s wall", flush=True)


if __name__ == "__main__":
    main()
