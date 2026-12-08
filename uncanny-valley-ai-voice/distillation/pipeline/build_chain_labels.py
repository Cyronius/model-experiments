"""Voice-student labels with timing-student timing (2026-12-04). Run with the repo .voice-venv (Piper).

The voice student was trained only on the hybrid's own timing. This renders the hybrid teacher on chain.mjs
scores (timing student + clause pauses + stress markers) for the voice training texts, in the same per-line
format as work/linux (input.score, text.txt, teacher.wav, stems.npz, meta.json) under work/<set>/train/.
Usage: build_chain_labels.py --scores DIR --set chain-lx [--workers 12]   (DIR from chain.mjs --scores-only)"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")
import numpy as np
VOICE = Path(__file__).resolve().parents[1] / "voice"
sys.path.insert(0, str(VOICE / "tools"))
import teacher as T  # noqa: E402
_TCH = None

def work(job):
    global _TCH
    uid, text, score_path, out = job
    d = out / "train" / uid
    if (d / "meta.json").exists():
        return uid, "skip"
    if _TCH is None:
        _TCH = T.Teacher()
    score = Path(score_path).read_text()
    try:
        a = _TCH.render(text, score)
    except Exception as e:  # noqa: BLE001
        return uid, "error " + repr(e)
    f0 = T.lead_f0(a["lead_pre"])
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "stems.npz", final=a["final"].astype(np.float32), lead=a["lead"].astype(np.float32),
                        octave=a["octave"].astype(np.float32), gate=a["gate"].astype(np.float16),
                        carrier=a["carrier"].astype(np.float32), f0_10ms=f0.astype(np.float32))
    (d / "input.score").write_text(score)
    (d / "text.txt").write_text(text)
    T.write_wav(d / "teacher.wav", a["final"])
    meta = {"id": uid, "split": "train", "text": text, "platform": "linux", "sample_rate": T.H.RATE,
            "seconds": round(len(a["final"]) / T.H.RATE, 3), "unaligned_phones": len(a["unaligned"]),
            "events": [{"phone": ph, "start": int(lo), "end": int(hi)} for ph, lo, hi in a["events"]]}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return uid, "new"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--set", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = VOICE / "work" / a.set
    out.mkdir(parents=True, exist_ok=True)
    (out / "fingerprint.json").write_text(json.dumps(T.fingerprint(), indent=1, ensure_ascii=False))
    manifest = json.loads((a.scores / "manifest.json").read_text())
    jobs = [(m["id"], m["text"], str(a.scores / m["score"]), out) for m in manifest]
    t0, counts = time.time(), {}
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(work, j) for j in jobs]):
            uid, state = f.result()
            counts[state.split()[0]] = counts.get(state.split()[0], 0) + 1
            if state.startswith("error"): print(uid, state, flush=True)
    print(counts, f"{time.time() - t0:.0f}s", flush=True)
