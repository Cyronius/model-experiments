"""CPU real-time factor of the student renderer (2026-12-02). Run inside `arbiter run --measure`.

Usage: python student/bench.py --ckpt work/student/<run>/ckpt.pt
Renders the 12 Windows val + listening scores, 3 repeats after a warm-up, per thread count and octave mode.
RTF = render seconds / audio seconds (model load excluded).
"""
import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import render as R  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    model = R.load(args.ckpt)
    scores = [(d / "input.score").read_text(encoding="utf-8") for split in ("val", "listen")
              for d in sorted((WORK / "pilot" / split).iterdir()) if (d / "input.score").exists()]
    audio = sum(len(R.render(model, s)["final"]) for s in scores) / 24000
    out = {"utterances": len(scores), "audio_seconds": round(audio, 2)}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for mode in ("learned", "rule"):
            runs = []
            for _ in range(3):
                t = time.perf_counter()
                for s in scores:
                    R.render(model, s, octave=mode)
                runs.append((time.perf_counter() - t) / audio)
            out[f"rtf_{mode}_threads{threads}"] = round(float(np.median(runs)), 4)
    print(json.dumps(out))
    Path(args.ckpt).parent.joinpath("bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
