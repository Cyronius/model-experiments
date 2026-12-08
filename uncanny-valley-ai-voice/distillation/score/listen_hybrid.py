"""Render the listening set (results/listen-qwen-small.json) through the uncanny-valley-ai-voice hybrid. 2026-12-03
Run from the repo root: .voice-venv/bin/python distillation/score/listen_hybrid.py"""
import json, sys, wave
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "distillation/voice/tools"))
from teacher import Teacher
score_dir = ROOT / "distillation/score"
out = score_dir / "out/listen-qwen-small-hybrid"
rows = json.loads((score_dir / "results/listen-qwen-small.json").read_text())
t = Teacher()
def write(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
done_texts = set()
for r in rows:
    src = score_dir / r["file"]
    score = src.with_suffix(".score").read_text()
    # The hybrid only shapes robot audio that ends in a pause; its own scores always end with "pause 200ms".
    lines = score.strip().split("\n")
    if not lines[-2].startswith("pause"):
        score = "\n".join(lines[:-1] + ["pause 200ms", "end", ""])
    (out / src.with_suffix(".score").name).write_text(score)
    res = t.render(r["text"], score)
    write(out / src.name, res["final"])
    print(src.name, r["system"], "unaligned", len(res["unaligned"]), flush=True)
    if r["text"] not in done_texts:
        done_texts.add(r["text"])
        pcm, sc = t.teacher(r["text"])
        name = src.name.split("-")[0] + "-hybridteacher"
        write(out / (name + ".wav"), np.asarray(pcm, float) / (32768 if np.asarray(pcm).dtype.kind == "i" else 1))
        (out / (name + ".score")).write_text(sc)
        print(name, "teacher own timing", flush=True)
