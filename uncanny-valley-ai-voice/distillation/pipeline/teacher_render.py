"""Big-pipeline renders for the evaluation (2026-12-04). Run with the repo .voice-venv (Piper).
--mode own:    hybrid teacher with its own timing -> OUT/<id>.wav and OUT/<id>.score
--mode scores: hybrid adapter on given scores (SCORES/<id>.score, e.g. chain timing) -> OUT/<id>.wav"""
import argparse, json, sys, wave
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "distillation/voice/tools"))

def write(path, pcm):
    pcm = np.asarray(pcm)
    if pcm.dtype.kind == "i": pcm = pcm.astype(float) / 32768
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())

T = None
def job(args):
    global T
    mode, item, out, scores = args
    if T is None:
        from teacher import Teacher
        T = Teacher()
    try:
        if mode == "own":
            pcm, score = T.teacher(item["text"])
            (out / f'{item["id"]}.score').write_text(score)
        else:
            res = T.render(item["text"], (scores / f'{item["id"]}.score').read_text())
            pcm = res["final"]
        write(out / f'{item["id"]}.wav', pcm)
        return item["id"], None
    except Exception as e:
        return item["id"], str(e)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", choices=("own", "scores"), default="own")
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in a.items.read_text().splitlines() if l]
    todo = [i for i in items if not (a.out / f'{i["id"]}.wav').exists()]
    with Pool(a.workers) as p:
        for id_, err in p.imap_unordered(job, [(a.mode, i, a.out, a.scores) for i in todo]):
            if err: print(id_, "ERROR", err, flush=True)
    print(f"{len(items) - len(todo)} cached, {len(todo)} rendered into {a.out}")
