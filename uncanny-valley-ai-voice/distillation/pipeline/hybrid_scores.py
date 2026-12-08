"""Hybrid teacher's own score (timing only, no audio) for every text in a JSONL with a "text" field (2026-12-04).
Usage (.voice-venv): hybrid_scores.py IN.jsonl OUT.json [--workers 12]"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "voice/tools"))
import build_linux_corpus as B  # noqa: E402

def one(text):
    try:
        return text, B.teacher_score(text)
    except Exception as e:  # noqa: BLE001
        return text, "ERROR " + repr(e)

if __name__ == "__main__":
    texts = sorted({json.loads(l)["text"] for l in open(sys.argv[1]) if l.strip()})
    out = Path(sys.argv[2])
    have = json.loads(out.read_text()) if out.exists() else {}
    todo = [t for t in texts if t not in have]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as p:
        for t, s in p.map(one, todo):
            have[t] = s
    out.write_text(json.dumps(have, ensure_ascii=False, indent=0))
    print(len(texts), "texts,", len(todo), "new,", sum(v.startswith("ERROR") for v in have.values()), "errors")
