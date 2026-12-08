"""Voice training texts with rotating training directions, as chain.mjs items (2026-12-04)."""
import json, sys
from pathlib import Path
V = Path(__file__).resolve().parents[1] / "voice/corpus"
D = json.loads((Path(__file__).resolve().parents[1] / "score/corpus/directions.json").read_text())
classes = ["neutral", "calm", "deadpan", "emphatic"]
texts = [("cw", t) for t in json.loads((V / "pilot.json").read_text())["train"]] + \
        [("cl", t) for t in json.loads((V / "expand.json").read_text())["train"]]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for n, (tag, text) in enumerate(texts):
    c = classes[(n + seed) % 4]
    print(json.dumps({"id": f"{tag}-{n:04d}-s{seed}", "text": text, "direction": D[c][((n + seed) // 4) % 4], "directionClass": c}))
