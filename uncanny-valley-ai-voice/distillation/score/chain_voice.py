"""Voice half of chain.mjs: render every score in DIR/manifest.json with the voice student (2026-12-03)."""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "voice/student"))
import render as R  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline/voice2"))
import model2  # noqa: E402  (loads f0s checkpoints and v4 ones)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--dir", required=True, type=Path)
ap.add_argument("--octave", choices=("learned", "rule"), default="learned")
ap.add_argument("--threads", type=int, default=1)
# The Windows conditioning saw only 28 training lines; the Linux one saw the whole corpus (2026-12-04).
ap.add_argument("--platform", choices=("linux", "windows"), default="linux")
args = ap.parse_args()
torch.set_num_threads(args.threads)
model = model2.load(args.ckpt)
manifest = json.loads((args.dir / "manifest.json").read_text())
for item in manifest:
    t = time.time()
    out = R.render(model, (args.dir / item["score"]).read_text(), args.platform, (), args.octave)
    item["voiceMs"] = round((time.time() - t) * 1000, 1)
    item["audioS"] = round(len(out["final"]) / R.C.RATE, 2)
    R.write_wav(args.dir / item["wav"], out["final"])
    print(f'{item["id"]}: {item["audioS"]} s audio, timing {item["timingMs"]} ms, voice {item["voiceMs"]} ms', flush=True)
(args.dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
