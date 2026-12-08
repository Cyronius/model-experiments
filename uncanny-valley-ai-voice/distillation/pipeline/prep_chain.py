"""Pack a chain-timed label set (work/<set>/train) into work/cache/<name>.pt with the voice student's own prep.load (2026-12-04).
Usage (voice .venv-train): prep_chain.py --set chain-lx-s0 [--set ...] --name chain_train"""
import argparse, sys
from pathlib import Path
import torch
VOICE = Path(__file__).resolve().parents[1] / "voice"
sys.path.insert(0, str(VOICE / "student"))
import prep  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()
items = []
for s in a.set:
    root = VOICE / "work" / s
    gain = prep.octave_gain(root)
    for d in sorted((root / "train").glob("*/")):
        if (d / "meta.json").exists():
            items.append(prep.load(d, "linux", gain))
torch.save(items, VOICE / "work/cache" / f"{a.name}.pt")
print(a.name, len(items), "utterances", round(sum(i["n_samples"] for i in items) / 24000 / 60, 2), "min")
