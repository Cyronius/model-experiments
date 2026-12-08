"""Probe (2026-12-04): render training lines with the teacher's F0, voicing and octave gate instead of the student's predictions.
Usage: oracle_f0.py --ckpt CKPT --items ITEMS --out DIR --mode oracle|pred|oracle-vuv"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "voice2")); sys.path.insert(0, str(HERE.parent / "voice/student"))
import model2, train as T, render as R  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--mode", default="oracle")
a = ap.parse_args()
torch.set_num_threads(4)
want = [json.loads(l)["id"] for l in open(a.items)]
cache = {i["id"]: i for i in torch.load(HERE.parent / "voice/work/cache/train.pt", weights_only=False) if i["id"] in want}
model = model2.load(a.ckpt)
a.out.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    for cid in want:
        b = T.collate([cache[cid]])
        frames, fm = model.encode(b)
        pred = model.predict(frames, fm)
        lf0_p = pred["lf0_norm"] * model.lf0_stats[1] + model.lf0_stats[0]
        v_p = (torch.sigmoid(pred["voiced_logit"]) > .5).float()
        g_p = torch.sigmoid(pred["gate_logit"])
        lf0, v, g = {"oracle": (b["lf0"], b["voiced"], b["gate"]), "pred": (lf0_p, v_p, g_p),
                     "oracle-vuv": (lf0_p, b["voiced"], g_p)}[a.mode]
        params = model.decode(frames, fm, lf0, v)
        lead, octv = model.synth(params, lf0, g, b["active"], phase0=torch.zeros(1))
        y = (lead + octv)[0, :cache[cid]["n_samples"]].numpy().astype(np.float64)
        R.write_wav(a.out / f"{cid}.wav", y * min(1, .94 / max(.01, np.abs(y).max())))
