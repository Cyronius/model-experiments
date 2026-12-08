"""Upper bound of the voice student's synth (2026-12-04): fit its per-frame parameters directly to each teacher clip, then STT.
Usage: synth_ceiling.py --ckpt CKPT --items runs/probe-train/items.jsonl --out DIR [--steps 300] [--shard i/n]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "voice2")); sys.path.insert(0, str(HERE.parent / "voice/student"))
import model2, model as Mdl, train as T, render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
k, n = map(int, a.shard.split("/"))
want = [json.loads(l)["id"] for l in open(a.items)][k::n]
cache = {i["id"]: i for i in torch.load(HERE.parent / "voice/work/cache/train.pt", weights_only=False) if i["id"] in want}
model = model2.load(a.ckpt).eval()
for p in model.parameters(): p.requires_grad_(False)
a.out.mkdir(parents=True, exist_ok=True)
for cid in want:
    if (a.out / f"{cid}.wav").exists(): continue
    b = T.collate([cache[cid]])
    with torch.no_grad():
        frames, fm = model.encode(b)
        p0 = model.decode(frames, fm, b["lf0"], b["voiced"])
    # free parameters: log of each synth amplitude, started from the trained student's prediction
    free = {key: torch.log(v.clamp(min=1e-7)).clone().requires_grad_(True) for key, v in p0.items()}
    opt = torch.optim.Adam(free.values(), lr=0.03)
    for step in range(a.steps):
        lead, octv = model.synth({key: torch.exp(v.clamp(max=1.0)) for key, v in free.items()}, b["lf0"], b["gate"], b["active"])
        loss = Mdl.mrstft(lead + octv, b["final"]) + Mdl.mrstft(lead, b["lead"]) + .5 * Mdl.mrstft(octv, b["octave"])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lead, octv = model.synth({key: torch.exp(v.clamp(max=1.0)) for key, v in free.items()}, b["lf0"], b["gate"], b["active"], phase0=torch.zeros(1))
        y = (lead + octv)[0, :cache[cid]["n_samples"]].numpy().astype(np.float64)
        lsd = T.lsd(torch.from_numpy(y), b["final"][0, :len(y)].double())
    R.write_wav(a.out / f"{cid}.wav", y * min(1, .94 / max(.01, np.abs(y).max())))
    print(cid, f"loss {loss.item():.3f} lsd {lsd:.2f}", flush=True)
