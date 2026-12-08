"""Train the explicit-F0 student on the teacher caches (2026-12-02). Resumable, time-boxed phases.

Usage: python student/train.py --run work/student/<name> [--minutes 28] [--threads 16] [--batch 8]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import model as Mdl  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work"


def collate(items, crop=None):
    """Pad a list of cached utterances. crop: frames per item for the synth/loss window (random start)."""
    B = len(items)
    N = max(len(i["tokens"]) for i in items)
    T = max(len(i["frame_tok"]) for i in items)
    b = {"tokens": torch.zeros(B, N, dtype=torch.long), "stress": torch.zeros(B, N, dtype=torch.long),
         "ms": torch.ones(B, N, dtype=torch.long), "frame_tok": torch.zeros(B, T, dtype=torch.long),
         "frame_pos": torch.zeros(B, T), "lf0": torch.zeros(B, T), "voiced": torch.zeros(B, T), "gate": torch.zeros(B, T),
         "platform": torch.tensor([i["platform"] for i in items]),
         "n_frames": torch.tensor([len(i["frame_tok"]) for i in items])}
    for j, i in enumerate(items):
        n, t = len(i["tokens"]), len(i["frame_tok"])
        b["tokens"][j, :n] = torch.from_numpy(i["tokens"])
        b["stress"][j, :n] = torch.from_numpy(i["stress"])
        b["ms"][j, :n] = torch.from_numpy(i["ms"])
        for k in ("frame_tok", "frame_pos", "lf0", "voiced", "gate"):
            b[k][j, :t] = torch.from_numpy(i[k])
    if crop is None:
        S = T * C.HOP
        for k in ("active", "final", "lead", "octave"):
            b[k] = torch.zeros(B, S)
            for j, i in enumerate(items):
                b[k][j, :len(i[k])] = torch.from_numpy(i[k])
        b["starts"] = torch.zeros(B, dtype=torch.long)
        return b
    L = min(crop, int(b["n_frames"].min()))
    starts = [random.randint(0, len(i["frame_tok"]) - L) for i in items]
    b["starts"] = torch.tensor(starts)
    b["crop"] = L
    for k in ("active", "final", "lead", "octave"):
        b[k] = torch.stack([torch.from_numpy(i[k][s * C.HOP:(s + L) * C.HOP]) for i, s in zip(items, starts)])
    return b


def take(x, starts, L, factor=1):
    return torch.stack([x[j, s * factor:(s + L) * factor] for j, s in enumerate(starts.tolist())])


def step_losses(model, b):
    frames, fm = model.encode(b)
    pred = model.predict(frames, fm)
    lf0_n = (b["lf0"] - model.lf0_stats[0]) / model.lf0_stats[1]
    vm = b["voiced"] * fm
    l_f0 = (torch.abs(pred["lf0_norm"] - lf0_n) * vm).sum() / vm.sum().clamp(min=1)
    l_vuv = (F.binary_cross_entropy_with_logits(pred["voiced_logit"], b["voiced"], reduction="none") * fm).sum() / fm.sum()
    l_gate = (F.binary_cross_entropy_with_logits(pred["gate_logit"], b["gate"], reduction="none") * fm).sum() / fm.sum()
    params = model.decode(frames, fm, b["lf0"], b["voiced"])        # teacher forcing: true lead F0
    L, st = b["crop"], b["starts"]
    p = {k: take(v, st, L, C.SUB) for k, v in params.items()}
    lead, octave = model.synth(p, take(b["lf0"], st, L), take(b["gate"], st, L), b["active"])
    l_final = Mdl.mrstft(lead + octave, b["final"])
    l_lead = Mdl.mrstft(lead, b["lead"])
    l_oct = Mdl.mrstft(octave, b["octave"])
    total = l_final + l_lead + .5 * l_oct + l_f0 + .5 * l_vuv + .5 * l_gate
    return total, {"final": l_final.item(), "lead": l_lead.item(), "oct": l_oct.item(), "f0": l_f0.item(),
                   "vuv": l_vuv.item(), "gate": l_gate.item()}


def lsd(a, b, n_fft=1024):
    """Same measure as tools/metrics.logspec_dist (scipy STFT, 1024 points), in torch."""
    w = torch.hann_window(n_fft, dtype=torch.float64)
    A = torch.stft(a.double(), n_fft, n_fft // 2, window=w, return_complex=True).abs() / w.sum()
    Bm = torch.stft(b.double(), n_fft, n_fft // 2, window=w, return_complex=True).abs() / w.sum()
    return float(20 * torch.sqrt(torch.mean((torch.log10(A + 1e-5) - torch.log10(Bm + 1e-5)) ** 2)))


@torch.no_grad()
def evaluate(model, items):
    model.eval()
    rows = []
    for i in items:
        b = collate([i])
        n = i["n_samples"]
        frames, fm = model.encode(b)
        pred = model.predict(frames, fm)
        out = {}
        lf0_p = pred["lf0_norm"] * model.lf0_stats[1] + model.lf0_stats[0]
        v_p = (torch.sigmoid(pred["voiced_logit"]) > .5).float()
        g_p = torch.sigmoid(pred["gate_logit"])
        for tag, lf0, v in (("tf", b["lf0"], b["voiced"]), ("pred", lf0_p, v_p)):
            params = model.decode(frames, fm, lf0, v)
            lead, octave = model.synth(params, lf0, g_p, b["active"])
            out[tag] = lsd((lead + octave)[0, :n], b["final"][0, :n])
        both = (b["voiced"][0] > 0) & (v_p[0] > 0)
        cents = 1200 / math.log(2) * (lf0_p[0] - b["lf0"][0])[both]
        gt_gate, pg = b["gate"][0] > .5, g_p[0] > .5
        rows.append({"lsd_tf": out["tf"], "lsd_pred": out["pred"],
                     "f0_rmse_cents": float(torch.sqrt(torch.mean(cents ** 2))) if both.any() else float("nan"),
                     "vuv_acc": float(((v_p[0] > 0) == (b["voiced"][0] > 0)).float().mean()),
                     "gate_iou": float((gt_gate & pg).sum() / (gt_gate | pg).sum().clamp(min=1))})
    model.train()
    if not rows:
        return {}
    return {k: round(float(np.nanmean([r[k] for r in rows])), 3) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--minutes", type=float, default=28)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--total-steps", type=int, default=40000, help="for the learning-rate schedule")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--train-sets", default="train")
    ap.add_argument("--init", help="start from this checkpoint's weights (fresh optimizer and schedule)")
    ap.add_argument("--windows-only", action="store_true", help="train on the 28 Windows lines only")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    stats = json.loads((WORK / "cache/stats.json").read_text())
    train = [i for s in args.train_sets.split(",") for i in torch.load(WORK / f"cache/{s}.pt", weights_only=False)]
    if args.windows_only:
        train = [i for i in train if i["platform"] == C.PLATFORM["windows"]]
    val_win = torch.load(WORK / "cache/val_win.pt", weights_only=False)
    val_lx = torch.load(WORK / "cache/val_lx.pt", weights_only=False)[:12]
    model = Mdl.Student(lf0_mean=stats["lf0_mean"], lf0_std=stats["lf0_std"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    step = 0
    ckpt = run / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
    elif args.init:
        model.load_state_dict(torch.load(args.init, weights_only=False, map_location="cpu")["model"])
    sched = lambda s: min(1, s / 500) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, s / args.total_steps))))
    log = (run / "train.jsonl").open("a")
    print(f"params {Mdl.param_count(model):,}  train utterances {len(train)}  "
          f"({sum(i['n_samples'] for i in train) / C.RATE / 60:.1f} min)  start step {step}", flush=True)
    t0, last, acc = time.time(), time.time(), {}

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": model.cfg}, ckpt)

    while True:
        if (args.minutes and time.time() - t0 > args.minutes * 60) or (args.max_steps and step >= args.max_steps):
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * sched(step)
        b = collate(random.sample(train, args.batch), args.crop)
        loss, parts = step_losses(model, b)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in parts.items():
            acc[k] = acc.get(k, 0) + v
        if step % 100 == 0:
            row = {"step": step, "sec_per_step": round((time.time() - last) / 100, 3), **{k: round(v / 100, 4) for k, v in acc.items()}}
            last, acc = time.time(), {}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % args.eval_every == 0:
            row = {"step": step, "val_win": evaluate(model, val_win), "val_lx": evaluate(model, val_lx)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            save()
    save()
    row = {"step": step, "final": True, "val_win": evaluate(model, val_win), "val_lx": evaluate(model, val_lx)}
    print(json.dumps(row), flush=True)
    log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
