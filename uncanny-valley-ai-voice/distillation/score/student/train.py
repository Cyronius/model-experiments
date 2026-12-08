# Train the score student on exported datasets, then write CPU weights for the JS runtime. 2026-12-01
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import CONFIGS, build, count_parameters

AUG_RATE = 0.7
OUT_LABELS = ["dur_log_ratio", "pause_logit", "pause_log_ms", "pitch_start_100c", "pitch_end_100c"]


def load(paths, split):
    items = []
    for path in paths:
        items += json.load(open(path, encoding="utf8"))["splits"][split]
    return items


def batchify(items, token_dropout=0.0):
    if token_dropout:
        def vary(x):
            tokens = random.choice(x["dirAug"]) if x.get("dirAug") and random.random() < AUG_RATE else x["dirTokens"]
            return dict(x, dirTokens=[t for t in tokens if random.random() > token_dropout] or tokens[:1])
        items = [vary(x) for x in items]
    n = max(len(x["phone"]) for x in items)
    t = max([len(x["dirTokens"]) for x in items] + [1])

    def pad(key, dtype, width=None):
        shape = (len(items), n) if width is None else (len(items), n, width)
        out = torch.zeros(shape, dtype=dtype)
        for i, x in enumerate(items):
            v = torch.tensor(x[key], dtype=dtype)
            out[i, : len(v)] = v
        return out

    flags = torch.zeros(len(items), n, 5)
    for i, x in enumerate(items):
        m = len(x["phone"])
        cols = [x["wordFirst"], x["wordLast"], x["clauseFinal"], x["sentenceFinal"],
                [math.log(p / 60.0) for p in x["prior"]]]
        flags[i, :m] = torch.tensor(cols, dtype=torch.float32).T
    pad_mask = torch.ones(len(items), n, dtype=torch.bool)
    tokens = torch.zeros(len(items), t, dtype=torch.long)
    token_mask = torch.zeros(len(items), t)
    for i, x in enumerate(items):
        pad_mask[i, : len(x["phone"])] = False
        tokens[i, : len(x["dirTokens"])] = torch.tensor(x["dirTokens"], dtype=torch.long)
        token_mask[i, : len(x["dirTokens"])] = 1
    inputs = dict(phone=pad("phone", torch.long), stress=pad("stress", torch.long), punct=pad("punct", torch.long),
                  flags=flags, pad=pad_mask, tokens=tokens, token_mask=token_mask)
    prior = pad("prior", torch.float32).clamp(min=1)
    target = dict(
        dur=torch.log(pad("durMs", torch.float32).clamp(min=1) / prior), dur_mask=pad("durMask", torch.float32),
        pause=(pad("pauseMs", torch.float32) > 0).float(), pause_ms=torch.log(pad("pauseMs", torch.float32).clamp(min=1) / 100),
        pause_mask=pad("pauseMask", torch.float32),
        pitch=pad("pitch", torch.float32, 2) / 100, pitch_mask=pad("pitchMask", torch.float32))
    return inputs, target


def losses(out, t):
    dur = (F.smooth_l1_loss(out[..., 0], t["dur"], reduction="none", beta=0.2) * t["dur_mask"]).sum() / t["dur_mask"].sum().clamp(min=1)
    pause = (F.binary_cross_entropy_with_logits(out[..., 1], t["pause"], reduction="none") * t["pause_mask"]).sum() / t["pause_mask"].sum().clamp(min=1)
    has = t["pause_mask"] * t["pause"]
    pause_ms = (F.smooth_l1_loss(out[..., 2], t["pause_ms"], reduction="none", beta=0.2) * has).sum() / has.sum().clamp(min=1)
    pitch = (F.smooth_l1_loss(out[..., 3:5], t["pitch"], reduction="none", beta=0.2).sum(-1) * t["pitch_mask"]).sum() / t["pitch_mask"].sum().clamp(min=1)
    return dur, pause, pause_ms, pitch


def run(model, items, batch_size, optimizer=None, scheduler=None, token_dropout=0.0):
    order = list(range(len(items)))
    if optimizer:
        random.shuffle(order)
    totals = np.zeros(4)
    count = 0
    for i in range(0, len(order), batch_size):
        batch = [items[j] for j in order[i : i + batch_size]]
        inputs, target = batchify(batch, token_dropout if optimizer else 0.0)
        with torch.set_grad_enabled(optimizer is not None):
            parts = losses(model(**inputs), target)
            loss = parts[0] * 2 + parts[1] + parts[2] + parts[3]
        if optimizer:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        totals += np.array([float(p.detach()) for p in parts]) * len(batch)
        count += len(batch)
    return dict(zip(["dur", "pause", "pause_ms", "pitch"], (totals / max(count, 1)).round(4).tolist()))


def export(model, path):
    tensors, blobs, offset = {}, [], 0
    for name, p in model.state_dict().items():
        a = p.detach().cpu().numpy().astype("<f4")
        tensors[name] = dict(shape=list(a.shape), offset=offset)
        blobs.append(a.tobytes())
        offset += a.size
    Path(str(path) + ".bin").write_bytes(b"".join(blobs))
    Path(str(path) + ".json").write_text(json.dumps(dict(config=model.cfg, outputs=OUT_LABELS, tensors=tensors, floats=offset)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="comma-separated dataset JSON files")
    ap.add_argument("--config", choices=list(CONFIGS), default="full")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=10)
    ap.add_argument("--token-dropout", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--select", choices=["best", "last"], default="best",
                    help="export the epoch with the lowest weighted validation loss (2026-12-03), or the last epoch")
    ap.add_argument("--pitch-weight", type=float, default=1.0,
                    help="weight of pitch loss in --select best; 0 selects on timing only (2026-12-04: the voices ignore score pitch)")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    paths = a.data.split(",")
    train, val = load(paths, "train"), load(paths, "val")
    model = build(a.config)
    params = count_parameters(model)
    steps = a.epochs * math.ceil(len(train) / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    print(f"config={a.config} parameters={params} train={len(train)} val={len(val)}", flush=True)
    started, history = time.time(), []
    best = (math.inf, None, 0)
    for epoch in range(a.epochs):
        model.train()
        tr = run(model, train, a.batch, opt, sched, a.token_dropout)
        model.eval()
        va = run(model, val, a.batch) if val else {}
        history.append(dict(epoch=epoch + 1, train=tr, val=va))
        score = va["dur"] * 2 + va["pause"] + va["pause_ms"] + a.pitch_weight * va["pitch"] if va else -epoch
        if score < best[0]:
            best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1)
        if epoch % 5 == 4 or epoch == a.epochs - 1:
            print(f"epoch {epoch + 1} train={tr} val={va}", flush=True)
        if time.time() - started > a.max_minutes * 60:
            print("stopping at time budget", flush=True)
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.select == "best" and best[1] is not None:
        model.load_state_dict(best[1])
        print(f"exporting best epoch {best[2]} (weighted val loss {best[0]:.4f})", flush=True)
    export(model, a.out)
    Path(a.out + ".train.json").write_text(json.dumps(dict(
        config=a.config, parameters=params, data=paths, epochs_run=len(history), seconds=round(time.time() - started, 1),
        train_examples=len(train), val_examples=len(val), history=history[-1:], threads=a.threads, seed=a.seed,
        select=a.select, exported_epoch=best[2] if a.select == "best" else len(history),
        exported_val=history[(best[2] if a.select == "best" else len(history)) - 1]["val"])))


if __name__ == "__main__":
    main()
