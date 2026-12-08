"""Train voice student v4 (model2.Student2) with MR-STFT + multi-resolution adversarial loss (2026-12-04).
Reuses the f0s data pipeline (collate, take, evaluate) from distillation/voice/student/train.py.
Usage (voice .venv-train): train2.py --run DIR [--init CKPT] --train-sets train,chain_s0,... [--minutes 28]
--init loads every weight whose shape matches (an f0s checkpoint gives all but the 2.5 ms upsampler)."""
import argparse, json, math, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model2 as M2  # noqa: E402
import train as T0  # noqa: E402  (voice/student/train.py, on sys.path via model2)
C, Mdl = M2.C, M2.Mdl
WORK = T0.WORK


def step_losses(model, b):
    frames, fm = model.encode(b)
    pred = model.predict(frames, fm)
    lf0_n = (b["lf0"] - model.lf0_stats[0]) / model.lf0_stats[1]
    vm = b["voiced"] * fm
    l_f0 = (torch.abs(pred["lf0_norm"] - lf0_n) * vm).sum() / vm.sum().clamp(min=1)
    l_vuv = (F.binary_cross_entropy_with_logits(pred["voiced_logit"], b["voiced"], reduction="none") * fm).sum() / fm.sum()
    l_gate = (F.binary_cross_entropy_with_logits(pred["gate_logit"], b["gate"], reduction="none") * fm).sum() / fm.sum()
    params = model.decode(frames, fm, b["lf0"], b["voiced"])
    L, st = b["crop"], b["starts"]
    p = {k: T0.take(v, st, L, model.sub) for k, v in params.items()}
    lead, octave = model.synth(p, T0.take(b["lf0"], st, L), T0.take(b["gate"], st, L), b["active"])
    l_final = Mdl.mrstft(lead + octave, b["final"])
    l_lead = Mdl.mrstft(lead, b["lead"])
    l_oct = Mdl.mrstft(octave, b["octave"])
    total = l_final + l_lead + .5 * l_oct + l_f0 + .5 * l_vuv + .5 * l_gate
    return total, lead + octave, {"final": l_final.item(), "lead": l_lead.item(), "oct": l_oct.item(),
                                  "f0": l_f0.item(), "vuv": l_vuv.item(), "gate": l_gate.item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init")
    ap.add_argument("--train-sets", default="train")
    ap.add_argument("--minutes", type=float, default=28)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--total-steps", type=int, default=12000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--noise-fft", type=int, default=256)
    ap.add_argument("--adv", type=float, default=0.1, help="adversarial loss weight (0 disables the critic)")
    ap.add_argument("--fm", type=float, default=0.5, help="feature-matching loss weight")
    ap.add_argument("--adv-start", type=int, default=1000)
    ap.add_argument("--resid-fft", type=int, default=0, help="learned-phase residual branch FFT size (0: off)")
    ap.add_argument("--mpd", action="store_true", help="add HiFi-GAN period discriminators to the critic")
    ap.add_argument("--width", type=int, default=192, help="encoder/decoder width (2026-12-04: the synth ceiling showed the network, not the synth, limits quality)")
    ap.add_argument("--width-f0", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    stats = json.loads((WORK / "cache/stats.json").read_text())
    train = [i for s in a.train_sets.split(",") for i in torch.load(WORK / f"cache/{s}.pt", weights_only=False)]
    val_win = torch.load(WORK / "cache/val_win.pt", weights_only=False)
    val_lx = torch.load(WORK / "cache/val_lx.pt", weights_only=False)[:12]
    model = M2.Student2(sub=a.sub, noise_fft=a.noise_fft, resid_fft=a.resid_fft, d=a.width, d_f0=a.width_f0, lf0_mean=stats["lf0_mean"], lf0_std=stats["lf0_std"])
    disc = M2.Critic(a.mpd)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(.8, .99))
    step, ckpt = 0, run / "ckpt.pt"
    if ckpt.exists():
        s = torch.load(ckpt, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
        if "disc" in s: disc.load_state_dict(s["disc"]); opt_d.load_state_dict(s["opt_d"])
    elif a.init:
        src = torch.load(a.init, weights_only=False, map_location="cpu")["model"]
        own = model.state_dict()
        keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"init: {len(keep)} of {len(own)} tensors from {a.init}; new: {sorted(set(own) - set(keep))}", flush=True)
    sched = lambda s: min(1, s / 500) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, s / a.total_steps))))
    log = (run / "train.jsonl").open("a")
    print(f"params {Mdl.param_count(model):,} (critic {Mdl.param_count(disc):,})  train utterances {len(train)} "
          f"({sum(i['n_samples'] for i in train) / C.RATE / 60:.1f} min)  start step {step}", flush=True)
    save = lambda: torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "disc": disc.state_dict(),
                               "opt_d": opt_d.state_dict(), "step": step, "cfg": model.cfg}, ckpt)
    t0, last, acc = time.time(), time.time(), {}
    while not (a.minutes and time.time() - t0 > a.minutes * 60):
        for g in opt.param_groups: g["lr"] = a.lr * sched(step)
        b = T0.collate(random.sample(train, a.batch), a.crop)
        loss, fake, parts = step_losses(model, b)
        real = b["final"]
        if a.adv > 0 and step >= a.adv_start:
            ld = 0
            for (dr, _), (df, _) in zip(disc(real), disc(fake.detach())):
                ld = ld + torch.mean((dr - 1) ** 2) + torch.mean(df ** 2)
            opt_d.zero_grad(); ld.backward(); opt_d.step()
            adv, fmatch = 0, 0
            with torch.no_grad():
                real_out = disc(real)
            for (df, ff), (_, fr) in zip(disc(fake), real_out):
                adv = adv + torch.mean((df - 1) ** 2)
                fmatch = fmatch + sum(F.l1_loss(x, y) for x, y in zip(ff, fr)) / len(ff)
            loss = loss + a.adv * adv + a.fm * fmatch
            parts.update(d=ld.item(), adv=adv.item(), fmatch=fmatch.item())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        for k, v in parts.items(): acc[k] = acc.get(k, 0) + v
        if step % 100 == 0:
            row = {"step": step, "sec_per_step": round((time.time() - last) / 100, 3), **{k: round(v / 100, 4) for k, v in acc.items()}}
            last, acc = time.time(), {}
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        if step % a.eval_every == 0:
            row = {"step": step, "val_win": T0.evaluate(model, val_win), "val_lx": T0.evaluate(model, val_lx)}
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
            save()
    save()
    row = {"step": step, "final": True, "val_win": T0.evaluate(model, val_win), "val_lx": T0.evaluate(model, val_lx)}
    print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
