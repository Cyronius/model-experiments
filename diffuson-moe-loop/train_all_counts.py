"""Train one eight-layer Qwen chunk on every mask count: the single-chunk control for the bank.

The bank spends 2,000 updates on each of eight experts, one mask band each. This run spends the
same updates on one chunk that sees all 32 mask counts, and saves snapshots along the way, so
the 2,000-update snapshot matches one expert's training and the 16,000-update snapshot matches
the whole bank's. It resumes from `resume.pt` and steps aside when Arbiter asks (exit 75).
"""

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn

from chat_data import load_windows
from pilot import denoising_batch
from qwen_init import DenseReference, read_qwen
from train_bank import BANKS, ChunkBank, check_dense_initialization


def save(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-init", type=Path, required=True)
    parser.add_argument("--bank", choices=BANKS, default="middle")
    parser.add_argument("--train", type=Path, required=True,
                        help="Raw text, or a chat window file from chat_data.py.")
    parser.add_argument("--sources", nargs="*",
                        help="For a chat window file: the sources to train on, drawn equally often.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--snapshots", type=int, nargs="+", default=[2000, 4000, 8000, 16000],
                        help="Update counts at which to save the chunk. Training stops at the last.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefix-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-every", type=int, default=1000)
    args = parser.parse_args()
    if sorted(set(args.snapshots)) != args.snapshots or args.snapshots[0] < 1:
        parser.error("Snapshots must be increasing positive update counts.")
    _, config, tokenizer = read_qwen(args.qwen_init)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    windows = load_windows(args.train, args.prefix_size + config.block_size, encode, args.sources,
                           balance=True)

    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ("device", "resume_every")}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("This output directory contains a run with different settings.")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")

    model = ChunkBank(DenseReference(args.qwen_init, args.device, torch.float32), args.bank,
                      copies=1).eval()
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16,
                                      enabled=args.bf16)
    probe = windows.batch(8, torch.Generator().manual_seed(args.seed))

    def dense_probe():
        # The frozen dense path never changes, so a moving value means the device miscomputed.
        with torch.no_grad(), autocast():
            loss, _, _ = denoising_batch(model, probe, 16, "dense", 1,
                                         torch.Generator().manual_seed(args.seed), args.device)
        return loss.item()

    with autocast():
        check_dense_initialization(model, probe[:1], args.device)
    print("The copied chunk matches the dense model exactly.", flush=True)

    params = tuple(model.experts[0].parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=args.device.startswith("cuda"))
    rng = torch.Generator().manual_seed(args.seed + 100 + config.experts)
    step = 0
    resume = args.out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.experts[0].load_state_dict(state["chunk"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        step = state["step"]
        print(f"Resumed at update {step}.", flush=True)
    reference_probe = dense_probe()
    print(f"Dense probe CE {reference_probe:.4f}", flush=True)

    def checkpoint():
        save(resume, {"chunk": model.experts[0].state_dict(), "optimizer": optimizer.state_dict(),
                      "rng": rng.get_state(), "step": step})

    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    total = args.snapshots[-1]
    while step < total:
        clean = windows.batch(args.batch_size, rng)
        remaining = step % config.block_size + 1  # every mask count, equally often
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            loss, _, _ = denoising_batch(model, clean, remaining, 0, 1, rng, args.device)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % 100 == 0 or step == total:
            print(f"update {step}/{total}, {remaining} masks, CE {loss.item():.3f}", flush=True)
        if step in args.snapshots:
            now = dense_probe()
            if abs(now - reference_probe) > 2e-3:
                raise RuntimeError(f"Dense probe moved from {reference_probe:.4f} to {now:.4f}; "
                                   "the device is computing wrong values.")
            save(args.out / f"chunk-{step}.pt", model.experts[0].state_dict())
            checkpoint()
            print(f"Saved the {step}-update chunk. Dense probe CE {now:.4f}", flush=True)
        elif step % args.resume_every == 0:
            checkpoint()
        if step < total and yield_file and Path(yield_file).exists():
            checkpoint()
            print(f"Stepping aside at update {step}.", flush=True)
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
