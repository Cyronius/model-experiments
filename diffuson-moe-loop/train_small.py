"""Train a chunk shallower than the eight middle layers it replaces.

The chunk starts as a copy of a few of the dense middle layers and learns to stand in for all
eight. Everything outside the chunk stays frozen. By default (`--loss labels`) it learns from the
true tokens of real text, like the full-depth chunks of train_all_counts.py. With `--loss teacher`
it instead matches dense Qwen's predictions at the masked positions and its hidden state after
the middle bank. Snapshots, resume and Arbiter yielding work as in train_all_counts.py.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from chat_data import load_windows
from pilot import corrupt
from qwen_init import DenseReference, read_qwen
from train_bank import BANKS


def save(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def spread(count, total=8):
    """Which of the `total` dense layers to copy: evenly spaced, keeping the first and last."""
    return [0] if count == 1 else [round(i * (total - 1) / (count - 1)) for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-init", type=Path, required=True)
    parser.add_argument("--bank", choices=BANKS, default="middle")
    parser.add_argument("--layers", type=int, required=True, help="Depth of the student chunk.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--sources", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--snapshots", type=int, nargs="+", default=[1000, 2000, 4000])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefix-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--loss", choices=["labels", "teacher"], default="labels",
                        help="Learn from the true tokens, or match dense Qwen as teacher.")
    parser.add_argument("--hidden-weight", type=float, default=1.0,
                        help="With --loss teacher: weight of the hidden-state match after "
                             "the chunk, next to the match of the teacher's predictions.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-every", type=int, default=1000)
    args = parser.parse_args()
    start, stop = BANKS[args.bank]
    if not 1 <= args.layers < stop - start:
        parser.error("The student must be shallower than the bank it replaces.")
    if sorted(set(args.snapshots)) != args.snapshots or args.snapshots[0] < 1:
        parser.error("Snapshots must be increasing positive update counts.")
    _, config, tokenizer = read_qwen(args.qwen_init)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    size = config.block_size
    windows = load_windows(args.train, args.prefix_size + size, encode, args.sources, balance=True)

    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ("device", "resume_every")}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("This output directory contains a run with different settings.")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")

    reference = DenseReference(args.qwen_init, args.device, torch.float32).eval().requires_grad_(False)
    qwen = reference.model.model
    copied = [start + index for index in spread(args.layers)]
    student = nn.ModuleList(deepcopy(qwen.layers[index]) for index in copied).requires_grad_(True)
    print(f"Student starts as dense layers {copied}.", flush=True)
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16,
                                      enabled=args.bf16)

    def run(hidden, layers, visible, rotary, positions):
        for layer in layers:
            hidden = layer(hidden, attention_mask=visible, position_embeddings=rotary,
                           position_ids=positions, past_key_values=None, use_cache=False)
        return hidden

    def losses(clean, remaining, rng):
        corrupted, masked = corrupt(clean, size, remaining, config.mask_id, rng)
        tokens, masked = corrupted.to(args.device), masked.to(args.device)
        blocks = torch.arange(tokens.size(1), device=args.device) // size
        visible = (blocks[:, None] >= blocks[None, :])[None, None]
        positions = torch.arange(tokens.size(1), device=args.device)[None, :]
        with torch.no_grad():
            stem = qwen.embed_tokens(tokens)
            shared = visible, qwen.rotary_emb(stem, positions), positions
            stem = run(stem, qwen.layers[:start], *shared)
            if args.loss == "teacher":
                target_hidden = run(stem, qwen.layers[start:stop], *shared)
                target = reference.logits(qwen.norm(run(target_hidden, qwen.layers[stop:], *shared))
                                          [:, -size:][masked])
        hidden = run(stem, student, *shared)
        logits = reference.logits(qwen.norm(run(hidden, qwen.layers[stop:], *shared))
                                  [:, -size:][masked])
        labels = F.cross_entropy(logits, clean[:, -size:].to(args.device)[masked])
        if args.loss == "labels":
            return labels, labels, labels, labels
        predictions = F.kl_div(logits.log_softmax(-1), target.log_softmax(-1), log_target=True,
                               reduction="batchmean")
        state = F.mse_loss(hidden.float(), target_hidden.float()) / target_hidden.float().pow(2).mean()
        return predictions + args.hidden_weight * state, predictions, state, labels

    probe = windows.batch(8, torch.Generator().manual_seed(args.seed))

    def dense_probe():
        # Teacher targets never change, so a moving value means the device miscomputed.
        with torch.no_grad(), autocast():
            corrupted, masked = corrupt(probe, size, 16, config.mask_id,
                                        torch.Generator().manual_seed(args.seed))
            hidden, _ = reference(corrupted.to(args.device), 16, "dense", 1)
            return F.cross_entropy(reference.logits(hidden[masked.to(args.device)]),
                                   probe[:, -size:].to(args.device)[masked.to(args.device)]).item()

    params = tuple(student.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=args.device.startswith("cuda"))
    rng = torch.Generator().manual_seed(args.seed + 300)
    step = 0
    resume = args.out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        student.load_state_dict(state["chunk"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        step = state["step"]
        print(f"Resumed at update {step}.", flush=True)
    reference_probe = dense_probe()
    print(f"Dense probe CE {reference_probe:.4f}", flush=True)

    def checkpoint():
        save(resume, {"chunk": student.state_dict(), "optimizer": optimizer.state_dict(),
                      "rng": rng.get_state(), "step": step})

    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    total = args.snapshots[-1]
    recent = []
    while step < total:
        clean = windows.batch(args.batch_size, rng)
        remaining = step % size + 1  # every mask count, equally often
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            objective, predictions, state, labels = losses(clean, remaining, rng)
        objective.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        recent.append((predictions.item(), state.item(), labels.item()))
        if step % 100 == 0 or step == total:
            kl, mse, ce = (sum(values) / len(recent) for values in zip(*recent))
            detail = f"teacher KL {kl:.3f}, hidden mismatch {mse:.3f}, " if args.loss == "teacher" else ""
            print(f"update {step}/{total}: last {len(recent)} updates, {detail}label CE {ce:.3f}",
                  flush=True)
            recent = []
        if step in args.snapshots:
            now = dense_probe()
            if abs(now - reference_probe) > 2e-3:
                raise RuntimeError(f"Dense probe moved from {reference_probe:.4f} to {now:.4f}; "
                                   "the device is computing wrong values.")
            save(args.out / f"chunk-{step}.pt", student.state_dict())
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
