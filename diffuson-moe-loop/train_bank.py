"""Train one eight-layer Qwen bank while the rest of the denoiser is frozen."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import torch
from torch import nn

from model import block_attention_mask
from pilot import TextWindows, denoising_batch, evaluate, evaluate_generations, text_tokens
from qwen_init import DenseReference, read_qwen


BANKS = {"early": (2, 10), "middle": (10, 18), "late": (18, 26)}


class ChunkBank(nn.Module):
    def __init__(self, reference, bank, copies=8):
        super().__init__()
        self.reference = reference.requires_grad_(False)
        self.config = replace(reference.config, experts=8, shortlist=1)
        self.start, self.stop = BANKS[bank]
        qwen = reference.model.model
        if len(qwen.layers) != 28 or set(qwen.config.layer_types) != {"full_attention"}:
            raise ValueError("This layout requires a 28-layer full-attention Qwen3 model.")
        self.experts = nn.ModuleList(
            deepcopy(qwen.layers[self.start:self.stop]).requires_grad_(True)
            for _ in range(copies)
        )

    def forward(self, tokens, remaining, routing, passes, phase_shift=0):
        if passes != 1:
            raise ValueError("The whole Qwen path runs once per denoising step.")
        if routing == "dense":
            return self.reference(tokens, remaining, routing, passes)
        if routing == "scheduled":
            expert = (self.config.phase(remaining) + phase_shift) % len(self.experts)
        elif isinstance(routing, tuple) and len(routing) == self.config.phases:
            expert = routing[self.config.phase(remaining)]
        else:
            expert = routing
        if not isinstance(expert, int) or not 0 <= expert < len(self.experts):
            raise ValueError(f"Unknown bank route {routing!r}.")
        qwen = self.reference.model.model
        size = self.config.block_size
        mask = block_attention_mask(tokens.size(1), size, tokens.device)[None, None]
        positions = torch.arange(tokens.size(1), device=tokens.device)[None, :]
        hidden = qwen.embed_tokens(tokens)
        rotary = qwen.rotary_emb(hidden, positions)
        layers = (*qwen.layers[:self.start], *self.experts[expert], *qwen.layers[self.stop:])
        for layer in layers:
            hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary,
                           position_ids=positions, past_key_values=None, use_cache=False)
        return qwen.norm(hidden)[:, -size:], {
            "eligible": (expert,),
            "loads": {expert: tokens.numel()},
        }

    def logits(self, hidden):
        return self.reference.logits(hidden)

    def expert_bytes(self, expert_ids):
        return sum(p.numel() * p.element_size() for i in expert_ids
                   for p in self.experts[i].parameters())


def mask_counts(config, expert):
    return [n for n in range(1, config.block_size + 1) if config.phase(n) == expert]


def check_dense_initialization(model, clean, device):
    c = model.config
    tokens = clean.to(device).clone()
    tokens[:, -c.block_size:] = c.mask_id
    with torch.no_grad():
        dense, _ = model(tokens, c.block_size, "dense", 1)
        for expert in range(len(model.experts)):
            routed, _ = model(tokens, c.block_size, expert, 1)
            torch.testing.assert_close(routed, dense, rtol=0, atol=0)


def train_expert(model, expert, windows, args):
    params = tuple(model.experts[expert].parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=args.device.startswith("cuda"))
    counts = mask_counts(model.config, expert)
    rng = torch.Generator().manual_seed(args.seed + 100 + expert)
    # A fixed count cycle covers the four mask counts in the expert's band evenly.
    for step in range(args.steps_per_expert):
        clean = windows.batch(args.batch_size, rng)
        remaining = counts[step % len(counts)]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16):
            loss, _, _ = denoising_batch(model, clean, remaining, expert, 1, rng, args.device)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == args.steps_per_expert:
            print(f"expert {expert}, {step + 1}/{args.steps_per_expert}, CE {loss.item():.3f}",
                  flush=True)
    optimizer.zero_grad(set_to_none=True)


def train_pool(model, train, args):
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    for expert, layers in enumerate(model.experts):
        checkpoint = args.out / f"expert-{expert}.pt"
        if checkpoint.exists():
            layers.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        else:
            train_expert(model, expert, train, args)
            pending = checkpoint.with_suffix(".tmp")
            torch.save(layers.state_dict(), pending)
            pending.replace(checkpoint)
            if yield_file and Path(yield_file).exists():
                return 75
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-init", type=Path, required=True)
    parser.add_argument("--bank", choices=BANKS, default="middle")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--steps-per-expert", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=16)
    parser.add_argument("--generation-samples", type=int, default=4)
    parser.add_argument("--generation-blocks", type=int, default=2)
    parser.add_argument("--prefix-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.passes = 1
    if min(args.steps_per_expert, args.batch_size, args.eval_batches, args.generation_samples,
           args.generation_blocks, args.sample_steps, args.lr) <= 0 or args.prefix_size < 0:
        parser.error("Counts and learning rate must be positive. Prefix size may be zero.")
    if args.train.resolve() == args.valid.resolve():
        parser.error("Training and validation files must be disjoint.")
    _, config, tokenizer = read_qwen(args.qwen_init)
    if args.sample_steps > config.block_size:
        parser.error("Sample step count exceeds the block size.")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    train_tokens = text_tokens([args.train], encode)
    valid_tokens = text_tokens([args.valid], encode)
    if any((tokens == config.mask_id).any() for tokens in (*train_tokens, *valid_tokens)):
        parser.error("The dataset contains the reserved mask token.")
    length = args.prefix_size + config.block_size
    train = TextWindows(train_tokens, length)
    valid = TextWindows(valid_tokens, length)
    generation = TextWindows(valid_tokens, args.prefix_size + config.block_size * args.generation_blocks)

    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("This output directory contains a bank run with different settings.")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")
    model = ChunkBank(DenseReference(args.qwen_init, args.device, torch.float32), args.bank).eval()
    probe = valid.batch(1, torch.Generator().manual_seed(args.seed))
    with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16):
        check_dense_initialization(model, probe, args.device)
    print("All eight initialized routes match the dense model exactly.", flush=True)

    status = train_pool(model, train, args)
    if status:
        return status
    with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16):
        report = {
            "bank": args.bank,
            "layers_zero_based": list(range(model.start, model.stop)),
            "mask_bands": [mask_counts(model.config, i) for i in range(model.config.experts)],
            "dense": evaluate(model, valid, args, "dense"),
            "scheduled": evaluate(model, valid, args, "scheduled"),
            "shifted": evaluate(model, valid, args, "scheduled", phase_shift=1),
            "fixed": [evaluate(model, valid, args, i) for i in range(model.config.experts)],
            "generations": {mode: evaluate_generations(model, generation, decode,
                                                     tokenizer.get_vocab_size(), args, mode)
                            for mode in ("dense", "scheduled")},
        }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved to {args.out / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
