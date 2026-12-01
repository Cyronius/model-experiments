"""Train and compare three routing policies on held-out text."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from model import Config, Denoiser, ROUTING_MODES


def text_tokens(paths, encode):
    return [torch.tensor(encode(path.read_text()), dtype=torch.long) for path in paths]


class TextWindows:
    def __init__(self, documents, length):
        self.documents = [doc for doc in documents if len(doc) >= length]
        self.length = length
        self.starts = [len(doc) - length + 1 for doc in self.documents]
        if not self.starts:
            raise ValueError(f"Each split needs a document with at least {length} tokens.")

    def batch(self, size, rng):
        indices = torch.tensor(self.starts, dtype=torch.float32).multinomial(
            size, replacement=True, generator=rng)
        windows = []
        for index in indices.tolist():
            start = torch.randint(self.starts[index], (), generator=rng).item()
            windows.append(self.documents[index][start:start + self.length])
        return torch.stack(windows)


def corrupt(clean, block_size, remaining, mask_id, rng):
    positions = torch.rand((clean.size(0), block_size), generator=rng).topk(remaining).indices
    masked = torch.zeros(clean.size(0), block_size, dtype=torch.bool)
    masked.scatter_(1, positions, True)
    corrupted = clean.clone()
    corrupted[:, -block_size:].masked_fill_(masked, mask_id)
    return corrupted, masked


def denoising_batch(model, clean, remaining, routing, passes, rng, device, phase_shift=0):
    c = model.config
    corrupted, mask = corrupt(clean, c.block_size, remaining, c.mask_id, rng)
    mask = mask.to(device)
    target = clean[:, -c.block_size:].to(device)[mask]
    hidden, stats = model(corrupted.to(device), remaining, routing, passes, phase_shift)
    logits = model.logits(hidden[mask])
    return F.cross_entropy(logits, target), (logits.argmax(-1) == target).float().mean(), stats


@torch.no_grad()
def generate_block(model, prefix, routing, passes, steps, output_vocab, phase_shift=0):
    """Reveal a fixed number of the most confident tokens each step."""
    c = model.config
    if prefix.ndim != 2 or not 1 <= steps <= c.block_size:
        raise ValueError("Use a batched prefix and between one and block_size generation steps.")
    if not 2 <= output_vocab <= c.vocab_size:
        raise ValueError("Output vocabulary size must fit in the model embedding.")
    block = prefix.new_full((prefix.size(0), c.block_size), c.mask_id)
    remaining = c.block_size
    trace = []
    for step in range(steps):
        active = block == c.mask_id
        hidden, stats = model(torch.cat((prefix, block), dim=1), remaining, routing, passes,
                              phase_shift)
        logits = model.logits(hidden[active])[:, :output_vocab]
        if c.mask_id < output_vocab:
            logits[:, c.mask_id] = -torch.inf
        score, guesses = logits.softmax(-1).max(-1)
        confidence = hidden.new_full(active.shape, -torch.inf, dtype=torch.float32)
        confidence[active] = score
        candidates = torch.zeros_like(block)
        candidates[active] = guesses
        after = c.block_size * (steps - step - 1) // steps
        commit = confidence.topk(remaining - after, dim=1).indices
        block.scatter_(1, commit, candidates.gather(1, commit))
        trace.append({
            "remaining": remaining,
            "phase": c.phase(remaining),
            "eligible": stats["eligible"],
            "dispatched": sorted(stats["loads"]),
            "expert_weight_bytes": model.expert_bytes(stats["loads"]),
        })
        remaining = after
    return block, trace


@torch.no_grad()
def evaluate(model, windows, args, routing, phase_shift=0):
    rng = torch.Generator().manual_seed(args.seed + 1)
    c = model.config
    measurements = []
    for phase in range(c.phases):
        counts = [n for n in range(1, c.block_size + 1) if c.phase(n) == phase]
        loss, accuracy, expert_bytes, peak = 0.0, 0.0, 0, 0
        for index in range(args.eval_batches):
            remaining = counts[index % len(counts)]
            batch = windows.batch(args.batch_size, rng)
            ce, acc, stats = denoising_batch(model, batch, remaining, routing, args.passes,
                                             rng, args.device, phase_shift)
            loss += ce.item()
            accuracy += acc.item()
            expert_bytes += model.expert_bytes(stats["loads"])
            peak = max(peak, len(stats["loads"]))
        measurements.append({
            "phase": phase,
            "mask_counts": counts[:args.eval_batches],
            "mean_masked_ce": loss / args.eval_batches,
            "mean_masked_accuracy": accuracy / args.eval_batches,
            "mean_expert_weight_bytes": expert_bytes / args.eval_batches,
            "peak_distinct_experts": peak,
        })
    return measurements


def train_model(model, train, args, routing):
    config = model.config
    rng = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.device.startswith("cuda"))
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        clean = train.batch(args.batch_size, rng)
        remaining = torch.randint(1, config.block_size + 1, (), generator=rng).item()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16,
                            enabled=args.bf16):
            loss, _, stats = denoising_batch(model, clean, remaining, routing, args.passes,
                                             rng, args.device)
        (loss + args.balance * stats["balance"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            elapsed = time.perf_counter() - start
            print(f"{routing} step {step}/{args.steps}, masked CE {loss.item():.3f}, "
                  f"{elapsed:.1f}s", file=sys.stderr, flush=True)


def run(model, train, valid, generation_windows, decode, output_vocab, args, routing):
    config = model.config
    if args.steps:
        train_model(model, train, args, routing)
    model.eval()
    with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16,
                        enabled=args.bf16 and routing != "dense"):
        report = {"routing": routing, "heldout": evaluate(model, valid, args, routing)}
        if routing == "scheduled" and config.phases > 1:
            report["shifted_schedule"] = evaluate(model, valid, args, routing, phase_shift=1)
        report["generations"] = evaluate_generations(model, generation_windows, decode,
                                                     output_vocab, args, routing)
    report["generation"] = report["generations"][0]
    if args.out and args.steps:
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(config), "routing": routing, "passes": args.passes,
                    "model": model.state_dict()}, args.out / f"{routing}.pt")
    return report


def evaluate_generations(model, valid, decode, output_vocab, args, routing):
    rng = torch.Generator().manual_seed(args.seed + 2)
    return [generate_example(model, valid.batch(1, rng).to(args.device), decode, output_vocab,
                             args, routing) for _ in range(args.generation_samples)]


def generate_example(model, clean, decode, output_vocab, args, routing):
    prefix, target = clean.split((args.prefix_size, clean.size(1) - args.prefix_size), dim=1)
    context = prefix
    trace = []
    start = time.perf_counter()
    for index in range(args.generation_blocks):
        block, steps = generate_block(model, context, routing, args.passes, args.sample_steps,
                                      output_vocab)
        context = torch.cat((context, block), dim=1)
        trace.extend(dict(step, block=index) for step in steps)
    predicted = context[:, args.prefix_size:]
    predicted_ids = predicted[0].tolist()
    elapsed = time.perf_counter() - start
    return {
        "prefix": decode(prefix[0].tolist()),
        "target": decode(target[0].tolist()),
        "prediction": decode(predicted_ids),
        "aligned_token_accuracy": (predicted == target).float().mean().item(),
        "elapsed_seconds": elapsed,
        "generated_tokens": len(predicted_ids),
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path)
    parser.add_argument("--valid", nargs="+", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use tiny built-in text on CPU.")
    parser.add_argument("--qwen-init", type=Path, help="Local Qwen3 checkpoint directory.")
    parser.add_argument("--qwen-layer", type=int, default=0)
    parser.add_argument("--routing", choices=(*ROUTING_MODES, "all", "dense"), default="all")
    parser.add_argument("--load", type=Path, help="Evaluate a saved student checkpoint.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--generation-blocks", type=int, default=1)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--prefix-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--balance", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.smoke:
        if args.train or args.valid or args.qwen_init or args.device != "cpu":
            parser.error("--smoke uses built-in text, random initialization, and CPU.")
        torch.set_num_threads(1)
        args.steps = 4 if args.steps is None else args.steps
        args.eval_batches = min(args.eval_batches, 2)
        config = Config(dim=32, heads=2, kv_heads=2, head_dim=16, hidden=64, expert_hidden=32)
    else:
        evaluation_only = args.routing == "dense" or args.load or args.steps == 0
        if not args.valid or (not evaluation_only and not args.train):
            parser.error("Provide --valid and, for training, a separate --train UTF-8 text file.")
        if {path.resolve() for path in args.train or []} & {path.resolve() for path in args.valid}:
            parser.error("Training and validation files must be disjoint.")
        args.steps = (0 if evaluation_only else 1_000) if args.steps is None else args.steps
        config = Config()
    if min(args.steps, args.prefix_size) < 0 or min(
        args.batch_size, args.eval_batches, args.passes, args.generation_samples, args.generation_blocks,
    ) < 1:
        parser.error("Passes and batch sizes must be positive, and steps and prefix size nonnegative.")
    if not 1 <= args.sample_steps <= config.block_size:
        parser.error("Sample steps must be in [1, block size].")

    if args.routing == "dense" and (not args.qwen_init or args.steps or args.load or args.passes != 1):
        parser.error("The dense evaluation requires --qwen-init and one pass.")
    if args.load and (args.steps or args.routing not in ROUTING_MODES or args.smoke):
        parser.error("Use --load for evaluation of one explicit routing mode.")

    weights, reference = None, None
    if args.qwen_init:
        from qwen_init import DenseReference, load_qwen, read_qwen
        if args.routing == "dense":
            _, config, tokenizer = read_qwen(args.qwen_init)
            dtype = torch.bfloat16 if args.bf16 else torch.float32
            reference = DenseReference(args.qwen_init, args.device, dtype)
        elif args.load:
            _, config, tokenizer = read_qwen(args.qwen_init)
        else:
            config, weights, tokenizer = load_qwen(args.qwen_init, args.qwen_layer)
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
        output_vocab = tokenizer.get_vocab_size()
    else:
        encode = lambda text: list(text.encode("utf-8"))
        decode = lambda ids: bytes(ids).decode("utf-8", errors="replace")
        output_vocab = 256
    if args.smoke:
        train_text = "The train arrived at the station. The passengers picked up their bags. "
        valid_text = "The bus arrived at the depot. The driver checked the map before leaving. "
        train_tokens = [torch.tensor(encode(train_text * 10))]
        valid_tokens = [torch.tensor(encode(valid_text * 10))]
    else:
        train_tokens = text_tokens(args.train or [], encode)
        valid_tokens = text_tokens(args.valid, encode)
        if any((tokens == config.mask_id).any() for tokens in (*train_tokens, *valid_tokens)):
            parser.error("The dataset contains the reserved mask token.")
    length = args.prefix_size + config.block_size
    train = TextWindows(train_tokens, length) if args.steps else None
    valid = TextWindows(valid_tokens, length)
    generation_windows = TextWindows(valid_tokens, args.prefix_size + config.block_size * args.generation_blocks)
    if args.load:
        saved = torch.load(args.load, weights_only=True, map_location="cpu")
        if saved["routing"] != args.routing or saved["config"] != asdict(config):
            parser.error("The checkpoint configuration must match the selected model and route.")
        weights = saved["model"]
    modes = ROUTING_MODES if args.routing == "all" else (args.routing,)
    for routing in modes:
        torch.manual_seed(args.seed)
        model = reference if routing == "dense" else Denoiser(config)
        if weights is not None:
            model.load_state_dict(weights, strict=bool(args.load))
        model.to(args.device)
        report = run(model, train, valid, generation_windows, decode, output_vocab, args, routing)
        report.update({"config": asdict(config), "seed": args.seed, "train_steps": args.steps,
                       "passes": args.passes, "sample_steps": args.sample_steps, "bf16": args.bf16,
                       "batch_size": args.batch_size, "prefix_size": args.prefix_size, "lr": args.lr,
                       "qwen_layer": args.qwen_layer if args.qwen_init and routing != "dense" else None,
                       "qwen_init": str(args.qwen_init) if args.qwen_init else None})
        line = json.dumps(report)
        print(line, flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{routing}.json").write_text(line + "\n")
        del model


if __name__ == "__main__":
    main()
