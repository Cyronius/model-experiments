"""Compare two saved Qwen banks on an independent text split."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from pilot import TextWindows, evaluate, evaluate_generations, text_tokens
from qwen_init import DenseReference, read_qwen
from train_bank import ChunkBank


def load_run(path):
    return [json.loads((path / file).read_text()) for file in ("config.json", "report.json")]


def load_experts(model, path):
    for index, layers in enumerate(model.experts):
        state = torch.load(path / f"expert-{index}.pt", map_location="cpu", weights_only=True)
        layers.load_state_dict(state)


def frozen_routes(report):
    losses = [[phase["mean_masked_ce"] for phase in expert] for expert in report["fixed"]]
    fixed = min(range(len(losses)), key=lambda i: mean(losses[i]))
    lookup = tuple(min(range(len(losses)), key=lambda i: losses[i][phase])
                   for phase in range(len(losses[0])))
    return fixed, lookup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--generation-samples", type=int, default=8,
                        help="Number of prompts per sampler setting. Use 0 for masked evaluation only.")
    parser.add_argument("--batch-size", type=int, default=8)
    opts = parser.parse_args()
    if min(opts.eval_batches, opts.batch_size) < 1 or opts.generation_samples < 0:
        parser.error("Batch counts must be positive, and generation sample count nonnegative.")
    short_settings, _ = load_run(opts.short)
    settings, validation_report = load_run(opts.long)
    for field in ("qwen_init", "bank", "seed", "prefix_size", "train", "valid", "bf16"):
        if settings[field] != short_settings[field]:
            parser.error(f"The runs have different {field} values.")
    if opts.test.resolve() in {Path(settings[key]).resolve() for key in ("train", "valid")}:
        parser.error("Use a test file separate from both training and validation.")
    args = argparse.Namespace(**settings)
    args.device = opts.device
    args.eval_batches = opts.eval_batches
    args.generation_samples = opts.generation_samples
    args.batch_size = opts.batch_size
    checkpoint = Path(args.qwen_init)
    _, config, tokenizer = read_qwen(checkpoint)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    documents = text_tokens([opts.test], encode)
    test = TextWindows(documents, args.prefix_size + config.block_size)
    generation = TextWindows(documents, args.prefix_size + config.block_size * args.generation_blocks)
    model = ChunkBank(DenseReference(checkpoint, args.device, torch.float32), args.bank).eval()
    fixed, lookup = frozen_routes(validation_report)
    sample_steps = (args.sample_steps, config.block_size)
    results = {}
    report = {
        "test_path": str(opts.test.resolve()),
        "seed": args.seed,
        "eval_batches_per_band": args.eval_batches,
        "batch_size": args.batch_size,
        "long_fixed_expert_from_validation": fixed,
        "long_lookup_from_validation": lookup,
        "short_steps_per_expert": short_settings["steps_per_expert"],
        "long_steps_per_expert": settings["steps_per_expert"],
        "results": results,
    }

    def score(label, route, phase_shift=0, sample=False):
        with torch.inference_mode(), torch.autocast(torch.device(args.device).type,
                                                    dtype=torch.bfloat16, enabled=args.bf16):
            masked = evaluate(model, test, args, route, phase_shift)
            generations = {}
            if sample and args.generation_samples:
                for steps in sample_steps:
                    sample_args = argparse.Namespace(**dict(vars(args), sample_steps=steps))
                    generations[str(steps)] = evaluate_generations(
                        model, generation, decode, tokenizer.get_vocab_size(), sample_args, route)
        results[label] = {"masked": masked, "generations": generations}
        print(f"{label}: {mean(p['mean_masked_ce'] for p in masked):.4f}", flush=True)

    score("dense", "dense", sample=True)
    load_experts(model, opts.short)
    score("short_scheduled", "scheduled", sample=True)
    load_experts(model, opts.long)
    score("long_scheduled", "scheduled", sample=True)
    score("long_shifted", "scheduled", phase_shift=1)
    score("long_fixed", fixed, sample=True)
    score("long_lookup", lookup, sample=True)
    opts.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
