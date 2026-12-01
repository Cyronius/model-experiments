"""Assess repetition and chat retention at continuation-training checkpoints."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from assess_generation import load_routes, raw_passages
from assess_loop_cut import chat_outputs, fresh_passages, raw_blocks, report
from assess_weight_edit import retention, write_json
from qwen_init import read_qwen
from train_preloop import yield_requested


def unseen_documents(tokenizer, args):
    if args.split == "valid":
        excluded = {doc for _, _, doc, _ in raw_passages(
            tokenizer, args.public, None, split="valid", public_count=5)}
    else:
        excluded = {doc for _, _, doc, _ in raw_passages(tokenizer, args.public, args.private)}
        excluded.update(doc for _, _, doc, _ in fresh_passages(tokenizer, args.public, args.private))
        pilot = list(raw_passages(tokenizer, args.public, args.private, seed=592733, exclude=excluded,
                                  public_count=8, private_count=4))
        excluded.update(doc for _, _, doc, _ in pilot)
    passages = list(raw_passages(tokenizer, args.public, args.private, split=args.split,
                                 seed=args.seed, exclude=excluded, public_count=args.public_count,
                                 private_count=args.private_count))
    documents = {doc for _, _, doc, _ in passages}
    if len(documents) != len(passages) or documents & excluded:
        raise ValueError("Expected distinct documents outside the earlier assessments")
    return passages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "public", "private", "chat", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--version", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--split", choices=("valid", "test"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--public-count", type=int, required=True)
    parser.add_argument("--private-count", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.public_count, args.private_count) < 1:
        parser.error("Passage counts must be positive.")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    _, _, tokenizer = read_qwen(args.checkpoint)
    groups = defaultdict(list)
    for cohort, name, _, ids in unseen_documents(tokenizer, args):
        groups[cohort].append((name, ids))
    n = sum(map(len, groups.values()))
    print(f"{args.split}: {n} new documents across public and private text.", flush=True)
    for version in args.version:
        name, separator, path = version.partition("=")
        if not separator or not name or not path or Path(name).name != name:
            parser.error("Each version must be NAME=PATH with a simple local name.")
        dest = args.out / f"{name}.json"
        if dest.exists():
            continue
        if yield_requested():
            return 75
        qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, Path(path), device)
        layers = routes["mixed"]
        with torch.inference_mode():
            result = {
                "raw": raw_blocks(qwen, head, layers, config, tokenizer, eos, device, groups),
                "retention": retention(qwen, head, layers, config, tokenizer, args.chat, device,
                                       windows_per_band=32),
                "chat": chat_outputs(qwen, head, layers, config, tokenizer, eos, device),
            }
        write_json(dest, result)
        report(name, result, config.block_size)
        del qwen, head, routes, layers
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
