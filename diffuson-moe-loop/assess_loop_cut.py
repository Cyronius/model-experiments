"""Compare half-strength and zeroed MLP columns on fresh two-block generations."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median

import torch

from assess_feedback import block_metrics
from assess_generation import generate, load_routes, raw_passages
from assess_weight_edit import retention, scaled_columns, write_json
from chat_data import render
from train_bank import BANKS


CHAT_CHECKS = (
    ("word", "Reply with exactly the word violet.", "violet"),
    ("add", "What is 17 plus 26? Reply with only the number.", "43"),
    ("letter", "What is the final letter of lantern? Output only that letter.", "n"),
    ("sort", "Place 9, 2, and 5 in ascending order. Use a comma and a space between numbers.", "2, 5, 9"),
    ("subtract", "What is 100 minus 37? Output only the number.", "63"),
    ("parity", "Is seven an even number? Reply with just yes or no in lowercase.", "no"),
    ("abbreviation", "Give only the uppercase abbreviation for Portable Document Format.", "PDF"),
    ("reverse", "Write the word dog backwards. Reply with only the result.", "god"),
)


def fresh_passages(tokenizer, public, private):
    previous = {document for _, _, document, _ in raw_passages(tokenizer, public, private)}
    fresh = list(raw_passages(tokenizer, public, private, seed=64133, exclude=previous,
                              public_count=8, private_count=4))
    documents = {document for _, _, document, _ in fresh}
    if len(documents) != len(fresh) or previous & documents:
        raise ValueError("Fresh passages must come from distinct, previously unused documents")
    return fresh


def raw_blocks(qwen, head, layers, config, tokenizer, eos, device, groups):
    results = {}
    block = config.block_size
    for cohort, passages in groups.items():
        rows = []
        for start in range(0, len(passages), 12):
            batch = passages[start:start + 12]
            prefixes = [ids[:2 * block] for _, ids in batch]
            orders = []
            generated = generate(qwen, head, layers, prefixes, config, eos, 2 * block, device,
                                 reveal_order=orders)
            for (name, _), prefix, (tokens, ended), reveal in zip(batch, prefixes, generated, orders):
                first, second = tokens[:block], tokens[block:]
                row = {
                    "name": name,
                    "eos": ended,
                    "first": block_metrics(first, prefix[-block:], reveal[:block]),
                    "second": block_metrics(second, first, [position - block for position in reveal[block:]]),
                }
                if cohort == "public":
                    row["text"] = tokenizer.decode(tokens, skip_special_tokens=False)
                rows.append(row)
        results[cohort] = rows
    return results


def chat_outputs(qwen, head, layers, config, tokenizer, eos, device):
    results = {}
    for name, question, expected in CHAT_CHECKS:
        prompt, _ = render([
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": ""},
        ])
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        (tokens, ended), = generate(qwen, head, layers, [ids], config, eos, 32, device)
        answer = tokenizer.decode(tokens, skip_special_tokens=False).strip()
        results[name] = {"answer": answer, "expected": expected, "pass": answer == expected, "eos": ended}
    return results


def report(name, result, block):
    for cohort, rows in result["raw"].items():
        for phase in ("first", "second"):
            complete = [row[phase] for row in rows if row[phase]["tokens"] == block]
            if not complete:
                print(f"{name} {cohort} {phase}: no complete blocks", flush=True)
                continue
            loop_steps = [row["first_loop_reveal_step"] for row in complete
                          if row["first_loop_reveal_step"] is not None]
            print(f"{name} {cohort} {phase}: {len(complete)}/{len(rows)} full blocks; "
                  f"repeat {mean(row['repeat_share'] for row in complete):.1%}; "
                  f"loops {len(loop_steps)}/{len(complete)}; "
                  f"median loop reveal {median(loop_steps) if loop_steps else 'none'}", flush=True)
    chat = {source: round(mean(loss), 4) for source, loss in result["retention"].items()}
    passed = sum(row["pass"] for row in result["chat"].values())
    print(f"{name}: retention masked CE {chat}; exact chat checks {passed}/{len(result['chat'])}",
          flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "chunk", "public", "private", "chat", "columns", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.chunk, device)
    layers = routes["mixed"]
    start, end = BANKS["middle"]
    projections = {layer: layers[layer].mlp.down_proj for layer in range(start, end)}
    saved = json.loads(args.columns.read_text())
    edits = saved["plans"]
    conditions = {
        "baseline": (1.0, {}),
        "causal-half": (saved["scale"], edits["causal"]),
        "causal-zero": (0.0, edits["causal"]),
        **{name: (0.0, edits[name]) for name in ("random-1", "random-2", "random-3")},
    }
    groups = defaultdict(list)
    for cohort, name, _, ids in fresh_passages(tokenizer, args.public, args.private):
        groups[cohort].append((name, ids))
    print(f"Fresh passages: { {name: len(rows) for name, rows in groups.items()} }", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    for name, (scale, columns) in conditions.items():
        path = args.out / f"{name}.json"
        if path.exists():
            continue
        if yield_file and Path(yield_file).exists():
            raise SystemExit(75)
        with scaled_columns(projections, columns, scale):
            result = {
                "raw": raw_blocks(qwen, head, layers, config, tokenizer, eos, device, groups),
                "retention": retention(qwen, head, layers, config, tokenizer, args.chat, device,
                                       windows_per_band=32),
                "chat": chat_outputs(qwen, head, layers, config, tokenizer, eos, device),
            }
        write_json(path, result)
        report(name, result, config.block_size)


if __name__ == "__main__":
    main()
