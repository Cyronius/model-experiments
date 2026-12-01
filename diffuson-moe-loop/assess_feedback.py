"""Locate early repetition by swapping generated block history for held-out text."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from assess_generation import generate, load_routes, raw_examples, repeats


def trigrams(tokens):
    return list(zip(tokens, tokens[1:], tokens[2:]))


def first_recurrence(trigrams_in_order, occurrences):
    counts = defaultdict(int)
    for step, trigram in trigrams_in_order:
        counts[trigram] += 1
        if counts[trigram] == occurrences:
            return step
    return None


def block_metrics(tokens, history, reveal_order):
    grams = trigrams(tokens)
    prior_grams = set(trigrams(history))
    order = {position: step for step, position in enumerate(reveal_order, 1)}
    reveal_times = [max(order[i], order[i + 1], order[i + 2]) for i in range(len(grams))]
    by_reveal = sorted(zip(reveal_times, grams))
    return {
        "tokens": len(tokens),
        "repeat_share": repeats(tokens),
        "history_copy_share": sum(gram in prior_grams for gram in grams) / max(1, len(grams)),
        "first_repeat_position": first_recurrence(enumerate(grams, 3), 2),
        "first_repeat_reveal_step": first_recurrence(by_reveal, 2),
        "first_loop_position": first_recurrence(enumerate(grams, 3), 3),
        "first_loop_reveal_step": first_recurrence(by_reveal, 3),
    }


def summarize(rows, block):
    rng = np.random.default_rng(2026)
    for route in ("dense", "mixed"):
        results = [row[route] for row in rows]
        print(f"  {route}:")
        for condition in ("first", "generated_history", "real_history"):
            metrics = [row[condition] for row in results]
            complete = [row for row in metrics if row["tokens"] == block]
            if not complete:
                print(f"    {condition}: no complete blocks")
                continue
            positions = [row["first_repeat_position"] for row in complete
                         if row["first_repeat_position"] is not None]
            reveals = [row["first_repeat_reveal_step"] for row in complete
                       if row["first_repeat_reveal_step"] is not None]
            print(f"    {condition}: n={len(complete)}, mean repeat "
                  f"{mean(row['repeat_share'] for row in complete):.1%}, "
                  f"repeated in {len(positions)}/{len(complete)}, "
                  f"at least half repeated in {sum(row['repeat_share'] >= 0.5 for row in complete)}, "
                  f"history copy {mean(row['history_copy_share'] for row in complete):.1%}, "
                  f"median first repeat position {median(positions) if positions else 'none'}, "
                  f"median reveal step {median(reveals) if reveals else 'none'}")
        paired = [row["generated_history"]["repeat_share"] - row["real_history"]["repeat_share"]
                  for row in results
                  if row["generated_history"]["tokens"] == row["real_history"]["tokens"] == block]
        if paired:
            differences = np.asarray(paired)
            draws = rng.choice(differences, size=(2000, len(paired)), replace=True).mean(1)
            low, high = np.percentile(draws, [2.5, 97.5])
            print(f"    generated minus real history: {differences.mean():+.1%} "
                  f"(paired 95% {low:+.1%} to {high:+.1%}); real history lower on "
                  f"{sum(differences > 0)}/{len(paired)} blocks")


def compare(cohort, items, saved, qwen, head, routes, config, tokenizer, eos, device):
    block = config.block_size
    prefixes = [ids[:2 * block] for _, ids in items]
    real_histories = [ids[:3 * block] for _, ids in items]
    rows = [{"name": name, "real_second_repeat_share": repeats(ids[3 * block:])}
            for name, ids in items]
    for label, layers in routes.items():
        free_order = []
        free = generate(qwen, head, layers, prefixes, config, eos, 2 * block, device,
                        reveal_order=free_order)
        real_order = []
        real = generate(qwen, head, layers, real_histories, config, eos, block, device,
                        reveal_order=real_order)
        replay_matches = 0
        for index, (row, (generated, ended), (controlled, _)) in enumerate(zip(rows, free, real)):
            prior = saved[row["name"]]
            if tokenizer.decode(prefixes[index], skip_special_tokens=False) != prior["prompt"]:
                raise ValueError(f"Prompt replay diverged in {cohort} group")
            prior_output = prior[label]
            text = tokenizer.decode(generated, skip_special_tokens=False)
            replay_matches += (text == prior_output["text"] and ended == prior_output["eos"]
                               and len(generated) == prior_output["tokens"])
            first, second = generated[:block], generated[block:]
            second_order = [position - block for position in free_order[index][block:]]
            row[label] = {
                "first": block_metrics(first, prefixes[index][-block:], free_order[index][:block]),
                "generated_history": block_metrics(second, first, second_order),
                "real_history": block_metrics(controlled, real_histories[index][-block:],
                                              real_order[index]),
            }
        print(f"  {label}: exact match to previous free generation {replay_matches}/{len(rows)}",
              flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "chunk", "public", "private", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.chunk, device)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for cohort, name, ids in raw_examples(tokenizer, args.public, args.private):
        groups[cohort].append((name, ids))
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    for cohort, items in groups.items():
        dest = args.out / f"{cohort}.json"
        print(f"{cohort}: {len(items)} passages", flush=True)
        if dest.exists():
            rows = json.loads(dest.read_text())
        else:
            if yield_file and Path(yield_file).exists():
                raise SystemExit(75)
            previous = json.loads((args.previous / f"{cohort}-{2 * config.block_size}.json").read_text())
            saved = {row["name"]: row for row in previous}
            rows = compare(cohort, items, saved, qwen, head, routes, config, tokenizer, eos, device)
            temporary = dest.with_suffix(".tmp")
            temporary.write_text(json.dumps(rows, indent=2) + "\n")
            temporary.replace(dest)
        print(f"  source text: mean second-block repeat "
              f"{mean(row['real_second_repeat_share'] for row in rows):.1%}", flush=True)
        summarize(rows, config.block_size)


if __name__ == "__main__":
    main()
