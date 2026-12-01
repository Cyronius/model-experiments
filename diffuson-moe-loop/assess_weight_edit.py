"""Run direct, reversible MLP down-projection edits and matched random controls."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from assess_feedback import block_metrics
from assess_generation import generate, load_routes, raw_examples, repeats
from eval_paired import forward_layers, masked_windows
from train_bank import BANKS


def model_inputs(qwen, tokens, block):
    positions = torch.arange(tokens.size(1), device=tokens.device)[None, :]
    blocks = positions[0] // block
    hidden = qwen.embed_tokens(tokens)
    return hidden, {
        "attention_mask": (blocks[:, None] >= blocks[None, :])[None, None],
        "position_embeddings": qwen.rotary_emb(hidden, positions),
        "position_ids": positions,
        "past_key_values": None,
        "use_cache": False,
    }


def localization_inputs(qwen, head, layers, config, eos, device, passages):
    block = config.block_size
    prefixes = [ids[:2 * block] for ids in passages]
    traces = []
    free = generate(qwen, head, layers, prefixes, config, eos, block, device, reveal_order=traces)
    looping, reference, queries, outcomes = [], [], [], []
    used = 0
    for ids, (generated, ended), order in zip(passages, free, traces):
        if ended:
            continue
        prefix = ids[:2 * block]
        truth = ids[2 * block:3 * block]
        onset = block_metrics(generated, prefix[-block:], order)["first_repeat_reveal_step"]
        if onset is None:
            continue
        used += 1
        for revealed in range(max(0, onset - 3), onset):
            visible = set(order[:revealed])
            looping.append(prefix + [token if i in visible else config.mask_id
                                     for i, token in enumerate(generated)])
            reference.append(prefix + [token if i in visible else config.mask_id
                                       for i, token in enumerate(truth)])
            position = order[revealed]
            queries.append(2 * block + position)
            outcomes.append((generated[position], truth[position], revealed == onset - 1))
    if not queries:
        raise ValueError("No repetition onset found in discovery examples")
    return looping, reference, queries, outcomes, used


def channel_statistics(qwen, layers, config, device, projections, looping, reference, queries):
    activation = defaultdict(list)
    for start in range(0, len(queries), 8):
        stop = start + 8
        batch = looping[start:stop] + reference[start:stop]
        positions = torch.tensor(queries[start:stop] * 2, device=device)
        rows = torch.arange(len(batch), device=device)

        def capture(layer):
            def record(_, inputs):
                activation[layer].append(inputs[0][rows, positions].float().abs().cpu())
            return record

        hooks = [projection.register_forward_pre_hook(capture(layer))
                 for layer, projection in projections.items()]
        try:
            tokens = torch.tensor(batch, device=device)
            hidden, inputs = model_inputs(qwen, tokens, config.block_size)
            forward_layers(hidden, layers, inputs)
        finally:
            for hook in hooks:
                hook.remove()

    statistics = {}
    for layer, projection in projections.items():
        halves = [batch.chunk(2) for batch in activation[layer]]
        loop, clean = (torch.cat(parts).mean(0).numpy() for parts in zip(*halves))
        norm = projection.weight.float().norm(dim=0).cpu().numpy()
        statistics[layer] = ((loop - clean) * norm, clean, norm)
    return statistics


def matched_controls(statistics, target, exclude=None):
    controls = [{}, {}, {}]
    rng = np.random.default_rng(2026)
    for layer, (_, clean, norm) in statistics.items():
        columns = target[layer]
        covariates = np.log1p(np.column_stack((clean, norm)))
        standardized = (covariates - covariates.mean(0)) / covariates.std(0).clip(min=1e-6)
        for control in controls:
            available = np.ones(len(norm), dtype=bool)
            available[columns] = False
            if exclude is not None:
                available[exclude[layer]] = False
            matched = []
            for column in columns:
                distances = ((standardized - standardized[column]) ** 2).sum(1)
                distances[~available] = np.inf
                nearest = np.argsort(distances)[:24]
                pick = int(rng.choice(nearest))
                matched.append(pick)
                available[pick] = False
            control[layer] = matched
    return {f"random-{i}": cols for i, cols in enumerate(controls, 1)}


def candidate_columns(qwen, head, layers, config, eos, device, passages, projections, width):
    looping, reference, queries, _, used = localization_inputs(
        qwen, head, layers, config, eos, device, passages)
    print(f"Discovery: {used}/{len(passages)} validation passages, {len(queries)} paired states",
          flush=True)
    stats = channel_statistics(qwen, layers, config, device, projections, looping, reference, queries)
    target = {layer: np.argsort(score)[::-1][:width].tolist()
              for layer, (score, _, _) in stats.items()}
    return {"targeted": target, **matched_controls(stats, target)}


@contextmanager
def scaled_columns(projections, columns, scale):
    backups = []
    try:
        for layer, indices in columns.items():
            weight = projections[int(layer)].weight
            index = torch.tensor(indices, device=weight.device)
            original = weight.index_select(1, index)
            backups.append((weight, index, original))
            weight.index_copy_(1, index, original * scale)
        yield
    finally:
        for weight, index, original in backups:
            weight.index_copy_(1, index, original)


def retention(qwen, head, layers, config, tokenizer, path, device, *, windows_per_band=16):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    scores = {}
    for source in ("chat", "code", "smoltalk"):
        opts = SimpleNamespace(windows_per_band=windows_per_band, prefix_size=32,
                               sources=[source], seed=0,
                               test=path)
        sums = []
        for remaining, tokens, mask, target in masked_windows(opts, config, encode, "test"):
            hidden, inputs = model_inputs(qwen, tokens.to(device), config.block_size)
            hidden = forward_layers(hidden, layers, inputs)
            logits = head(qwen.norm(hidden[:, -config.block_size:][mask.to(device)])).float()
            loss = F.cross_entropy(logits, target.to(device), reduction="none")
            sums.append(loss.view(-1, remaining).mean(1).tolist())
        scores[source] = [item for batch in sums for item in batch]
    return scores


def evaluate(qwen, head, layers, config, tokenizer, eos, device, groups, chat):
    block = config.block_size
    raw = {}
    for cohort, passages in groups.items():
        span = [ids[:2 * block] for _, ids in passages]
        out = generate(qwen, head, layers, span, config, eos, block, device)
        raw[cohort] = []
        for (name, _), (ids, ended) in zip(passages, out):
            row = {"name": name, "repeat_share": repeats(ids), "tokens": len(ids), "eos": ended}
            if cohort == "public":
                row["text"] = tokenizer.decode(ids, skip_special_tokens=False)
            raw[cohort].append(row)
    return {"raw": raw, "retention": retention(qwen, head, layers, config, tokenizer, chat, device)}


def write_json(path, contents):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(contents, indent=2) + "\n")
    temp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "chunk", "public", "private", "chat", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()
    if args.width < 1 or not 0 <= args.scale < 1:
        parser.error("Expected positive width and parameter scale in [0, 1).")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.chunk, device)
    layers = routes["mixed"]
    start, end = BANKS["middle"]
    projections = {layer: layers[layer].mlp.down_proj for layer in range(start, end)}
    if any(args.width * 2 + 24 > p.weight.shape[1] for p in projections.values()):
        parser.error("Too many columns per projection to construct matched controls.")
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "columns.json"
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    if record.exists():
        saved = json.loads(record.read_text())
        if (saved["width"], saved["scale"]) != (args.width, args.scale):
            raise ValueError("Saved edit settings disagree with the requested settings")
        plans = saved["plans"]
    else:
        train = [ids for _, _, ids in raw_examples(tokenizer, args.public, None,
                                                  split="valid", public_count=5)]
        plans = candidate_columns(qwen, head, layers, config, eos, device, train,
                                  projections, args.width)
        write_json(record, {"width": args.width, "scale": args.scale, "plans": plans})
    groups = defaultdict(list)
    for cohort, name, ids in raw_examples(tokenizer, args.public, args.private):
        groups[cohort].append((name, ids))
    for name, columns in {"baseline": {}, **plans}.items():
        path = args.out / f"{name}.json"
        if path.exists():
            continue
        if yield_file and Path(yield_file).exists():
            raise SystemExit(75)
        with scaled_columns(projections, columns, args.scale):
            results = evaluate(qwen, head, layers, config, tokenizer, eos, device, groups, args.chat)
        write_json(path, results)
        repeat = {cohort: round(mean(row["repeat_share"] for row in rows), 4)
                  for cohort, rows in results["raw"].items()}
        chat = {name: round(mean(loss), 4) for name, loss in results["retention"].items()}
        print(f"{name}: repeated trigrams {repeat}; retention CE {chat}", flush=True)


if __name__ == "__main__":
    main()
