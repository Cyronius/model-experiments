"""Rank direct MLP column edits by their measured effect on the repeat-triggering logit."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from assess_generation import load_routes, raw_examples
from assess_weight_edit import (
    channel_statistics,
    evaluate,
    localization_inputs,
    matched_controls,
    model_inputs,
    scaled_columns,
    write_json,
)
from eval_paired import forward_layers
from train_bank import BANKS


def selected_logits(qwen, hidden, layers, inputs, rows, positions, vectors):
    hidden = forward_layers(hidden, layers, inputs)
    selected = qwen.norm(hidden[rows, positions]).float()
    return (selected * vectors).sum(dim=-1)


def rank_columns(qwen, head, layers, config, tokenizer, eos, device, projections, args,
                 width, scale, yield_file):
    train = [ids for _, _, ids in raw_examples(tokenizer, args.public, None,
                                              split="valid", public_count=5)]
    loop, real, queries, outcomes, used = localization_inputs(
        qwen, head, layers, config, eos, device, train)
    stats = channel_statistics(qwen, layers, config, device, projections, loop, real, queries)
    shortlists = {layer: np.argsort(score)[::-1][:args.shortlist].tolist()
                  for layer, (score, _, _) in stats.items()}
    onset = [i for i, (_, _, is_onset) in enumerate(outcomes) if is_onset]
    # Both contexts use the original prefix, the same mask, and the same query position.
    contexts = [loop[i] for i in onset] + [real[i] for i in onset]
    tokens = torch.tensor(contexts, device=device)
    positions = torch.tensor([queries[i] for i in onset] * 2, device=device)
    target_ids = torch.tensor([outcomes[i][0] for i in onset] + [outcomes[i][1] for i in onset],
                              device=device)
    rows = torch.arange(len(contexts), device=device)
    # Accumulate the selected vocabulary logits in FP32 to resolve small changes.
    vectors = head.weight.index_select(0, target_ids).float()
    initial, inputs = model_inputs(qwen, tokens, config.block_size)
    baseline = selected_logits(qwen, initial, layers, inputs, rows, positions, vectors)
    print(f"Discovery: {used}/{len(train)} public validation passages, "
          f"{len(onset)} onset states, {args.shortlist} candidates per layer", flush=True)

    chosen = {}
    for layer, columns in shortlists.items():
        path = args.out / f"layer-{layer}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["shortlist"] != columns:
                raise ValueError("Saved column shortlist disagrees with the replay")
            chosen[layer] = saved["selected"]
            continue
        if yield_file and Path(yield_file).exists():
            raise SystemExit(75)
        prefix = forward_layers(initial, layers[:layer], inputs)
        suffix = layers[layer:]
        # Calibrate against the same cached layer boundary as the edited forward passes.
        unedited = selected_logits(qwen, prefix, suffix, inputs, rows, positions, vectors)
        trial_logits = []
        for column in columns:
            with scaled_columns(projections, {layer: [column]}, scale):
                trial_logits.append(selected_logits(
                    qwen, prefix, suffix, inputs, rows, positions, vectors))
        delta = unedited - torch.stack(trial_logits)
        repeat_drop, clean_drop = delta.reshape(len(columns), 2, -1).mean(-1).T.tolist()
        ranked = sorted(zip(columns, repeat_drop, clean_drop), key=lambda row: -row[1])
        chosen[layer] = [column for column, _, _ in ranked[:width]]
        write_json(path, {
            "shortlist": columns,
            "selected": chosen[layer],
            "ranked": [{"column": column, "repeat_logit_drop": repeat, "real_logit_drop": clean}
                       for column, repeat, clean in ranked],
        })
        print(f"Layer {layer}: {sum(drop > 0 for drop in repeat_drop)}/{len(columns)} lowered "
              f"the repeat logit; selected mean single-column drop "
              f"{mean(repeat for _, repeat, _ in ranked[:width]):+.4f}", flush=True)

    with scaled_columns(projections, chosen, scale):
        edited = selected_logits(qwen, initial, layers, inputs, rows, positions, vectors)
    repeat_drop, real_drop = (baseline - edited).reshape(2, -1).mean(1).tolist()
    print(f"Joint validation edit: repeat logit drop {repeat_drop:+.4f}, "
          f"real-token logit drop {real_drop:+.4f}", flush=True)
    return chosen, matched_controls(stats, chosen, exclude=shortlists), repeat_drop, real_drop


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "chunk", "public", "private", "chat", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shortlist", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prior = json.loads((args.previous / "columns.json").read_text())
    width, scale = prior["width"], prior["scale"]
    if args.shortlist < width:
        parser.error("The shortlist must contain at least the previous edit's number of columns.")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.chunk, device)
    layers = routes["mixed"]
    start, end = BANKS["middle"]
    projections = {layer: layers[layer].mlp.down_proj for layer in range(start, end)}
    if any(args.shortlist + width + 24 > projection.weight.shape[1]
           for projection in projections.values()):
        parser.error("Shortlist too large to construct matched random controls.")
    args.out.mkdir(parents=True, exist_ok=True)
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    manifest = args.out / "columns.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (saved["width"], saved["scale"], saved["shortlist"]) != (width, scale, args.shortlist):
            raise ValueError("Saved edit settings disagree with the requested settings")
        edits = saved["plans"]
    else:
        chosen, controls, repeat_drop, real_drop = rank_columns(
            qwen, head, layers, config, tokenizer, eos, device, projections, args,
            width, scale, yield_file)
        edits = {"baseline": {}, "previous": prior["plans"]["targeted"], "causal": chosen, **controls}
        write_json(manifest, {
            "width": width, "scale": scale, "shortlist": args.shortlist, "plans": edits,
            "joint_repeat_logit_drop": repeat_drop, "joint_real_logit_drop": real_drop,
        })
    groups = defaultdict(list)
    for cohort, name, ids in raw_examples(tokenizer, args.public, args.private):
        groups[cohort].append((name, ids))
    for name, columns in edits.items():
        path = args.out / f"{name}.json"
        if path.exists():
            continue
        if yield_file and Path(yield_file).exists():
            raise SystemExit(75)
        with scaled_columns(projections, columns, scale):
            results = evaluate(qwen, head, layers, config, tokenizer, eos, device, groups, args.chat)
        write_json(path, results)
        raw = {cohort: round(mean(row["repeat_share"] for row in rows), 4)
               for cohort, rows in results["raw"].items()}
        retained = {source: round(mean(loss), 4) for source, loss in results["retention"].items()}
        print(f"{name}: repeat {raw}; retention CE {retained}", flush=True)


if __name__ == "__main__":
    main()
