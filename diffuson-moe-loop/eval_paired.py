"""Score every middle-bank chunk on every mask band, on identical windows and masks.

Each chunk (the dense original, the eight band experts, and any all-counts snapshots) reads the
same corrupted windows, so routes can be compared window by window. Per-window losses are kept
in the output file; a rerun with more chunks only computes the missing ones. `--report` prints
the comparison: routes are chosen on the validation windows and judged on the test windows,
with a bootstrap that resamples both.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chat_data import load_windows
from pilot import corrupt
from qwen_init import DenseReference, read_qwen
from train_bank import ChunkBank


def chunk_files(opts):
    files = {} if opts.bank_run is None else {
        f"band expert {i}": opts.bank_run / f"expert-{i}.pt" for i in range(8)}
    for chunk in opts.chunks:
        name, _, path = chunk.rpartition("=")  # "name=path", or a bare chunk-<updates>.pt path
        if path.startswith("layers:"):  # untrained: these dense layers stand in for the chunk
            files[name] = [int(index) for index in path[7:].split(",")]
        else:
            path = Path(path)
            files[name or path.stem.replace("chunk-", "all-counts chunk, ") + " updates"] = path
    return files


def masked_windows(opts, config, encode, split):
    """Replay the window and mask draws used by the paired loss files."""
    size = config.block_size
    per_count = opts.windows_per_band // 4
    windows = load_windows(getattr(opts, split), opts.prefix_size + size, encode, opts.sources)
    rng = torch.Generator().manual_seed(opts.seed + 11 + (split == "test"))
    for remaining in range(1, size + 1):
        clean = windows.batch(per_count, rng)
        tokens, masked = corrupt(clean, size, remaining, config.mask_id, rng)
        yield remaining, tokens, masked, clean[:, -size:][masked]


def forward_layers(hidden, layers, layer_args):
    for layer in layers:
        hidden = layer(hidden, **layer_args)
    return hidden


def pre_bank_stem(model, tokens):
    qwen = model.reference.model.model
    positions = torch.arange(tokens.size(1), device=tokens.device)[None, :]
    blocks = positions[0] // model.config.block_size
    hidden = qwen.embed_tokens(tokens)
    layer_args = {
        "attention_mask": (blocks[:, None] >= blocks[None, :])[None, None],
        "position_embeddings": qwen.rotary_emb(hidden, positions),
        "position_ids": positions,
        "past_key_values": None,
        "use_cache": False,
    }
    return forward_layers(hidden, qwen.layers[:model.start], layer_args), layer_args


@torch.no_grad()
def measure(opts, done):
    _, config, tokenizer = read_qwen(opts.qwen_init)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    files = {} if opts.dense_only else {
        name: path for name, path in chunk_files(opts).items()
        if any(name not in done.get(split, {}) for split in ("valid", "test"))}
    need_dense = any("dense" not in done.get(split, {}) for split in ("valid", "test"))
    if not files and not need_dense:
        return done
    model = ChunkBank(DenseReference(opts.qwen_init, opts.device, torch.float32), "middle",
                      copies=1).eval()
    qwen = model.reference.model.model
    chunks = {}
    for name, source in files.items():
        if isinstance(source, list):
            chunks[name] = [qwen.layers[index] for index in source]
            continue
        # A saved chunk may be shallower than the eight layers it replaces.
        state = torch.load(source, map_location="cpu", weights_only=True)
        depth = 1 + max(int(key.split(".")[0]) for key in state)
        layers = deepcopy(qwen.layers[model.start:model.start + depth])
        layers.load_state_dict(state)
        chunks[name] = layers.to(opts.device).eval()
    if need_dense:
        chunks["dense"] = qwen.layers[model.start:model.stop]
    size = config.block_size
    for split in ("valid", "test"):
        losses = {name: [[] for _ in range(8)] for name in chunks}
        for remaining, tokens, masked, target in masked_windows(opts, config, encode, split):
            band = (remaining - 1) // 4
            tokens, masked, target = (tensor.to(opts.device) for tensor in (tokens, masked, target))
            with torch.autocast(torch.device(opts.device).type, dtype=torch.bfloat16,
                                enabled=opts.bf16):
                stem, layer_args = pre_bank_stem(model, tokens)
                for name, layers in chunks.items():
                    hidden = forward_layers(stem, layers, layer_args)
                    hidden = forward_layers(hidden, qwen.layers[model.stop:], layer_args)
                    logits = model.logits(qwen.norm(hidden)[:, -size:][masked])
                    loss = F.cross_entropy(logits, target, reduction="none")
                    losses[name][band] += loss.view(-1, remaining).mean(1).tolist()
            if remaining % 4 == 0:
                print(f"{split}: band {band} done", flush=True)
        done.setdefault(split, {}).update(losses)
    return done


def report_routes(test, resamples, seed):
    """Without the band experts nothing is picked on validation: each route against dense."""
    rng = np.random.default_rng(seed)
    count = test["dense"].shape[1]
    picks = rng.integers(count, size=(resamples, 8, count))
    draws = {k: np.take_along_axis(a[None], picks, 2).mean((1, 2)) for k, a in test.items()}
    print(f"Test windows per band: {count}; {resamples} bootstrap resamples.\n")
    print(f"{'route':50s} mean CE   95% interval     by band (few masks -> many)")
    for k, a in test.items():
        low, high = np.percentile(draws[k], [2.5, 97.5])
        print(f"{k:50s} {a.mean():.3f}   {low:.3f} to {high:.3f}   "
              + " ".join(f"{x:.2f}" for x in a.mean(1)))
    print("\nPaired differences on test (route minus dense; negative favors the route):")
    for k, a in test.items():
        if k != "dense":
            low, high = np.percentile(draws[k] - draws["dense"], [2.5, 97.5])
            print(f"  {k}: {a.mean() - test['dense'].mean():+.3f}  ({low:+.3f} to {high:+.3f})")


def report(done, resamples, seed):
    valid = {k: np.array(v) for k, v in done["valid"].items()}  # route -> [band, window]
    test = {k: np.array(v) for k, v in done["test"].items()}
    experts = [f"band expert {i}" for i in range(8)]
    if experts[0] not in test:
        return report_routes(test, resamples, seed)
    extras = [k for k in test if k not in experts]
    bands = np.arange(8)

    def routes(v, t):
        """Pick routes from validation means `v`, return each route's per-band test mean from `t`."""
        ve = np.stack([v[e] for e in experts])  # [expert, band]
        te = np.stack([t[e] for e in experts])
        fixed = ve.mean(1).argmin()
        lookup = ve.argmin(0)
        out = {
            "band schedule (expert i on band i)": te[bands, bands],
            "schedule shifted by one band": te[(bands + 1) % 8, bands],
            "one expert for all bands, picked on validation": te[fixed],
            "best expert per band, picked on validation": te[lookup, bands],
        }
        out.update({k: t[k] for k in extras})
        return out, int(fixed), lookup.tolist()

    means = lambda d: {k: a.mean(1) for k, a in d.items()}
    point, fixed, lookup = routes(means(valid), means(test))
    rng = np.random.default_rng(seed)
    n_valid, n_test = valid["dense"].shape[1], test["dense"].shape[1]
    draws = {k: [] for k in point}
    for _ in range(resamples):
        iv = rng.integers(n_valid, size=(8, n_valid))
        it = rng.integers(n_test, size=(8, n_test))
        boot, _, _ = routes({k: np.take_along_axis(a, iv, 1).mean(1) for k, a in valid.items()},
                            {k: np.take_along_axis(a, it, 1).mean(1) for k, a in test.items()})
        for k, a in boot.items():
            draws[k].append(a.mean())
    draws = {k: np.array(a) for k, a in draws.items()}

    print(f"Test windows per band: {n_test}; validation windows per band: {n_valid}; "
          f"{resamples} bootstrap resamples of both.")
    print(f"Picked on validation: one expert = {fixed}; per-band = {lookup}\n")
    print(f"{'route':50s} mean CE   95% interval     by band (few masks -> many)")
    for k, a in point.items():
        low, high = np.percentile(draws[k], [2.5, 97.5])
        print(f"{k:50s} {a.mean():.3f}   {low:.3f} to {high:.3f}   " + " ".join(f"{x:.2f}" for x in a))
    print("\nOwn-band rank of each band expert on test (1 = best of 8 on the band it trained on):")
    te = np.stack([test[e].mean(1) for e in experts])
    print("  " + " ".join(str(int((te[:, b] < te[b, b]).sum()) + 1) for b in range(8)))
    print("\nPaired differences on test (first minus second; negative favors the first):")
    names = list(point)
    pairs = [(names[0], names[2]), (names[3], names[2]), (names[0], names[1])]
    trained = [k for k in extras if k != "dense"]
    for k in trained:
        pairs += [(names[0], k), (names[2], k), (names[3], k)]
    pairs += [(a, b) for i, a in enumerate(trained) for b in trained[i + 1:]]
    for a, b in pairs:
        diff = draws[a] - draws[b]
        low, high = np.percentile(diff, [2.5, 97.5])
        print(f"  {a}  vs  {b}: {point[a].mean() - point[b].mean():+.3f}  ({low:+.3f} to {high:+.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true", help="Print the comparison only.")
    parser.add_argument("--dense-only", action="store_true",
                        help="Measure only the dense path, to check one device against another.")
    parser.add_argument("--qwen-init", type=Path)
    parser.add_argument("--bank-run", type=Path,
                        help="Run holding the eight band experts. Leave out to score only dense "
                             "and the chunks given with --chunks.")
    parser.add_argument("--chunks", nargs="*", default=[],
                        help="Other trained chunks, as name=path or a bare chunk-<updates>.pt.")
    parser.add_argument("--sources", nargs="*",
                        help="For chat window files: which sources to draw from. Default all.")
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--windows-per-band", type=int, default=256)
    parser.add_argument("--prefix-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=2000)
    opts = parser.parse_args()
    saved = json.loads(opts.out.read_text()) if opts.out.exists() else {}
    if not opts.report:
        if opts.windows_per_band % 4:
            parser.error("Windows per band must be a multiple of four, one share per mask count.")
        settings = {"windows_per_band": opts.windows_per_band, "prefix_size": opts.prefix_size,
                    "seed": opts.seed, "bf16": opts.bf16, "valid": str(opts.valid.resolve()),
                    "test": str(opts.test.resolve()), "sources": opts.sources}
        if saved and {"sources": None, **saved["settings"]} != settings:
            parser.error("The output file holds losses measured with different settings.")
        losses = measure(opts, saved.get("losses", {}))
        opts.out.write_text(json.dumps({"settings": settings, "losses": losses}) + "\n")
        saved = {"losses": losses}
    if not opts.dense_only:
        report(saved["losses"], opts.resamples, opts.seed)


if __name__ == "__main__":
    main()
