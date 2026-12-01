"""Test a ridge selector against saved paired losses without updating the checkpoint."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


MIXED = "mixed chunk, 14000 updates"
SPLITS = ("valid", "test")


def paired_files(directory):
    for path in sorted(directory.glob("paired-*.json")):
        if path.stem.startswith("paired-unseen-"):
            cohort = "unseen"
        elif path.stem.startswith("paired-retained-"):
            cohort = "retained"
        else:
            cohort = "personal"
        yield cohort, path


def extract(args):
    import torch
    from torch.nn import functional as F

    from eval_paired import forward_layers, masked_windows, pre_bank_stem
    from qwen_init import DenseReference, read_qwen
    from train_bank import ChunkBank

    torch.set_num_threads(4)
    _, config, tokenizer = read_qwen(args.checkpoint)
    device = torch.device(args.device)
    bank = ChunkBank(DenseReference(args.checkpoint, device, torch.float32), "middle", copies=1).eval()
    bank.experts[0].load_state_dict(torch.load(args.chunk, map_location="cpu", weights_only=True))
    qwen = bank.reference.model.model
    block = config.block_size
    args.features.mkdir(parents=True, exist_ok=True)
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    with torch.inference_mode():
        for index, (cohort, path) in enumerate(paired_files(args.paired_dir), 1):
            dest = args.features / (path.stem + ".npz")
            if dest.exists():
                continue
            if yield_file and Path(yield_file).exists():
                raise SystemExit(75)
            record = json.loads(path.read_text())
            opts = SimpleNamespace(**record["settings"])
            opts.valid, opts.test = Path(opts.valid), Path(opts.test)
            encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
            feature_arrays = {}
            worst_error = 0.0
            for split in SPLITS:
                pooled_rows = []
                paired = np.asarray(record["losses"][split][MIXED]).reshape(block, -1)
                for remaining, tokens, masked, target in masked_windows(opts, config, encode, split):
                    tokens = tokens.to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=opts.bf16):
                        stem, layer_args = pre_bank_stem(bank, tokens)
                        visible = tokens[:, -2 * block:] != config.mask_id
                        recent = stem[:, -2 * block:].float()
                        pooled = (recent * visible[..., None]).sum(1)
                        pooled /= visible.sum(1, keepdim=True).clamp_min(1)
                        pooled_rows.append(pooled.cpu().numpy())
                        if remaining in (1, 16, block):
                            hidden = forward_layers(stem, bank.experts[0], layer_args)
                            hidden = forward_layers(hidden, qwen.layers[bank.stop:], layer_args)
                            logits = bank.logits(qwen.norm(hidden)[:, -block:][masked.to(device)])
                            replay = F.cross_entropy(logits, target.to(device), reduction="none")
                            replay = replay.reshape(-1, remaining).mean(1).cpu().numpy()
                            gap = np.abs(replay - paired[remaining - 1])
                            if gap.mean() > 0.02 or gap.max() > 0.2:
                                raise ValueError(f"Paired loss replay diverged for set {index}, {split}")
                            worst_error = max(worst_error, float(gap.max()))
                feature_arrays[split] = np.stack(pooled_rows)
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp, **feature_arrays)
            temp.replace(dest)
            print(f"{cohort} set {index}: features saved, replay max gap {worst_error:.4f}", flush=True)


def observations(path, features, split, routes):
    record = json.loads(path.read_text())
    losses = record["losses"][split]
    with np.load(features / (path.stem + ".npz")) as feature_file:
        pooled = feature_file[split]
    windows = record["settings"]["windows_per_band"]
    if pooled.shape[:2] != (32, windows // 4):
        raise ValueError("Pooled feature counts disagree with the paired loss settings")
    mask_count = np.repeat(np.arange(pooled.shape[0]), pooled.shape[1])
    route_loss = np.stack([losses[route] for route in routes], axis=-1).reshape(len(mask_count), -1)
    if not np.isfinite(pooled).all() or not np.isfinite(route_loss).all():
        raise ValueError("Nonfinite features or losses")
    inputs = np.column_stack((pooled.reshape(len(mask_count), -1), np.eye(pooled.shape[0])[mask_count]))
    dense_loss = np.asarray(losses["dense"]).ravel()
    return inputs, route_loss, mask_count, dense_loss


def ridge_system(inputs, gains):
    center = inputs.mean(0)
    scale = inputs.std(0).clip(min=1e-6)
    standardized = (inputs - center) / scale
    intercept = gains.mean(0)
    cov = standardized.T @ standardized / len(standardized)
    cross = standardized.T @ (gains - intercept) / len(standardized)
    eigenvalues, axes = np.linalg.eigh(cov)
    return center, scale, intercept, eigenvalues, axes, axes.T @ cross


def predict(inputs, system, penalty):
    center, scale, intercept, eigenvalues, axes, projections = system
    weights = axes @ (projections / (eigenvalues + penalty)[:, None])
    return ((inputs - center) / scale) @ weights + intercept


def pick(gains, threshold):
    specialists = gains.argmax(axis=1)
    best_gain = gains[np.arange(len(gains)), specialists]
    return np.where(best_gain > threshold, specialists + 1, 0)


def selected_losses(losses, choices):
    return losses[np.arange(len(losses)), choices]


def bootstrap(gains, number_of_counts, rng):
    by_count = gains.reshape(number_of_counts, -1)
    count, n = by_count.shape
    picks = rng.integers(n, size=(2000, count, n))
    return np.take_along_axis(by_count[None, :, :], picks, axis=2).mean((1, 2))


def score(args):
    files = list(paired_files(args.paired_dir))
    first = json.loads(files[0][1].read_text())["losses"]["valid"]
    routes = [MIXED, *sorted(key for key in first if key.endswith(" expert"))]
    rng = np.random.default_rng(2026)
    inputs, losses, counts, fit, tune = [], [], [], [], []
    offset = 0
    for cohort, path in files:
        if cohort != "personal":
            continue
        x, loss, count, _ = observations(path, args.features, "valid", routes)
        permuted = rng.permutation(len(loss))
        cut = len(loss) * 3 // 4
        fit.extend(offset + permuted[:cut])
        tune.extend(offset + permuted[cut:])
        inputs.append(x)
        losses.append(loss)
        counts.append(count)
        offset += len(loss)
    x, loss, counts = np.concatenate(inputs), np.concatenate(losses), np.concatenate(counts)
    gains = loss[:, :1] - loss[:, 1:]
    number_of_counts = int(counts.max()) + 1
    fit_system = ridge_system(x[fit], gains[fit])
    candidates = []
    for penalty in (0.03, 0.3, 3.0, 30.0):
        predicted = predict(x[tune], fit_system, penalty)
        for threshold in (0.0, 0.02, 0.05, 0.1):
            choices = pick(predicted, threshold)
            validation_gain = np.mean(loss[tune, 0] - selected_losses(loss[tune], choices))
            candidates.append((validation_gain, penalty, threshold))
    valid_gain, penalty, threshold = max(candidates)
    system = ridge_system(x, gains)
    count_table = np.array([loss[counts == count].mean(0).argmin()
                            for count in range(number_of_counts)])
    print(f"Tuning gain {valid_gain:+.4f}, ridge penalty {penalty}, switch threshold {threshold}")
    print(f"Fit on {len(x)} private validation windows; evaluated on separate test splits.")

    by_cohort = {}
    details = {}
    for cohort, path in files:
        x, loss, count, dense = observations(path, args.features, "test", routes)
        choices = pick(predict(x, system, penalty), threshold)
        actual = loss[:, 0] - selected_losses(loss, choices)
        result = {
            "mixed": loss[:, 0].mean(),
            "dense": dense.mean(),
            "selector_gain": actual.mean(),
            "mask_count_gain": (loss[:, 0] - selected_losses(loss, count_table[count])).mean(),
            "oracle_gain": (loss[:, 0] - loss.min(1)).mean(),
            "switch_share": (choices != 0).mean(),
        }
        draws = bootstrap(actual, number_of_counts, rng)
        by_cohort.setdefault(cohort, []).append((result, draws))
        details[path.stem] = {
            **result,
            "selector_gain_95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "gain_by_mask_band": actual.reshape(8, -1).mean(1).tolist(),
            "switch_share_by_mask_band": (choices != 0).reshape(8, -1).mean(1).tolist(),
        }
    for cohort, rows in by_cohort.items():
        avg = {key: float(np.mean([result[key] for result, _ in rows])) for key in rows[0][0]}
        low, high = np.percentile(np.mean([draws for _, draws in rows], axis=0), [2.5, 97.5])
        print(f"{cohort} ({len(rows)} sources): mixed {avg['mixed']:.4f}, dense {avg['dense']:.4f}; "
              f"selector gain {avg['selector_gain']:+.4f} (95% {low:+.4f} to {high:+.4f}), "
              f"mask-count gain {avg['mask_count_gain']:+.4f}, oracle gain {avg['oracle_gain']:+.4f}, "
              f"switched {avg['switch_share']:.1%}")
    if args.out:
        args.out.write_text(json.dumps(details, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extractor, scorer = (commands.add_parser(command) for command in ("extract", "score"))
    for command in (extractor, scorer):
        command.add_argument("--paired-dir", type=Path, required=True)
        command.add_argument("--features", type=Path, required=True)
    extractor.add_argument("--checkpoint", type=Path, required=True)
    extractor.add_argument("--chunk", type=Path, required=True)
    extractor.add_argument("--device", default="cuda")
    scorer.add_argument("--out", type=Path)
    args = parser.parse_args()
    (extract if args.command == "extract" else score)(args)


if __name__ == "__main__":
    main()
