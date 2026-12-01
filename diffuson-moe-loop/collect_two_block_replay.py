"""Mine unique recovery examples from both blocks of free-running denoising."""

import argparse
import json
from pathlib import Path

import torch

from assess_generation import generate, load_routes
from assess_weight_edit import write_json
from chat_data import load_windows
from train_all_counts import save
from train_preloop import preloop_examples, yield_requested


def examples_from_rollout(clean, answer, order, block, mask_id):
    first, second = answer[:block], answer[block:]
    first_states = []
    second_states = []
    if len(first) == block:
        first_states = preloop_examples(clean[:3 * block], first, order[:block], mask_id)
    if len(second) == block:
        second_states = preloop_examples(clean, second, [position - block for position in order[block:]],
                                         mask_id, generated_history=first)
    return first_states, second_states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "initial", "raw-train", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--passages", type=int, default=4096)
    parser.add_argument("--states-per-block", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.passages, args.states_per_block, args.batch_size) < 1:
        parser.error("Collection counts must be positive.")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    manifest = args.out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Existing replay collection settings differ from the requested settings")
    write_json(manifest, settings)
    final = args.out / "replay.pt"
    if final.exists():
        return 0

    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.initial, device)
    block = config.block_size
    windows = load_windows(args.raw_train, 4 * block,
                           lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    rng = torch.Generator().manual_seed(args.seed)
    scanned, pools = 0, [[], []]
    resume = args.out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        scanned, pools = state["scanned"], state["pools"]
        rng.set_state(state["rng"])
        print(f"Resumed collection at {scanned} passages.", flush=True)
    seen = [{(tuple(row[0]), row[2]) for row in pool} for pool in pools]

    while scanned < args.passages and min(map(len, pools)) < args.states_per_block:
        if yield_requested():
            save(resume, {"scanned": scanned, "pools": pools, "rng": rng.get_state()})
            return 75
        count = min(args.batch_size, args.passages - scanned)
        real = windows.batch(count, rng).tolist()
        reveals = []
        answers = generate(qwen, head, routes["mixed"], [x[:2 * block] for x in real],
                           config, eos, 2 * block, device, reveal_order=reveals)
        for clean, (answer, _), order in zip(real, answers, reveals):
            for depth, candidates in enumerate(examples_from_rollout(
                    clean, answer, order, block, config.mask_id)):
                for row in candidates:
                    fingerprint = tuple(row[0]), row[2]
                    if len(pools[depth]) < args.states_per_block and fingerprint not in seen[depth]:
                        seen[depth].add(fingerprint)
                        pools[depth].append(row)
        scanned += count
        if scanned % (args.batch_size * 8) == 0:
            save(resume, {"scanned": scanned, "pools": pools, "rng": rng.get_state()})
            print(f"{scanned} rollouts: replay states by block {list(map(len, pools))}", flush=True)
    if min(map(len, pools)) < args.batch_size:
        raise RuntimeError("One block produced too few real-label replay states")
    columns = ("noisy", "real", "query", "target", "repeat")
    payload = [{column: torch.tensor(values) for column, values in zip(columns, zip(*pool))}
               for pool in pools]
    sizes = list(map(len, pools))
    save(final, {"blocks": payload})
    write_json(args.out / "summary.json", {"scanned": scanned, "states_per_block": sizes})
    print(f"Saved {sizes[0]} first-block and {sizes[1]} second-block states from {scanned} rollouts.",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
