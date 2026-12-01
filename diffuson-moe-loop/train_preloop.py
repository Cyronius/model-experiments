"""Train a mixed chunk to recover from sampled pre-loop states with real labels."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from assess_feedback import trigrams
from assess_generation import generate, load_routes, raw_passages
from assess_loop_cut import chat_outputs, fresh_passages, raw_blocks, report
from assess_weight_edit import retention, write_json
from chat_data import load_windows
from pilot import denoising_batch
from qwen_init import DenseReference, read_qwen
from train_all_counts import save
from train_bank import ChunkBank


def preloop_examples(clean, generated, order, mask_id, *, generated_history=None):
    """Find the early repeat and the third occurrence of the first looping trigram."""
    block = len(generated)
    truth = clean[-block:]
    by_trigram = defaultdict(list)
    times = {position: step for step, position in enumerate(order)}
    for i, trigram in enumerate(trigrams(generated)):
        by_trigram[trigram].append(max(times[i], times[i + 1], times[i + 2]))
    history_counts = Counter(trigrams(generated_history[-block:])) if generated_history else {}
    real_counts = Counter(trigrams(clean[-2 * block:] if generated_history else truth))
    loops = []
    for trigram, reveals in by_trigram.items():
        prior = history_counts.get(trigram, 0)
        third = max(0, 2 - prior)
        second = max(0, 1 - prior)
        if len(reveals) > third and real_counts[trigram] < 3:
            reveals.sort()
            loops.append((reveals[third], reveals[second]))
    if not loops:
        return []
    third, second = min(loops)

    examples = []
    for step in sorted({second, third}):
        query = order[step]
        repeat, target = generated[query], truth[query]
        if repeat == target or target == mask_id:
            continue
        kept = set(order[:step])
        noisy_window = [token if pos in kept else mask_id for pos, token in enumerate(generated)]
        real_window = [token if pos in kept else mask_id for pos, token in enumerate(truth)]
        noisy_history = clean[:-block] if generated_history is None else clean[:-2 * block] + generated_history
        examples.append((noisy_history + noisy_window, clean[:-block] + real_window,
                         query, target, repeat))
    return examples


def yield_requested():
    path = os.environ.get("ARBITER_YIELD_FILE")
    return path is not None and Path(path).exists()


def load_raw_windows(path, config, tokenizer):
    return load_windows(path, 3 * config.block_size,
                        lambda text: tokenizer.encode(text, add_special_tokens=False).ids)


def collect(args):
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.initial, device)
    windows = load_raw_windows(args.raw_train, config, tokenizer)
    block = config.block_size
    rng = torch.Generator().manual_seed(20261201)
    state_path = args.out / "collect-resume.pt"
    buffer_path = args.out / "replay.pt"
    if buffer_path.exists():
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    scanned, supported, samples = 0, 0, []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        scanned, supported, samples = state["scanned"], state["supported"], state["samples"]
        rng.set_state(state["rng"])
        print(f"Resumed replay collection at {scanned} passages.", flush=True)
    while scanned < args.passages:
        n = min(args.batch_size, args.passages - scanned)
        real = windows.batch(n, rng).tolist()
        reveals = []
        outputs = generate(qwen, head, routes["mixed"], [x[:2 * block] for x in real],
                           config, eos, block, device, reveal_order=reveals)
        for clean, (answer, ended), order in zip(real, outputs, reveals):
            if ended or len(answer) != block:
                continue
            found = preloop_examples(clean, answer, order, config.mask_id)
            supported += bool(found)
            samples.extend(found)
        scanned += n
        if scanned % (8 * args.batch_size) == 0 or scanned == args.passages or yield_requested():
            save(state_path, {"scanned": scanned, "supported": supported, "samples": samples,
                              "rng": rng.get_state()})
            print(f"Replay collection: {scanned}/{args.passages} training passages, "
                  f"{len(samples)} states from {supported} passages.", flush=True)
            if yield_requested() and scanned < args.passages:
                return 75
    if len(samples) < args.batch_size:
        raise RuntimeError("Replay collection did not produce enough real-labeled states.")
    noisy, real, query, target, repeat = zip(*samples)
    save(buffer_path, {name: torch.tensor(values) for name, values in (
        ("noisy", noisy), ("real", real), ("query", query), ("target", target), ("repeat", repeat),
    )})
    return 0


def query_loss(model, replay, indices, use_preloop, device, *, unlikelihood_only=False):
    contexts = replay["noisy" if use_preloop else "real"][indices].to(device)
    query, target, repeat = (replay[key][indices].to(device)
                             for key in ("query", "target", "repeat"))
    hidden, _ = model(contexts, model.config.block_size, 0, 1)
    logits = model.logits(hidden[torch.arange(len(indices), device=device), query])
    ce = logits.new_zeros(()) if unlikelihood_only else F.cross_entropy(logits, target)
    if not use_preloop:
        return ce, logits.new_zeros(())
    repeat_scores = logits.gather(1, repeat[:, None])[:, 0]
    excluded = torch.stack((repeat, torch.full_like(repeat, model.config.mask_id)), dim=1)
    other_scores = logits.scatter(1, excluded, -torch.inf).logsumexp(dim=1)
    return ce, F.softplus(repeat_scores - other_scores).mean()


def train(args):
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    for key, default in (("start_step", 0), ("stream_seed", 0), ("previous_state", None)):
        if settings[key] == default:
            del settings[key]
    manifest = args.out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Saved training settings differ from the requested settings")
    write_json(manifest, settings)
    if (args.out / "chunk.pt").exists():
        return 0
    _, config, tokenizer = read_qwen(args.checkpoint)
    raw = load_raw_windows(args.raw_train, config, tokenizer)
    chat = load_windows(args.chat_train, 3 * config.block_size,
                        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
                        sources=["chat", "code"], balance=True)
    model = ChunkBank(DenseReference(args.checkpoint, device, torch.float32), "middle", copies=1).eval()
    model.experts[0].load_state_dict(torch.load(args.initial, map_location="cpu", weights_only=True))
    replay = torch.load(args.replay, map_location="cpu", weights_only=True)
    pools = replay.get("blocks", [replay])
    params = tuple(model.experts[0].parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=device.type == "cuda")
    main_rng = torch.Generator().manual_seed(20261202 + args.stream_seed)
    replay_rng = torch.Generator().manual_seed(20261203 + args.stream_seed)
    step = args.start_step
    resume = args.out / "resume.pt"
    resume_from = resume if resume.exists() else args.previous_state
    if resume_from is not None:
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        if resume_from != resume and state["step"] != args.start_step:
            raise ValueError("Previous optimizer checkpoint has the wrong step count")
        model.experts[0].load_state_dict(state["chunk"])
        optimizer.load_state_dict(state["optimizer"])
        main_rng.set_state(state["main_rng"])
        replay_rng.set_state(state["replay_rng"])
        step = state["step"]
        print(f"Resumed {args.mode} at update {step}.", flush=True)

    def checkpoint():
        save(resume, {"chunk": model.experts[0].state_dict(), "optimizer": optimizer.state_dict(),
                      "main_rng": main_rng.get_state(), "replay_rng": replay_rng.get_state(),
                      "step": step})

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    progress = []
    while step < args.updates:
        remaining = step % config.block_size + 1
        # Rotate the chat batches so every mask count receives the same chat proportion.
        source = chat if (step + step // config.block_size) % 4 == 0 else raw
        real = source.batch(args.batch_size, main_rng)
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            base_loss, _, _ = denoising_batch(model, real, remaining, 0, 1, main_rng, device)
        base_loss.backward()
        query_values = None
        if step % 2 == 1:
            block_index = (step // 2) % len(pools)
            pool = pools[block_index]
            indices = torch.randint(len(pool["target"]), (args.batch_size,), generator=replay_rng)
            use_preloop = args.mode == "preloop"
            with autocast():
                ce, ul = query_loss(model, pool, indices, use_preloop and block_index == 0, device)
                # After a generated first block the true second-block continuation may differ.
                # Learn its CE on real history and apply only the loop penalty on generated history.
                if use_preloop and block_index > 0:
                    _, ul = query_loss(model, pool, indices, True, device, unlikelihood_only=True)
                auxiliary = 0.25 * (ce + 0.5 * ul)
            auxiliary.backward()
            query_values = (ce.item(), ul.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        progress.append((base_loss.item(), query_values))
        if step % 64 == 0 or step == args.updates:
            standard_losses, _ = zip(*progress)
            auxiliary_losses = [query for _, query in progress if query is not None]
            detail = ""
            if auxiliary_losses:
                ce_values, ul_values = zip(*auxiliary_losses)
                detail = f"; query CE {mean(ce_values):.3f}, unlikelihood {mean(ul_values):.3f}"
            print(f"{args.mode} update {step}/{args.updates}: "
                  f"ordinary CE {mean(standard_losses):.3f}{detail}", flush=True)
            progress.clear()
        if step < args.updates and (step % 256 == 0 or yield_requested()):
            checkpoint()
            if yield_requested():
                print(f"{args.mode} yielded at update {step}.", flush=True)
                return 75
    checkpoint()
    save(args.out / "chunk.pt", model.experts[0].state_dict())
    return 0


def assess(args):
    device = torch.device(args.device)
    _, _, tokenizer = read_qwen(args.checkpoint)
    old = {doc for _, _, doc, _ in raw_passages(tokenizer, args.public, args.private)}
    old.update(doc for _, _, doc, _ in fresh_passages(tokenizer, args.public, args.private))
    samples = list(raw_passages(tokenizer, args.public, args.private, seed=592733, exclude=old,
                                public_count=8, private_count=4))
    if len({doc for _, _, doc, _ in samples}) != len(samples):
        raise ValueError("The assessment requires distinct test documents.")
    groups = defaultdict(list)
    for cohort, name, _, ids in samples:
        groups[cohort].append((name, ids))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"New held-out documents: {len(samples)}", flush=True)
    for name, path in (("initial", args.initial), ("clean", args.clean), ("preloop", args.preloop)):
        dest = args.out / f"{name}.json"
        if dest.exists():
            continue
        if yield_requested():
            return 75
        qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, path, device)
        layers = routes["mixed"]
        with torch.inference_mode():
            result = {
                "raw": raw_blocks(qwen, head, layers, config, tokenizer, eos, device, groups),
                "retention": retention(qwen, head, layers, config, tokenizer, args.chat_test,
                                       device, windows_per_band=32),
                "chat": chat_outputs(qwen, head, layers, config, tokenizer, eos, device),
            }
        write_json(dest, result)
        report(name, result, config.block_size)
        del qwen, head, layers, routes
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector, trainer, scorer = (commands.add_parser(name) for name in ("collect", "train", "assess"))
    for command in (collector, trainer, scorer):
        for name in ("checkpoint", "initial", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--device", default="cuda")
    for command in (collector, trainer):
        command.add_argument("--raw-train", type=Path, required=True)
    collector.add_argument("--passages", type=int, default=1536)
    collector.add_argument("--batch-size", type=int, default=24)
    trainer.add_argument("--chat-train", type=Path, required=True)
    trainer.add_argument("--replay", type=Path, required=True)
    trainer.add_argument("--mode", choices=("clean", "preloop"), required=True)
    trainer.add_argument("--updates", type=int, default=1024)
    trainer.add_argument("--start-step", type=int, default=0)
    trainer.add_argument("--stream-seed", type=int, default=0)
    trainer.add_argument("--previous-state", type=Path)
    trainer.add_argument("--batch-size", type=int, default=4)
    trainer.add_argument("--lr", type=float, default=5e-6)
    for name in ("public", "private", "chat-test", "clean", "preloop"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and not 0 <= args.start_step < args.updates:
        parser.error("The start step must be below the requested update count.")
    torch.set_num_threads(4)
    return {"collect": collect, "train": train, "assess": assess}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
