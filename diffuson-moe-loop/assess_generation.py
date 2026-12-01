"""Compare dense Qwen and a fixed middle chunk on paired continuations."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

import torch

from chat_data import render
from qwen_init import DenseReference, read_qwen
from train_bank import ChunkBank


CHAT_PROMPTS = {
    "arithmetic": (
        "Lily runs 12 kilometers per hour for 4 hours and then 6 kilometers per hour "
        "for the next 6 hours. How far does she run in total? Show the calculation."
    ),
    "explanation": "Explain why the daytime sky looks blue in exactly two sentences.",
    "format": "Return a JSON object with exactly two keys, city and country, for Paris, France.",
    "rewrite": "Rewrite this as one polite sentence: I need the draft by noon or we miss the review.",
    "code": "Write a Python function named is_even that takes an integer. Return only the code.",
    "instructions": "Name three planets other than Earth. Use one comma-separated line and no other text.",
}


def examples(tokenizer, public, private):
    for name, question in CHAT_PROMPTS.items():
        prompt, _ = render([
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": ""},
        ])
        yield "chat", name, tokenizer.encode(prompt, add_special_tokens=False).ids
    for cohort, name, ids in raw_examples(tokenizer, public, private):
        yield cohort, name, ids[:64]


def raw_examples(tokenizer, public, private, *, split="test", public_count=2):
    for cohort, name, _, ids in raw_passages(
            tokenizer, public, private, split=split, public_count=public_count):
        yield cohort, name, ids


def raw_passages(tokenizer, public, private, *, split="test", public_count=2, private_count=1,
                 seed=2026, exclude=()):
    rng = random.Random(seed)
    for cohort, root, limit in (("public", public, public_count), ("private", private, private_count)):
        if root is None:
            continue
        for path in sorted(root.glob(f"*/{split}.txt")):
            docs = [doc for doc in path.read_text().split("\n\n") if len(doc) > 300]
            rng.shuffle(docs)
            selected = 0
            for doc in docs:
                document = hashlib.sha256(doc.encode()).hexdigest()
                if document in exclude:
                    continue
                ids = tokenizer.encode(doc[:4096], add_special_tokens=False).ids
                if len(ids) >= 128:
                    start = rng.randrange(len(ids) - 128 + 1)
                    yield cohort, f"{path.parent.name}-{selected + 1}", document, ids[start:start + 128]
                    selected += 1
                    if selected == limit:
                        break
            if selected != limit:
                raise ValueError(f"Too few long held-out passages in {cohort} source")


@torch.inference_mode()
def generate(qwen, head, layers, ids, config, eos, max_new, device, *, reveal_order=None):
    x = torch.tensor(ids, device=device)
    start = x.shape[1]
    finished = torch.zeros(x.shape[0], device=device, dtype=torch.bool)
    block = config.block_size
    revealed = []
    while x.shape[1] - start < max_new:
        if bool(finished.all()):
            break
        size = min(block - x.shape[1] % block, max_new - (x.shape[1] - start))
        new = torch.full((x.shape[0], size), config.mask_id, device=device)
        x = torch.cat((x, new), dim=1)
        positions = torch.arange(x.shape[1], device=device)[None, :]
        blocks = positions[0] // block
        attention = (blocks[:, None] >= blocks[None, :])[None, None]
        rows = torch.arange(x.shape[0], device=device)
        for _ in range(size):
            masked = x[:, -size:] == config.mask_id
            hidden = qwen.embed_tokens(x)
            rotary = qwen.rotary_emb(hidden, positions)
            for layer in layers:
                hidden = layer(hidden, attention_mask=attention, position_embeddings=rotary,
                               position_ids=positions, past_key_values=None, use_cache=False)
            logits = head(qwen.norm(hidden[:, -size:][masked])).float()
            logits[:, config.mask_id] = -torch.inf
            confidence, guess = logits.softmax(-1).max(-1)
            confidence = confidence.reshape(x.shape[0], -1)
            choice = confidence.argmax(-1)
            positions_in_block = masked.nonzero()[:, 1].reshape(x.shape[0], -1)
            chosen_positions = x.shape[1] - size + positions_in_block[rows, choice]
            x[rows, chosen_positions] = guess.reshape(x.shape[0], -1)[rows, choice]
            if reveal_order is not None:
                revealed.append(chosen_positions - start)
        for stop in eos:
            finished |= (x[:, -size:] == stop).any(dim=1)
    generated = []
    for row in x[:, start:].tolist():
        end = next((i for i, token in enumerate(row) if token in eos), len(row))
        generated.append((row[:end], end < len(row)))
    if reveal_order is not None and revealed:
        reveal_order.extend(torch.stack(revealed, dim=1).tolist())
    return generated


def repeats(ids):
    grams = list(zip(ids, ids[1:], ids[2:]))
    return (len(grams) - len(set(grams))) / max(1, len(grams))


def load_routes(checkpoint, chunk, device):
    _, config, tokenizer = read_qwen(checkpoint)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    bank = ChunkBank(DenseReference(checkpoint, device, dtype), "middle", copies=1).eval()
    bank.experts[0].load_state_dict(torch.load(chunk, map_location="cpu", weights_only=True))
    qwen = bank.reference.model.model
    head = bank.reference.model.lm_head
    routes = {
        "dense": tuple(qwen.layers),
        "mixed": (*qwen.layers[:bank.start], *bank.experts[0], *qwen.layers[bank.stop:]),
    }
    eos = {tokenizer.token_to_id(token) for token in ("<|im_end|>", "<|endoftext|>")} - {None}
    return qwen, head, routes, config, tokenizer, eos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "chunk", "public", "private", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    qwen, head, routes, config, tokenizer, eos = load_routes(args.checkpoint, args.chunk, device)
    groups = defaultdict(list)
    args.out.mkdir(parents=True, exist_ok=True)
    for cohort, name, ids in examples(tokenizer, args.public, args.private):
        groups[cohort, len(ids)].append((name, ids))
    yield_file = os.environ.get("ARBITER_YIELD_FILE")
    for (cohort, length), items in groups.items():
        out = args.out / f"{cohort}-{length}.json"
        if out.exists():
            continue
        if yield_file and Path(yield_file).exists():
            raise SystemExit(75)
        rows = {
            name: {"name": name, "prompt": tokenizer.decode(ids, skip_special_tokens=False)}
            for name, ids in items
        }
        for label, layers in routes.items():
            generations = generate(qwen, head, layers, [ids for _, ids in items], config,
                                   eos, args.max_new, device)
            for (name, _), (ids, ended) in zip(items, generations):
                rows[name][label] = {
                    "text": tokenizer.decode(ids, skip_special_tokens=False),
                    "tokens": len(ids),
                    "eos": ended,
                    "repeated_trigram_share": repeats(ids),
                }
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(list(rows.values()), indent=2) + "\n")
        temporary.replace(out)
        print(f"{cohort}: {len(items)} pairs at prompt length {length}", flush=True)


if __name__ == "__main__":
    main()
