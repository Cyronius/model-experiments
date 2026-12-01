"""Chat-format training and test windows for the Qwen block-diffusion checkpoint.

The checkpoint was trained on chat-template conversations, with 32-token blocks counted from the
start of the sequence. Each window here is a whole conversation up to the end of one block that
lies fully inside the assistant's answer: the tokens before that block are the clean prefix, and
the block is what gets masked. Run this file to build the token files from the downloaded data.
"""

import argparse
import json
from pathlib import Path

import torch

BLOCK = 32
THINK = "<think>\n\n</think>\n\n"  # what Qwen3's template writes before an answer without reasoning


def render(messages):
    """Return (prompt, answer) for the conversation up to its first assistant message."""
    prompt = ""
    for message in messages:
        if message["role"] == "assistant":
            return prompt + "<|im_start|>assistant\n" + THINK, message["content"] + "<|im_end|>"
        prompt += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
    return None


class ChatWindows:
    """Samples windows whose final block lies inside an answer. Same interface as TextWindows."""

    def __init__(self, path, sources=None):
        saved = torch.load(path, weights_only=True)
        self.tokens, self.offsets = saved["tokens"].long(), saved["offsets"].tolist()
        self.names = saved["sources"]
        keep = set(range(len(self.names)) if sources is None else
                   (self.names.index(name) for name in sources))
        buckets = {}
        for doc, (start, source) in enumerate(zip(saved["answer_start"].tolist(),
                                                  saved["source"].tolist())):
            if source in keep:
                length = self.offsets[doc + 1] - self.offsets[doc]
                for block in range(-(-start // BLOCK), length // BLOCK):
                    buckets.setdefault(block, []).append(doc)
        if not buckets:
            raise ValueError(f"No answer blocks for sources {sources} in {path}.")
        self.blocks = sorted(buckets)
        self.docs = [torch.tensor(buckets[block]) for block in self.blocks]
        self.weights = torch.tensor([float(len(docs)) for docs in self.docs])
        self.count = int(self.weights.sum())

    def batch(self, size, rng):
        """Every window in a batch has the same length, so no padding is needed."""
        bucket = self.weights.multinomial(1, generator=rng).item()
        docs = self.docs[bucket]
        picks = docs[torch.randint(len(docs), (size,), generator=rng)].tolist()
        length = BLOCK * (self.blocks[bucket] + 1)
        return torch.stack([self.tokens[self.offsets[d]:self.offsets[d] + length] for d in picks])


class Balanced:
    """Draws each batch from one of several window sets, every set equally often."""

    def __init__(self, windows):
        self.windows = windows

    def batch(self, size, rng):
        return self.windows[torch.randint(len(self.windows), (), generator=rng)].batch(size, rng)


def load_windows(path, length, encode, sources=None, balance=False):
    """A `.pt` file holds chat windows; anything else is raw text cut into fixed-length windows.

    A `.list` file names raw-text files, one per line and relative to the list's folder; batches
    then come from each file equally often, whatever its size.
    """
    if path.suffix == ".pt":
        if balance and sources and len(sources) > 1:
            return Balanced([ChatWindows(path, [name]) for name in sources])
        return ChatWindows(path, sources)
    from pilot import TextWindows, text_tokens
    if path.suffix == ".list":
        return Balanced([TextWindows(text_tokens([path.parent / line], encode), length)
                         for line in path.read_text().split("\n") if line])
    return TextWindows(text_tokens([path], encode), length)


def build(tokenizer, mask_id, groups, max_tokens, out):
    tokens, offsets, starts, source = [], [0], [], []
    for index, (name, conversations) in enumerate(groups.items()):
        pairs = [pair for pair in map(render, conversations) if pair]
        prompts = tokenizer.encode_batch([p for p, _ in pairs], add_special_tokens=False)
        texts = tokenizer.encode_batch([(p + a)[:len(p) + 12 * max_tokens] for p, a in pairs],
                                       add_special_tokens=False)
        kept = 0
        for prompt, text in zip(prompts, texts):
            ids = text.ids[:max_tokens // BLOCK * BLOCK]
            first = -(-len(prompt.ids) // BLOCK)
            if first >= len(ids) // BLOCK or mask_id in ids:
                continue  # no whole block inside the answer
            tokens.append(torch.tensor(ids, dtype=torch.int32))
            offsets.append(offsets[-1] + len(ids))
            starts.append(len(prompt.ids))
            source.append(index)
            kept += 1
        print(f"{out.name}: {name}: kept {kept} of {len(conversations)} conversations", flush=True)
    torch.save({"tokens": torch.cat(tokens), "offsets": torch.tensor(offsets),
                "answer_start": torch.tensor(starts), "source": torch.tensor(source),
                "sources": list(groups)}, out)


def main():
    import pyarrow.parquet as pq
    from qwen_init import read_qwen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-init", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the downloads.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=384)
    args = parser.parse_args()
    _, config, tokenizer = read_qwen(args.qwen_init)

    def parquet(pattern):
        (path,) = args.data.glob(pattern)
        return pq.read_table(path, columns=["messages"]).column("messages").to_pylist()

    with next(args.data.glob("magicoder/*.jsonl")).open() as lines:
        code = [[{"role": "user", "content": row["problem"]},
                 {"role": "assistant", "content": row["solution"]}]
                for row in map(json.loads, lines)]
    chat_train = parquet("ultrachat/data/train_sft-00000-*.parquet")
    chat_test = parquet("ultrachat/data/test_sft-*.parquet")
    home = parquet("smoltalk/data/all/test-*.parquet")
    args.out.mkdir(parents=True, exist_ok=True)
    # "chat" and "code" are unseen by the checkpoint; "smoltalk" is one of its training sets.
    splits = {
        "train": {"chat": chat_train, "code": code[:-6000]},
        "valid": {"chat": chat_test[:4000], "code": code[-6000:-4000], "smoltalk": home[8000:12000]},
        "test": {"chat": chat_test[4000:12000], "code": code[-4000:], "smoltalk": home[:8000]},
    }
    for name, groups in splits.items():
        build(tokenizer, config.mask_id, groups, args.max_tokens, args.out / f"{name}.pt")


if __name__ == "__main__":
    main()
