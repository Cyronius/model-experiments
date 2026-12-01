"""Raw-text splits of the personal training sources gathered for the MoE carve's knowledge stage.

The carve tokenized each source with its own model's tokenizer. This decodes those token files
back to text, shuffles the documents, and splits them by document into train, validation and
test files in the format `pilot.TextWindows` reads. The sources include private notes and code:
the output folder ignores itself in git, and nothing trained on it may be published.
"""

import argparse
from pathlib import Path
import random

import numpy as np
from tokenizers import Tokenizer


def documents(folder, end):
    """Token arrays of one source's documents, from either layout the carve saved."""
    if (folder / "docs.npz").exists():
        saved = np.load(folder / "docs.npz")
        return np.split(saved["ids"], saved["offsets"][1:-1])
    flat = np.concatenate([np.load(folder / f"{part}.npz")["ids"].ravel()
                           for part in ("train", "heldout")])
    return [doc[1:] for doc in np.split(flat, np.flatnonzero(flat == end)) if len(doc) > 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True,
                        help="The carve's private knowledge folder; every folder below it that "
                             "holds token files becomes one domain.")
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="tokenizer.json of the model the carve tokenized with.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-tokens", type=int, default=400_000,
                        help="Validation and test size each, capped at a tenth of the source.")
    parser.add_argument("--train-tokens", type=int, default=3_500_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    end = tokenizer.token_to_id("<|endoftext|>")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ".gitignore").write_text("*\n")
    folders = sorted({path.parent for path in args.knowledge.rglob("*.npz")})
    for folder in folders:
        docs = [doc for doc in documents(folder, end) if len(doc) >= 64]
        random.Random(args.seed).shuffle(docs)
        total = sum(map(len, docs))
        held = min(args.held_tokens, total // 10)
        (args.out / folder.name).mkdir(exist_ok=True)
        for split, budget in (("test", held), ("valid", held), ("train", args.train_tokens)):
            taken, size = [], 0
            while docs and size < budget:
                taken.append(docs.pop())
                size += len(taken[-1])
            texts = tokenizer.decode_batch([doc.tolist() for doc in taken],
                                           skip_special_tokens=False)
            (args.out / folder.name / f"{split}.txt").write_text("\n\n".join(texts) + "\n")
            print(f"{folder.name}: {split}: {len(taken)} documents, {size:,} tokens", flush=True)


if __name__ == "__main__":
    main()
