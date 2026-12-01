"""Raw-text train, validation and test files for domains the Qwen checkpoint was not trained on.

Every domain comes from a dataset already in the local Hugging Face cache. Documents are shuffled
once, then split by document, so no document is shared between splits. Each split is one text
file with a blank line between documents, the format `pilot.TextWindows` reads.
"""

import argparse
import gzip
import json
from pathlib import Path
import random


def lines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as rows:
        yield from map(json.loads, rows)


def titled(path):
    return (f"{row['title']}\n{row['text']}".strip() for row in lines(path))


def arxiv(path):
    for row in lines(path):  # each row is one clustering task holding thousands of abstracts
        yield from (" ".join(text.split()) for text in row["sentences"])


DOMAINS = {  # name -> (cache directory, file, reader)
    "arxiv-abstracts": ("mteb--arxiv-clustering-p2p", "test.jsonl.gz", arxiv),
    "covid-papers": ("mteb--trec-covid", "corpus.jsonl", titled),
    "film-reviews": ("mteb--imdb", "train.jsonl",
                     lambda path: (row["text"].replace("<br />", "\n") for row in lines(path))),
    "unix-questions": ("mteb--cqadupstack-unix", "corpus.jsonl", titled),
    "finance-posts": ("mteb--fiqa", "corpus.jsonl", titled),
}
SPLITS = {"test": 1_500_000, "valid": 1_500_000, "train": 12_000_000}  # characters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    need = sum(SPLITS.values())
    for name, (directory, file, reader) in DOMAINS.items():
        (path,) = (args.cache / f"datasets--{directory}" / "snapshots").glob(f"*/{file}")
        documents, seen, size = [], set(), 0
        for text in reader(path):
            if len(text) >= 200 and text not in seen:
                seen.add(text)
                documents.append(text)
                size += len(text)
                if size > 3 * need:  # enough to shuffle from without reading the whole file
                    break
        random.Random(args.seed).shuffle(documents)
        (args.out / name).mkdir(parents=True, exist_ok=True)
        for split, budget in SPLITS.items():
            taken, size = [], 0
            while documents and size < budget:
                taken.append(documents.pop())
                size += len(taken[-1])
            (args.out / name / f"{split}.txt").write_text("\n\n".join(taken) + "\n")
            print(f"{name}: {split}: {len(taken)} documents, {size:,} characters", flush=True)


if __name__ == "__main__":
    main()
