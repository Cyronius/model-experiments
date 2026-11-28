"""Generate real-format QA pairs from xdna2-notes chunks with a local LLM.

Split by note: the six notes behind ../context-memory/cases.json and the
synthetic canary note are held out of training entirely. Their chunks get their
own generated QA set (qa_eval.jsonl), a larger held-out eval than the 16
handwritten questions. Every answer must be a short span copied verbatim from
its chunk; anything else is dropped.

Needs an OpenAI-compatible server (llama.cpp) at --url.
"""
import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import torch

import run as R

HELD_OUT = ("F-0006-", "F-0009-", "F-0014-", "F-0038-", "F-0066-", "F-0101-")

PROMPT = """Below is a chunk of an engineering note. Write up to 2 question-answer pairs that test a specific fact stated in this chunk.

Rules:
- The answer must be a short span (1 to 8 words) copied EXACTLY, character for character, from the chunk: a number with its unit, an identifier, a flag, a function name, a value, a short phrase.
- The question must be answerable from this chunk alone, and must name the note ({note}) or its specific topic so it can be found in a large collection.
- Do not put the answer in the question.
- If the chunk has no specific fact (only links, headings or boilerplate), output nothing.

Output one JSON object per line, exactly like {{"q": "...", "a": "..."}}, and nothing else.

Chunk:
{chunk}"""


PROMPT_V2 = """Below is a chunk of an engineering note. Write up to 2 facts from it as question-answer pairs, each question phrased TWO different ways.

Rules:
- The answer must be a short span (1 to 8 words) copied EXACTLY, character for character, from the chunk.
- Prefer precise values: numbers with units, ranges, timings, sizes, hex values, identifiers, flags, function or error names. Use a short phrase only if the chunk has no such value.
- Both phrasings must be answerable from this chunk alone and must name the note ({note}) or its specific topic. Make the two phrasings genuinely different in wording and structure (e.g. "According to X, what is ..." vs "Which ... does X report for ...").
- Do not put the answer in the question.
- If the chunk has no specific fact (only links, headings or boilerplate), output nothing.

Output one JSON object per fact, one per line, exactly like {{"q": "...", "q2": "...", "a": "..."}}, and nothing else.

Chunk:
{chunk}"""


def note_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def held_out(path):
    return os.path.basename(path).startswith(HELD_OUT) or path.startswith("synthetic-control")


def ask(url, chunk, version=1):
    body = {"messages": [{"role": "user", "content": (PROMPT if version == 1 else PROMPT_V2).format(note=note_id(chunk["path"]), chunk=chunk["text"])}],
            "temperature": 0.3, "max_tokens": 320, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse(text, chunk):
    """Returns a list of {"q", "a"[, "q2"]} pairs; both phrasings are validated."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        q, a = str(d.get("q", "")).strip(), str(d.get("a", "")).strip().rstrip(".")
        body = chunk["text"].split(": ", 1)[-1]
        if not q or not a or len(a) > 60 or len(a.split()) > 8:
            continue
        if a not in body or a.lower() in q.lower():
            continue
        rec = {"q": q, "a": a}
        q2 = str(d.get("q2", "")).strip()
        if q2 and a.lower() not in q2.lower():
            rec["q2"] = q2
        out.append(rec)
    return out[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8471")
    ap.add_argument("--n-train-chunks", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-jobs", type=int, default=0, help="stop after this many chunks (for phased GPU runs)")
    ap.add_argument("--version", type=int, default=1, help="2 = two phrasings, prefer values, all train chunks")
    a = ap.parse_args()
    chunks, _, _ = torch.load(os.path.join(R.CACHE, "xdna_chunks_P16.pt"), weights_only=False)
    rng = random.Random(0)
    train_idx = [i for i, c in enumerate(chunks) if not held_out(c["path"]) and len(c["text"]) > 120]
    rng.shuffle(train_idx)
    eval_idx = [i for i, c in enumerate(chunks) if held_out(c["path"]) and not c["path"].startswith("synthetic")]
    v = "" if a.version == 1 else f"_v{a.version}"
    if a.version == 1:
        jobs = [("eval", i) for i in eval_idx] + [("train", i) for i in train_idx[:a.n_train_chunks]]
    else:  # v2: every training chunk; eval stays the v1 set
        jobs = [("train", i) for i in train_idx]
    paths = {s: os.path.join(R.CACHE, f"qa_{s}{v}.jsonl") for s in ("train", "eval")}
    done = set()
    for s, p in paths.items():
        if os.path.exists(p):
            for line in open(p):
                done.add((s, json.loads(line)["chunk"]))
    seen_file = os.path.join(R.CACHE, f"qa_seen{v}.txt")
    if os.path.exists(seen_file):
        done |= {tuple(x.split()) for x in open(seen_file).read().split("\n") if x}
        done = {(s, int(i)) for s, i in done}
    jobs = [j for j in jobs if j not in done]
    if a.max_jobs:
        jobs = jobs[:a.max_jobs]
    print(f"{len(eval_idx)} eval chunks, {len(train_idx)} train chunks available, {len(jobs)} jobs left", flush=True)
    lock = threading.Lock()
    files = {s: open(p, "a") for s, p in paths.items()}
    seen = open(seen_file, "a")
    stats = {"done": 0, "pairs": 0, "t": time.time()}

    def work(job):
        split, i = job
        try:
            pairs = parse(ask(a.url, chunks[i], a.version), chunks[i])
        except Exception as e:  # keep going; a failed chunk is just skipped
            print("error", i, repr(e)[:200], flush=True)
            return
        with lock:
            for k, p in enumerate(pairs):
                for q in [p["q"]] + ([p["q2"]] if "q2" in p else []):
                    files[split].write(json.dumps({"chunk": i, "path": chunks[i]["path"], "fact": f"{i}-{k}",
                                                   "q": q, "a": p["a"]}) + "\n")
            files[split].flush()
            seen.write(f"{split} {i}\n")
            seen.flush()
            stats["done"] += 1
            stats["pairs"] += len(pairs)
            if stats["done"] % 50 == 0:
                el = time.time() - stats["t"]
                print(f"{stats['done']}/{len(jobs)} chunks, {stats['pairs']} pairs, {el / stats['done']:.1f}s/chunk", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
