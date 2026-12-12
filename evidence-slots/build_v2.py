"""Build v2 training inputs on the CPU.

1. P=32 payloads for every xdna2-notes chunk (same chunks and encoding as the P=16 cache).
2. A SQuAD v2 set for breadth: answerable questions, contexts cut into the same
   ~56-token windows with the article title as prefix. Slots = the window that
   contains the answer + 3 windows from other paragraphs of the same article
   (natural look-alikes). P=16 and P=32 payloads for every window used.
"""
import argparse, json, os, random, time
import torch
import pyarrow.parquet as pq

import run as R

SQUAD = os.path.join(R.CACHE, "squad", "squad_v2", "train-00000-of-00001.parquet")


def windows(tok, title, text, win=56, stride=40):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = []
    for s in range(0, max(1, len(ids) - win + stride), stride):
        body = tok.decode(ids[s:s + win]).strip()
        if body:
            out.append(f"{title}: {body}")
    return out


def pooled(tok, model, texts, Ps):
    out = {P: [] for P in Ps}
    for i in range(0, len(texts), 512):
        st = R.encode_states(tok, model, texts[i:i + 512], 12)
        for P in Ps:
            out[P] += [R.pool_states(s, P).to(torch.bfloat16) for s in st]
        print(f"  encoded {i + len(st)}/{len(texts)}", flush=True)
    return {P: torch.stack(v) for P, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--n-squad", type=int, default=5000)
    a = ap.parse_args()
    tok, model = R.load_model(a.threads)
    t = time.time()

    p32 = os.path.join(R.CACHE, "xdna_chunks_P32.pt")
    if not os.path.exists(p32):
        chunks, _, _ = torch.load(os.path.join(R.CACHE, "xdna_chunks_P16.pt"), weights_only=False)
        pay = pooled(tok, model, [c["text"] for c in chunks], [32])[32]
        torch.save(pay, p32)
        print(f"P32 chunks done in {time.time() - t:.0f}s", flush=True)

    rows = pq.read_table(SQUAD).to_pylist()
    by_title = {}
    for r in rows:
        by_title.setdefault(r["title"], {}).setdefault(r["context"], []).append(r)
    rng = random.Random(3)
    titles = [ti for ti, ctx in by_title.items() if len(ctx) >= 4]
    rng.shuffle(titles)
    win_text, win_index, items = [], {}, []

    def wid(text):
        if text not in win_index:
            win_index[text] = len(win_text)
            win_text.append(text)
        return win_index[text]

    for ti in titles:
        if len(items) >= a.n_squad:
            break
        ctxs = list(by_title[ti])
        ctx_w = {c: windows(tok, ti.replace("_", " "), c) for c in ctxs}
        for c in rng.sample(ctxs, min(3, len(ctxs))):  # a few paragraphs per article
            qs = [r for r in by_title[ti][c] if r["answers"]["text"]]
            if not qs:
                continue
            r = rng.choice(qs)
            ans = r["answers"]["text"][0].strip()
            if len(ans.split()) > 8:
                continue
            gold = [w for w in ctx_w[c] if ans in w.split(": ", 1)[-1]]
            if not gold:
                continue
            others = [w for c2 in ctxs if c2 != c for w in ctx_w[c2] if ans not in w]
            if len(others) < 3:
                continue
            slots = [wid(gold[0])] + [wid(w) for w in rng.sample(others, 3)]
            items.append({"q": r["question"], "a": ans, "gold": slots[0], "slots": slots})
    print(f"{len(items)} SQuAD items, {len(win_text)} windows", flush=True)
    pays = pooled(tok, model, win_text, [16, 32])
    torch.save({"items": items, "windows": win_text, "pay16": pays[16], "pay32": pays[32]},
               os.path.join(R.CACHE, "squad_set.pt"))
    print(f"done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
