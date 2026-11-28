"""Replace oracle slots with similarity search.

synth: same 200 eval questions as before, but the 4 slots are the top-4 notes
       found by bge-small search over all 1,000 eval notes. Compared with RAG
       over the same retrieved notes as prompt text.
real:  all xdna2-notes markdown, cut into ~56-token chunks, payload = 16 pooled
       layer-12 vectors per chunk (as in training). The 18 preregistered
       questions from ../context-memory/cases.json, scored with their regexes.
       The writer is used as trained on synthetic notes, no retraining.

Writer checkpoint: the 1,500-step P=16 m=32 run.
"""
import argparse, glob, json, os, re, time
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import run as R
import ctrl as C
import expand as E

WRITER = os.path.join(R.CACHE, "writer-expand-long-20261125-P16-m32.pt")
NOTES = "/home/cyrus/code/xdna2-notes"
CASES = os.path.join(R.HERE, "..", "context-memory", "cases.json")
CANARY = os.path.join(R.HERE, "..", "context-memory", "data", "original.txt")
P, M = 16, 32
WRITER_PATH = [WRITER]
PP = [P]  # payload size used by the writer being evaluated


class Embedder:
    QP = "Represent this sentence for searching relevant passages: "

    def __init__(self):
        name = "BAAI/bge-small-en-v1.5"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    @torch.no_grad()
    def __call__(self, texts, query=False, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            b = [self.QP + t if query else t for t in texts[i:i + bs]]
            x = self.tok(b, return_tensors="pt", padding=True, truncation=True, max_length=512)
            out.append(F.normalize(self.model(**x).last_hidden_state[:, 0], dim=-1))
        return torch.cat(out)


def load_all(threads):
    tok, model = R.load_model(threads)
    C.patch(model)
    writer = E.Writer(model.config.hidden_size, PP[0], M, list(range(12, model.config.num_hidden_layers)))
    writer.load_state_dict(torch.load(WRITER_PATH[0]))
    writer.eval()
    return tok, model, writer


def prompt(q):
    return f"Question: {q} Answer with the exact value.\nAnswer:"


# ------------------------------------------------------------------ synth

def cmd_synth(a):
    tok, model, writer = load_all(a.threads)
    data = R.load_pools(12)
    ev, es = data["eval"], data["eval_states"]
    n = a.n_eval
    import random
    items = R.sample_items(random.Random(7), ev, n, slots=4, gold_idx=list(range(n)))
    emb = Embedder()
    D = emb([p["text"] for p in ev])
    Q = emb([R.question(ev[it["gold"]]["sys"], it["attr"]) for it in items], query=True)
    top = (Q @ D.T).topk(4, dim=-1).indices.tolist()
    recall = sum(it["gold"] in t for it, t in zip(items, top)) / n
    res = {"db_notes": len(ev), "recall_at_4": recall}
    shuf = []
    rs = random.Random(11)
    for t in top:
        t = list(t)
        rs.shuffle(t)
        shuf.append(t)
    # does the retrieved set contain notes sharing the asked attribute? (hard negatives)
    res["retrieved_distractors_sharing_attr"] = sum(
        sum(1 for i in t if i != it["gold"] and it["attr"] in dict(ev[i]["facts"])) for it, t in zip(items, top)) / n
    res["random_distractors_sharing_attr"] = sum(
        sum(1 for i in it["distractors"] if it["attr"] in dict(ev[i]["facts"])) for it in items) / n
    for name, slots_of in {"oracle": lambda k, it: it["slots"], "retrieved": lambda k, it: top[k],
                           "retrieved_shuffled": lambda k, it: shuf[k]}.items():
        wh, rh, by = [], [], {}
        for b in range(0, n, 16):
            chunk = list(enumerate(items))[b:b + 16]
            qa = [(R.question(ev[it["gold"]]["sys"], it["attr"]), it["answer"]) for _, it in chunk]
            with torch.no_grad():
                E.set_memory_grad(model, writer, E.payload([[es[i] for i in slots_of(k, it)] for k, it in chunk], P))
            h, _ = R.tf_exact(model, tok, qa)
            wh += h
            C.MEM.clear()
            qa_rag = [("\n".join(ev[i]["text"] for i in slots_of(k, it)) + "\n\n" + q, ans)
                      for (k, it), (q, ans) in zip(chunk, qa)]
            h2, _ = R.tf_exact(model, tok, qa_rag)
            rh += h2
        res[f"writer_{name}"] = sum(wh) / n
        res[f"rag_{name}"] = sum(rh) / n
        # retrieved-but-gold-missed vs found
        if name == "retrieved":
            found = [it["gold"] in t for it, t in zip(items, top)]
            res["writer_retrieved_when_found"] = sum(w for w, f in zip(wh, found) if f) / max(1, sum(found))
            res["rag_retrieved_when_found"] = sum(r for r, f in zip(rh, found) if f) / max(1, sum(found))
    out = os.path.join(R.HERE, "results", a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "synth.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ real

def build_chunks(tok, win=56, stride=40):
    files = sorted(f for f in glob.glob(os.path.join(NOTES, "**", "*.md"), recursive=True) if "/.git/" not in f)
    docs = [(os.path.relpath(f, NOTES), open(f, encoding="utf-8", errors="replace").read()) for f in files]
    # synthetic canary fixtures from the context-memory pilot, as their own note
    canary = "# Synthetic recall controls" + open(CANARY).read().split("# Synthetic recall controls")[1]
    docs.append(("synthetic-control/canaries.md", canary))
    chunks = []
    for path, text in docs:
        stem = os.path.splitext(os.path.basename(path))[0]
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for s in range(0, max(1, len(ids) - win + stride), stride):
            body = tok.decode(ids[s:s + win]).strip()
            if body:
                chunks.append({"path": path, "text": f"{stem}: {body}"})
    return chunks


def match(text, case):
    t = text.lower()
    ok = any(re.search(p, t) for p in case["patterns"]) if case.get("patterns") else False
    bad = any(re.search(p, t) for p in case.get("forbidden", []))
    return ok and not bad


def cmd_real(a):
    tok, model, writer = load_all(a.threads)
    cache = os.path.join(R.CACHE, "xdna_chunks_P16.pt")
    if os.path.exists(cache):
        chunks, pay, D = torch.load(cache, weights_only=False)
        if PP[0] == 32:
            pay = torch.load(os.path.join(R.CACHE, "xdna_chunks_P32.pt"))
    else:
        t = time.time()
        chunks = build_chunks(tok)
        states = R.encode_states(tok, model, [c["text"] for c in chunks], 12)
        pay = torch.stack([R.pool_states(s, P).to(torch.bfloat16) for s in states])
        D = Embedder()([c["text"] for c in chunks])
        torch.save((chunks, pay, D), cache)
        print(f"built {len(chunks)} chunks in {time.time() - t:.0f}s", flush=True)
    emb = Embedder()
    cases = json.load(open(CASES))
    print(f"{len(chunks)} chunks", flush=True)

    # pre-check: the canary note must actually contain the canary answers
    can = [i for i, c in enumerate(chunks) if c["path"].startswith("synthetic-control")]
    rows, summary = [], {}
    conds = ["no_memory", "writer_retrieved", "rag_retrieved", "writer_oracle", "rag_oracle"]
    for case in cases:
        q = case["question"]
        sims = (emb([q], query=True) @ D.T)[0]
        top = sims.topk(4).indices.tolist()
        src = case.get("source", "")
        src_idx = can if src == "synthetic-control" else [i for i, c in enumerate(chunks)
                                                          if os.path.basename(c["path"]).startswith(src + "-")]
        # oracle: source chunks that contain the answer first, then best-scoring other source chunks
        with_ans = [i for i in src_idx if match(chunks[i]["text"], case)]
        rest = sorted((i for i in src_idx if i not in with_ans), key=lambda i: -sims[i].item())
        oracle = (with_ans + rest)[:4]
        rec = {"id": case["id"], "category": case["category"],
               "source_hit_at_4": any(i in src_idx for i in top),
               "answer_in_retrieved": any(match(chunks[i]["text"], case) for i in top),
               "answer_in_oracle": any(match(chunks[i]["text"], case) for i in oracle),
               "retrieved": [chunks[i]["path"] for i in top]}
        for cond in conds:
            C.MEM.clear()
            p = prompt(q)
            slots = top if cond.endswith("retrieved") else oracle
            if cond.startswith("writer"):
                with torch.no_grad():
                    E.set_memory_grad(model, writer, pay[slots].float()[None])
            elif cond.startswith("rag"):
                p = "\n".join(chunks[i]["text"] for i in slots) + "\n\n" + p
            ans = C.greedy_nocache(model, tok, p, n=40)
            C.MEM.clear()
            rec[cond] = ans
            rec[cond + "_pass"] = match(ans, case) if case["category"] != "absent" else None
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ["id", "source_hit_at_4", "answer_in_retrieved"] + [c + "_pass" for c in conds]}), flush=True)
    scored = [r for r in rows if r["category"] != "absent"]
    summary = {"chunks": len(chunks), "scored_cases": len(scored),
               "source_hit_at_4": sum(r["source_hit_at_4"] for r in scored),
               "answer_in_retrieved": sum(r["answer_in_retrieved"] for r in scored),
               "answer_in_oracle": sum(r["answer_in_oracle"] for r in scored)}
    for c in conds:
        summary[c] = sum(bool(r[c + "_pass"]) for r in scored)
    out = os.path.join(R.HERE, "results", a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(summary, open(os.path.join(out, "real.json"), "w"), indent=1)
    with open(os.path.join(out, "real_answers.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "real"])
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--out", default="retrieve-20261125")
    ap.add_argument("--writer", default=WRITER)
    ap.add_argument("--P", type=int, default=16)
    a = ap.parse_args()
    WRITER_PATH[0] = a.writer
    PP[0] = a.P
    {"synth": cmd_synth, "real": cmd_real}[a.cmd](a)
