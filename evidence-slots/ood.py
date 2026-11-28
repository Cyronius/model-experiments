"""Out-of-domain tests for the full-data P=32 writer (no retraining).

  squad    SQuAD v2 *validation* (articles disjoint from SQuAD train): 300 answerable
           questions from ~40 articles; database = every ~56-token window of those
           articles (title prefixed, as in training).
  cadence  an unrelated local corpus (../../cadence markdown: business/product planning
           docs). Database = chunks of a random sample of files; questions generated
           by gen_qa's v1 prompt from 250 random chunks (needs the llama.cpp server).

  build-squad | build-cadence | gen-cadence | eval --name squad|cadence

Eval mirrors train_v2: bge top-4 search over the whole database, writer vs RAG with
search and with oracle slots (answer chunk + 3 other hits), no memory; teacher-forced
exact match on the answer span.
"""
import argparse, glob, json, os, random, time
import torch
import pyarrow.parquet as pq

import run as R
import ctrl as C
import expand as E
import retrieve as RT
import gen_qa as G
import build_v2 as B

P, M = 32, 32
WRITER = os.path.join(R.CACHE, "writer-v2full-20261127-P32.pt")
CADENCE = "/home/cyrus/code/cadence"
SQUAD_VAL = os.path.join(R.CACHE, "squad", "squad_v2", "validation-00000-of-00001.parquet")


def db_path(name):
    return os.path.join(R.CACHE, f"ood_{name}.pt")


def encode_db(tok, model, texts):
    pay = B.pooled(tok, model, texts, [P])[P]
    D = RT.Embedder()(texts)
    return pay, D


def cmd_build_squad(a):
    if not os.path.exists(SQUAD_VAL):
        from huggingface_hub import hf_hub_download
        hf_hub_download("rajpurkar/squad_v2", "squad_v2/validation-00000-of-00001.parquet", repo_type="dataset",
                        revision="3ffb306f725f7d2ce8394bc1873b24868140c412", local_dir=os.path.join(R.CACHE, "squad"))
    tok, model = R.load_model(a.threads)
    rows = pq.read_table(SQUAD_VAL).to_pylist()
    by_title = {}
    for r in rows:
        by_title.setdefault(r["title"], {}).setdefault(r["context"], []).append(r)
    rng = random.Random(4)
    titles = sorted(by_title)
    rng.shuffle(titles)
    chunks, qa = [], []
    for ti in titles:
        if len(qa) >= a.n:
            break
        for c, rs in by_title[ti].items():
            ws = B.windows(tok, ti.replace("_", " "), c)
            base = len(chunks)
            chunks += [{"path": ti, "text": w} for w in ws]
            ans_rows = [r for r in rs if r["answers"]["text"]]
            if not ans_rows:
                continue
            r = rng.choice(ans_rows)
            ans = r["answers"]["text"][0].strip()
            gold = [base + k for k, w in enumerate(ws) if ans in w.split(": ", 1)[-1]]
            if gold and len(ans.split()) <= 8:
                qa.append({"q": r["question"], "a": ans, "chunk": gold[0]})
    qa = qa[:a.n]
    print(f"squad val: {len(qa)} QA, {len(chunks)} windows, {len({c['path'] for c in chunks})} articles", flush=True)
    pay, D = encode_db(tok, model, [c["text"] for c in chunks])
    torch.save({"chunks": chunks, "pay": pay, "D": D, "qa": qa}, db_path("squad"))


def cmd_build_cadence(a):
    tok, model = R.load_model(a.threads)
    files = sorted(f for f in glob.glob(os.path.join(CADENCE, "**", "*.md"), recursive=True)
                   if "/node_modules/" not in f and "/.git/" not in f)
    rng = random.Random(6)
    rng.shuffle(files)
    chunks = []
    for f in files:
        if len(chunks) >= a.max_chunks:
            break
        text = open(f, encoding="utf-8", errors="replace").read()
        stem = os.path.splitext(os.path.basename(f))[0]
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for s in range(0, max(1, len(ids) - 56 + 40), 40):
            body = tok.decode(ids[s:s + 56]).strip()
            if body:
                chunks.append({"path": os.path.relpath(f, CADENCE), "text": f"{stem}: {body}"})
    print(f"cadence: {len(chunks)} chunks from {len({c['path'] for c in chunks})} files", flush=True)
    pay, D = encode_db(tok, model, [c["text"] for c in chunks])
    torch.save({"chunks": chunks, "pay": pay, "D": D, "qa": []}, db_path("cadence"))


def cmd_gen_cadence(a):
    db = torch.load(db_path("cadence"), weights_only=False)
    chunks = db["chunks"]
    rng = random.Random(7)
    idx = [i for i, c in enumerate(chunks) if len(c["text"]) > 120]
    rng.shuffle(idx)
    qa = []
    for n, i in enumerate(idx[:a.n_gen]):
        try:
            pairs = G.parse(G.ask(a.url, chunks[i], 1), chunks[i])
        except Exception as e:
            print("error", i, repr(e)[:120], flush=True)
            continue
        qa += [{"q": p["q"], "a": p["a"], "chunk": i} for p in pairs[:1]]  # one per chunk, for independence
        if (n + 1) % 50 == 0:
            print(f"{n + 1} chunks, {len(qa)} QA", flush=True)
    db["qa"] = qa
    torch.save(db, db_path("cadence"))
    print(f"{len(qa)} cadence QA", flush=True)


def cmd_eval(a):
    db = torch.load(db_path(a.name), weights_only=False)
    chunks, pay, D, qa = db["chunks"], db["pay"], db["D"], db["qa"]
    tok, model = R.load_model(a.threads)
    C.patch(model)
    writer = E.Writer(model.config.hidden_size, P, M, list(range(12, model.config.num_hidden_layers)))
    writer.load_state_dict(torch.load(a.writer))
    writer.eval()
    emb = RT.Embedder()
    tops = (emb([q["q"] for q in qa], query=True) @ D.T).topk(8, dim=-1).indices.tolist()
    has = lambda i, ans: ans in chunks[i]["text"].split(": ", 1)[-1]
    res = {"name": a.name, "n": len(qa), "db_chunks": len(chunks),
           "answer_in_top4": sum(any(has(i, q["a"]) for i in t[:4]) for q, t in zip(qa, tops)) / len(qa)}
    oracle = lambda q, t: [q["chunk"]] + [i for i in t if i != q["chunk"]][:3]
    conds = {"writer_search": ("w", lambda q, t: t[:4]), "rag_search": ("r", lambda q, t: t[:4]),
             "writer_oracle": ("w", oracle), "rag_oracle": ("r", oracle), "no_memory": ("n", None)}
    rows = []
    with torch.no_grad():
        for name, (kind, slots_f) in conds.items():
            hits = []
            for b in range(0, len(qa), 16):
                part = list(zip(qa[b:b + 16], tops[b:b + 16]))
                C.MEM.clear()
                if kind == "w":
                    E.set_memory_grad(model, writer, torch.stack([pay[slots_f(q, t)].float() for q, t in part]))
                    batch = [(RT.prompt(q["q"]), q["a"]) for q, _ in part]
                elif kind == "r":
                    batch = [("\n".join(chunks[i]["text"] for i in slots_f(q, t)) + "\n\n" + RT.prompt(q["q"]), q["a"])
                             for q, t in part]
                else:
                    batch = [(RT.prompt(q["q"]), q["a"]) for q, _ in part]
                h, _ = R.tf_exact(model, tok, batch)
                hits += h
            C.MEM.clear()
            res[name] = sum(hits) / len(qa)
            print(name, res[name], flush=True)
        for q, t in list(zip(qa, tops))[:12]:  # greedy samples, writer + search
            C.MEM.clear()
            E.set_memory_grad(model, writer, pay[t[:4]].float()[None])
            rows.append({"q": q["q"], "gold": q["a"], "writer": C.greedy_nocache(model, tok, RT.prompt(q["q"]), n=20)})
        C.MEM.clear()
    out = os.path.join(R.HERE, "results", "ood-20261128")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, f"{a.name}.json"), "w"), indent=1)
    with open(os.path.join(out, f"{a.name}_samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-squad", "build-cadence", "gen-cadence", "eval"])
    ap.add_argument("--name", default="squad")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-chunks", type=int, default=3000)
    ap.add_argument("--n-gen", type=int, default=300)
    ap.add_argument("--url", default="http://127.0.0.1:8471")
    ap.add_argument("--writer", default=WRITER)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    {"build-squad": cmd_build_squad, "build-cadence": cmd_build_cadence,
     "gen-cadence": cmd_gen_cadence, "eval": cmd_eval}[a.cmd](a)
