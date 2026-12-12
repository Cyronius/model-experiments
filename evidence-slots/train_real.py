"""Fine-tune the writer on real-format QA from xdna2-notes (gen_qa.py output).

Training slots = the QA's source chunk + the top-3 chunks found by bge search for
its question (training-split chunks only), shuffled: the same kind of
look-alike distractors as deployment. A fraction of synthetic look-alike items is
mixed in so the writer keeps what it learned.

Eval on qa_eval.jsonl (generated QA over the six held-out notes), searching all
14,899 chunks:
  writer_search, rag_search: top-4 from search;
  writer_oracle, rag_oracle: source chunk + top-3 other search hits;
  no_memory.
Teacher-forced exact match on the answer span.
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F

import run as R
import ctrl as C
import expand as E
import retrieve as RT
import gen_qa as G

P, M = 16, 32


def load_qa(name):
    return [json.loads(l) for l in open(os.path.join(R.CACHE, name))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(R.CACHE, "writer-expand-hard-20261125-P16-m32.pt"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--synth-frac", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default="real-ft-20261126")
    a = ap.parse_args()
    tok, model = R.load_model(a.threads)
    C.patch(model)
    layers = list(range(12, model.config.num_hidden_layers))
    writer = E.Writer(model.config.hidden_size, P, M, layers)
    writer.load_state_dict(torch.load(a.init))
    chunks, pay, D = torch.load(os.path.join(R.CACHE, "xdna_chunks_P16.pt"), weights_only=False)
    emb = RT.Embedder()
    train_mask = torch.tensor([not G.held_out(c["path"]) for c in chunks])
    out = os.path.join(R.HERE, "results", a.out)
    os.makedirs(out, exist_ok=True)

    qa_tr = load_qa("qa_train.jsonl")
    qa_ev = load_qa("qa_eval.jsonl")
    print(f"{len(qa_tr)} train QA from {len({q['path'] for q in qa_tr})} notes, {len(qa_ev)} eval QA", flush=True)

    def search(qs, mask=None, k=8):
        Q = emb([q["q"] for q in qs], query=True)
        S = Q @ D.T
        if mask is not None:
            S[:, ~mask] = -1e9
        return S.topk(k, dim=-1).indices.tolist()

    tag = "writer"
    if not a.eval_only:
        tops = search(qa_tr, train_mask)
        data = R.load_pools(12)
        tr, ts = data["train"], data["train_states"]
        by_attr = {}
        for i, p in enumerate(tr):
            for attr, _ in p["facts"]:
                by_attr.setdefault(attr, []).append(i)
        opt = torch.optim.AdamW(writer.parameters(), lr=a.lr, weight_decay=0.0)
        rng = random.Random(5)
        log = open(os.path.join(out, "train_log.jsonl"), "w")
        t0 = time.time()
        writer.train()
        for step in range(1, a.steps + 1):
            lr = a.lr * min(1, step / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            n_syn = sum(rng.random() < a.synth_frac for _ in range(a.bs))
            pays, qa = [], []
            for _ in range(a.bs - n_syn):
                k = rng.randrange(len(qa_tr))
                q = qa_tr[k]
                others = [i for i in tops[k] if i != q["chunk"]][:3]
                sl = [q["chunk"]] + others
                rng.shuffle(sl)
                pays.append(pay[sl].float())
                qa.append((RT.prompt(q["q"]), q["a"]))
            syn = R.sample_items(rng, tr, n_syn)
            E.hard_negatives(rng, tr, syn, 0.75, by_attr)
            for it in syn:
                pays.append(torch.stack([R.pool_states(ts[i], P).float() for i in it["slots"]]))
                qa.append((R.question(tr[it["gold"]]["sys"], it["attr"]), it["answer"]))
            E.set_memory_grad(model, writer, torch.stack(pays))
            ids, att, lab = R.qa_batch(tok, qa)
            lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1]
            lb = lab[:, 1:]
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            opt.step()
            C.MEM.clear()
            rec = {"step": step, "loss": loss.item(), "grad_norm": float(gn), "sec": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 25 == 0 or step == 1:
                print(json.dumps(rec), flush=True)
        torch.save(writer.state_dict(), os.path.join(R.CACHE, f"writer-{a.out}.pt"))

    # ---------------- eval on held-out notes
    writer.eval()
    tops = search(qa_ev, None)
    res = {"n": len(qa_ev), "recall_at_4": sum(q["chunk"] in t[:4] for q, t in zip(qa_ev, tops)) / len(qa_ev)}
    conds = {
        "writer_search": ("w", lambda q, t: t[:4]),
        "rag_search": ("r", lambda q, t: t[:4]),
        "writer_oracle": ("w", lambda q, t: [q["chunk"]] + [i for i in t if i != q["chunk"]][:3]),
        "rag_oracle": ("r", lambda q, t: [q["chunk"]] + [i for i in t if i != q["chunk"]][:3]),
        "no_memory": ("n", None),
    }
    rows = []
    with torch.no_grad():
        for name, (kind, slots_f) in conds.items():
            hits = []
            for b in range(0, len(qa_ev), 16):
                part = list(zip(qa_ev[b:b + 16], tops[b:b + 16]))
                C.MEM.clear()
                if kind == "w":
                    E.set_memory_grad(model, writer, torch.stack([pay[slots_f(q, t)].float() for q, t in part]))
                    qa = [(RT.prompt(q["q"]), q["a"]) for q, _ in part]
                elif kind == "r":
                    qa = [("\n".join(chunks[i]["text"] for i in slots_f(q, t)) + "\n\n" + RT.prompt(q["q"]), q["a"])
                          for q, t in part]
                else:
                    qa = [(RT.prompt(q["q"]), q["a"]) for q, _ in part]
                h, _ = R.tf_exact(model, tok, qa)
                hits += h
            C.MEM.clear()
            res[name] = sum(hits) / len(qa_ev)
            print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(out, "eval_heldout_notes.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
