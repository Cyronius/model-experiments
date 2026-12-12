"""Writer training on varied data (v2), for P=16 or P=32 payloads.

Batch mix (by item):
  real      generated xdna2-notes QA (qa_train.jsonl + qa_train_v2.jsonl; v2 has two
            phrasings per fact). Slots = source chunk + top-3 search hits, shuffled.
  abstain   a real question with its source chunk removed and no slot containing the
            answer string; target "UNKNOWN".
  squad     SQuAD v2 question, answer window + 3 windows from the same article.
  synth     synthetic look-alike items, as before.

Eval on the six held-out notes (qa_eval.jsonl, 56 QA), searching all chunks:
  writer/RAG with search and with oracle slots, no memory, plus abstention:
  removed  = source chunk and any answer-bearing chunk removed: rate of "UNKNOWN";
  false_unknown = rate of "UNKNOWN" when the source chunk is present.
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F

import run as R
import ctrl as C
import expand as E
import retrieve as RT
import gen_qa as G

M = 32
UNK = "UNKNOWN"


def load_qa(*names):
    out = []
    for n in names:
        p = os.path.join(R.CACHE, n)
        if os.path.exists(p):
            out += [json.loads(l) for l in open(p)]
    return out


def make_writer(model, P, init):
    layers = list(range(12, model.config.num_hidden_layers))
    w = E.Writer(model.config.hidden_size, P, M, layers)
    if init:
        sd = torch.load(init)
        if sd["mix"].shape != w.mix.shape:  # P changed: keep everything but the copy-init mixing matrix
            sd.pop("mix")
        missing = w.load_state_dict(sd, strict=False)
        print("init from", init, "missing:", missing.missing_keys, flush=True)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--init", default=os.path.join(R.CACHE, "writer-real-ft-20261126.pt"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--mix", default="real=0.5,abstain=0.1,squad=0.3,synth=0.1")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default="v2-20261127")
    a = ap.parse_args()
    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    tok, model = R.load_model(a.threads)
    C.patch(model)
    writer = make_writer(model, a.P, a.init)
    chunks, pay16, D = torch.load(os.path.join(R.CACHE, "xdna_chunks_P16.pt"), weights_only=False)
    pay = pay16 if a.P == 16 else torch.load(os.path.join(R.CACHE, "xdna_chunks_P32.pt"))
    emb = RT.Embedder()
    train_mask = torch.tensor([not G.held_out(c["path"]) for c in chunks])
    tag = f"P{a.P}"
    out = os.path.join(R.HERE, "results", a.out, tag)
    os.makedirs(out, exist_ok=True)

    def search(qs, mask=None, k=12):
        S = emb([q["q"] for q in qs], query=True) @ D.T
        if mask is not None:
            S[:, ~mask] = -1e9
        return S.topk(k, dim=-1).indices.tolist()

    def has_answer(i, ans):
        return ans in chunks[i]["text"].split(": ", 1)[-1]

    ckpt = os.path.join(R.CACHE, f"writer-{a.out}-{tag}.pt")
    if not a.eval_only:
        qa_tr = load_qa("qa_train.jsonl", "qa_train_v2.jsonl")
        sq = torch.load(os.path.join(R.CACHE, "squad_set.pt"), weights_only=False)
        sq_pay = sq["pay16"] if a.P == 16 else sq["pay32"]
        print(f"{len(qa_tr)} real QA from {len({q['path'] for q in qa_tr})} notes; {len(sq['items'])} SQuAD", flush=True)
        tops = search(qa_tr, train_mask)
        data = R.load_pools(12)
        tr, ts = data["train"], data["train_states"]
        by_attr = {}
        for i, p in enumerate(tr):
            for attr, _ in p["facts"]:
                by_attr.setdefault(attr, []).append(i)
        opt = torch.optim.AdamW(writer.parameters(), lr=a.lr, weight_decay=0.0)
        rng = random.Random(9 + a.P)
        kinds, weights = zip(*mix.items())
        log = open(os.path.join(out, "train_log.jsonl"), "w")
        t0 = time.time()
        writer.train()
        for step in range(1, a.steps + 1):
            lr = a.lr * min(1, step / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            pays, qa, syn = [], [], []
            for kind in rng.choices(kinds, weights, k=a.bs):
                if kind in ("real", "abstain"):
                    k = rng.randrange(len(qa_tr))
                    q = qa_tr[k]
                    if kind == "real":
                        sl = [q["chunk"]] + [i for i in tops[k] if i != q["chunk"]][:3]
                        target = q["a"]
                    else:
                        sl = [i for i in tops[k] if i != q["chunk"] and not has_answer(i, q["a"])][:4]
                        if len(sl) < 4:
                            continue
                        target = UNK
                    rng.shuffle(sl)
                    pays.append(pay[sl].float())
                    qa.append((RT.prompt(q["q"]), target))
                elif kind == "squad":
                    it = rng.choice(sq["items"])
                    sl = list(it["slots"])
                    rng.shuffle(sl)
                    pays.append(sq_pay[sl].float())
                    qa.append((RT.prompt(it["q"]), it["a"]))
                else:
                    syn.append(None)
            if syn:
                items = R.sample_items(rng, tr, len(syn))
                E.hard_negatives(rng, tr, items, 0.75, by_attr)
                for it in items:
                    pays.append(torch.stack([R.pool_states(ts[i], a.P).float() for i in it["slots"]]))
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
            if step % 250 == 0:
                torch.save(writer.state_dict(), ckpt)
        torch.save(writer.state_dict(), ckpt)
    else:
        writer.load_state_dict(torch.load(ckpt))

    # ---------------- eval on the six held-out notes
    writer.eval()
    qa_ev = load_qa("qa_eval.jsonl")
    tops = search(qa_ev, None)
    res = {"P": a.P, "n": len(qa_ev), "recall_at_4": sum(q["chunk"] in t[:4] for q, t in zip(qa_ev, tops)) / len(qa_ev)}
    oracle = lambda q, t: [q["chunk"]] + [i for i in t if i != q["chunk"]][:3]
    removed = lambda q, t: [i for i in t if i != q["chunk"] and not has_answer(i, q["a"])][:4]
    conds = {"writer_search": ("w", lambda q, t: t[:4]), "rag_search": ("r", lambda q, t: t[:4]),
             "writer_oracle": ("w", oracle), "rag_oracle": ("r", oracle), "no_memory": ("n", None)}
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
        # abstention, writer only (greedy first tokens)
        for name, slots_f in (("abstain_when_removed", removed), ("false_unknown_oracle", oracle)):
            flags = []
            for q, t in zip(qa_ev, tops):
                sl = slots_f(q, t)
                if len(sl) < 4:
                    continue
                C.MEM.clear()
                E.set_memory_grad(model, writer, pay[sl].float()[None])
                flags.append(C.greedy_nocache(model, tok, RT.prompt(q["q"]), n=4).upper().startswith(UNK))
            C.MEM.clear()
            res[name] = sum(flags) / max(1, len(flags))
            print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(out, "eval_heldout_notes.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
