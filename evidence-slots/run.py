"""Evidence-slot reader smoke test on a small frozen MoE.

Question: can a small learned reader, added beside the experts of one MoE layer,
read a retrieved passage supplied as P vectors and copy an exact code from it?
The correct passage is always among the slots (oracle retrieval); there is no
similarity search here. P is swept: 1, 4, 16 pooled vectors per passage, or all
token states ("full").

Payload = the frozen model's own residual stream (input to layer L) after
reading the passage alone, mean-pooled into P contiguous chunks. Reader output
is added to the MoE block output of layer L, behind a per-token gate; the
output projection starts at zero so step 0 is exactly the stock model.

Subcommands:
  encode    build train/eval passage pools and cache their layer-L states
  train     train one reader for a given P, then evaluate it
  baseline  stock model with all slot passages as text in the prompt
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "target", "evidence-slots")

ATTRS = ["build flag", "port", "firmware tag", "owner code", "stack size",
         "recovery phrase", "license key", "queue name", "tile mask", "boot image",
         "rack label", "cipher suite", "probe address", "release token", "mirror host",
         "debug channel", "fuse value", "calibration id", "zone name", "access phrase"]
WORDS = ("velvet heron mosaic lantern copper falcon amber river granite orchid "
         "silver thistle cobalt meadow ember willow quartz harbor saffron raven "
         "tundra maple obsidian lark cedar pebble indigo fjord juniper comet").split()
SYL = "ka ro ve lin dor mae tu sel qua ri zen bo fa ny lo gri the van ul pe sko dra".split()


def rand_code(rng):
    k = rng.randrange(3)
    if k == 0:
        return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(1000, 10000)}"
    if k == 1:
        return "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)) + "_" + \
            "".join(rng.choice("0123456789ABCDEF") for _ in range(4))
    return "0x" + "".join(rng.choice("0123456789ABCDEF") for _ in range(rng.choice([4, 6])))


def rand_system(rng, used):
    while True:
        s = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3]))).capitalize()
        if s not in used:
            used.add(s)
            return s


def make_passage(sys, facts):
    parts = [f"Notes on the {sys} cluster."]
    for a, v in facts:
        parts.append(f"The {a} for {sys} is {v}.")
    return " ".join(parts)


def make_pool(n, seed, used):
    rng = random.Random(seed)
    pool = []
    for _ in range(n):
        sys = rand_system(rng, used)
        attrs = rng.sample(ATTRS, 3)
        facts = [(a, rand_code(rng)) for a in attrs]
        # counterfactual twin: same system and attributes, new codes
        twin = [(a, rand_code(rng)) for a in attrs]
        pool.append({"sys": sys, "facts": facts, "twin": twin,
                     "text": make_passage(sys, facts), "twin_text": make_passage(sys, twin)})
    return pool


def question(sys, attr):
    return f"Question: What is the {attr} for the {sys} cluster? Answer with the exact value.\nAnswer:"


# ---------------------------------------------------------------- model bits

def load_model(threads):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


@torch.no_grad()
def encode_states(tok, model, texts, layer, bs=64):
    """Residual stream entering layer `layer`, per token, for each text alone."""
    out = []
    keep = model.model.layers
    model.model.layers = nn.ModuleList(list(keep)[:layer])
    captured = {}
    h = model.model.layers[layer - 1].register_forward_hook(lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    try:
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], return_tensors="pt", padding=True)
            model.model(**b, use_cache=False)
            hs = captured["h"]
            for j in range(hs.shape[0]):
                n = int(b["attention_mask"][j].sum())
                # tokenizer pads on the left or right; take the real tokens
                idx = b["attention_mask"][j].nonzero().squeeze(-1)
                out.append(hs[j, idx].to(torch.bfloat16).clone())
    finally:
        h.remove()
        model.model.layers = keep
    return out


def pool_states(states, P):
    """states: [T, d] -> [P, d] by contiguous mean chunks, or all if P == 0."""
    if P == 0:
        return states
    T = states.shape[0]
    bounds = [round(i * T / P) for i in range(P + 1)]
    return torch.stack([states[bounds[i]:max(bounds[i + 1], bounds[i] + 1)].float().mean(0) for i in range(P)])


class Reader(nn.Module):
    def __init__(self, d, heads=8, hd=64, max_pos=128, slots=4):
        super().__init__()
        self.h, self.hd = heads, hd
        self.mnorm = nn.RMSNorm(d)
        self.q = nn.Linear(d, heads * hd, bias=False)
        self.k = nn.Linear(d, heads * hd, bias=False)
        self.v = nn.Linear(d, heads * hd, bias=False)
        self.o = nn.Linear(heads * hd, d, bias=False)
        nn.init.zeros_(self.o.weight)
        self.pos = nn.Embedding(max_pos, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.mem = None  # (mem [B, S, d], mask [B, S], pos [B, S])

    def forward(self, x):
        mem, mask, pos = self.mem
        B, T, _ = x.shape
        m = self.mnorm(mem) + self.pos(pos)
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(m).view(B, -1, self.h, self.hd).transpose(1, 2)
        v = self.v(m).view(B, -1, self.h, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        a = a.transpose(1, 2).reshape(B, T, -1)
        return torch.sigmoid(self.gate(x)) * self.o(a)


def attach(model, reader, layer):
    moe = model.model.layers[layer].block_sparse_moe

    def hook(mod, inp, out):
        if reader.mem is None:
            return out
        return out + reader(inp[0])
    return moe.register_forward_hook(hook)


def build_mem(passage_lists, states, P):
    """passage_lists: list of lists of state indices (one list of slots per item)."""
    rows, poss = [], []
    for slots in passage_lists:
        vecs, pp = [], []
        for idx in slots:
            s = pool_states(states[idx], P).float()
            vecs.append(s)
            pp.append(torch.arange(s.shape[0]).clamp(max=127))
        rows.append(torch.cat(vecs))
        poss.append(torch.cat(pp))
    S = max(r.shape[0] for r in rows)
    d = rows[0].shape[1]
    mem = torch.zeros(len(rows), S, d)
    mask = torch.zeros(len(rows), S, dtype=torch.bool)
    pos = torch.zeros(len(rows), S, dtype=torch.long)
    for i, (r, p) in enumerate(zip(rows, poss)):
        mem[i, :r.shape[0]] = r
        mask[i, :r.shape[0]] = True
        pos[i, :r.shape[0]] = p
    return mem, mask, pos


def qa_batch(tok, items):
    """items: (question_text, answer_text). Returns ids, attention mask, labels (answer only)."""
    seqs, labs = [], []
    for q, a in items:
        qi = tok(q, add_special_tokens=False)["input_ids"]
        ai = tok(" " + a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        seqs.append(qi + ai)
        labs.append([-100] * len(qi) + ai)
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), tok.pad_token_id or tok.eos_token_id)
    att = torch.zeros(len(seqs), T, dtype=torch.long)
    lab = torch.full((len(seqs), T), -100)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        lab[i, :len(l)] = torch.tensor(l)
    return ids, att, lab


def sample_items(rng, pool, n, slots=4, gold_idx=None):
    """Each item: gold passage index, attribute, answer, slot list (gold + distractors shuffled)."""
    out = []
    for k in range(n):
        g = gold_idx[k] if gold_idx is not None else rng.randrange(len(pool))
        a, v = rng.choice(pool[g]["facts"])
        ds = []
        while len(ds) < slots - 1:
            c = rng.randrange(len(pool))
            if c != g and c not in ds:
                ds.append(c)
        sl = [g] + ds
        rng.shuffle(sl)
        out.append({"gold": g, "attr": a, "answer": v, "slots": sl, "distractors": ds})
    return out


@torch.no_grad()
def greedy(model, tok, prompts, max_new=16):
    outs = []
    for i, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"]
        g = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        outs.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return outs


def em(pred, gold):
    return pred.split()[0].rstrip(".,") == gold if pred.split() else False


# ---------------------------------------------------------------- commands

def cmd_encode(args):
    tok, model = load_model(args.threads)
    used = set()
    train = make_pool(args.n_train, 1, used)
    ev = make_pool(args.n_eval_pool, 2, used)
    t = time.time()
    tr_states = encode_states(tok, model, [p["text"] for p in train], args.layer)
    ev_states = encode_states(tok, model, [p["text"] for p in ev], args.layer)
    ev_twin = encode_states(tok, model, [p["twin_text"] for p in ev], args.layer)
    os.makedirs(CACHE, exist_ok=True)
    torch.save({"layer": args.layer, "train": train, "eval": ev, "train_states": tr_states,
                "eval_states": ev_states, "eval_twin_states": ev_twin},
               os.path.join(CACHE, f"pools_L{args.layer}.pt"))
    lens = [s.shape[0] for s in tr_states]
    print(json.dumps({"seconds": time.time() - t, "train": len(train), "eval": len(ev),
                      "tokens_per_passage_mean": sum(lens) / len(lens), "max": max(lens)}))


def load_pools(layer):
    return torch.load(os.path.join(CACHE, f"pools_L{layer}.pt"), weights_only=False)


@torch.no_grad()
def tf_exact(model, tok, qa):
    """Teacher-forced exact match: every answer token is the argmax, i.e. greedy decoding
    starts with exactly the answer. EOS is not scored (the untrained full-text baseline
    keeps talking after a correct answer). Uses reader.mem as set."""
    ids, att, lab = qa_batch(tok, qa)
    lg = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    lb = lab[:, 1:]
    m = (lb != -100) & (lb != tok.eos_token_id)
    hit = (lg.argmax(-1) == lb) | ~m
    return hit.all(-1).tolist(), ((hit & m).sum(-1).float() / m.sum(-1)).tolist()


def eval_reader(model, tok, reader, data, P, n, seed, n_greedy=6, slots=4):
    rng = random.Random(seed)
    ev, es, et = data["eval"], data["eval_states"], data["eval_twin_states"]
    items = sample_items(rng, ev, n, slots=slots, gold_idx=list(range(n)))
    # wrong: gold slot replaced by a passage from outside the first n, not already a slot
    wrong = {}
    for it in items:
        c = rng.randrange(n, len(ev))
        while c in it["slots"]:
            c = rng.randrange(n, len(ev))
        wrong[it["gold"]] = c
    twin_ans = lambda it: dict(ev[it["gold"]]["twin"])[it["attr"]]
    conds = {  # name -> (slot state tensors per item, answer per item)
        "memory": (lambda it: [es[i] for i in it["slots"]], lambda it: it["answer"]),
        "wrong_memory": (lambda it: [es[wrong[it["gold"]] if i == it["gold"] else i] for i in it["slots"]],
                         lambda it: it["answer"]),
        "counterfactual": (lambda it: [et[i] if i == it["gold"] else es[i] for i in it["slots"]], twin_ans),
        "counterfactual_says_original": (lambda it: [et[i] if i == it["gold"] else es[i] for i in it["slots"]],
                                         lambda it: it["answer"]),
        "no_memory": (None, lambda it: it["answer"]),
    }
    res, rows = {}, []
    for name, (slots_f, ans_f) in conds.items():
        hits, taccs = [], []
        for b in range(0, n, 16):
            chunk = items[b:b + 16]
            if slots_f is None:
                reader.mem = None
            else:
                flat, lists = [], []
                for it in chunk:
                    v = slots_f(it)
                    lists.append(list(range(len(flat), len(flat) + len(v))))
                    flat.extend(v)
                reader.mem = build_mem(lists, flat, P)
            h, t = tf_exact(model, tok, [(question(ev[it["gold"]]["sys"], it["attr"]), ans_f(it)) for it in chunk])
            hits += h
            taccs += t
            if b == 0 and name != "counterfactual_says_original":
                for k, it in enumerate(chunk[:n_greedy]):
                    if slots_f is not None:
                        full = reader.mem
                        reader.mem = tuple(x[k:k + 1] for x in full)
                    p = greedy(model, tok, [question(ev[it["gold"]]["sys"], it["attr"])])[0]
                    if slots_f is not None:
                        reader.mem = full
                    rows.append({"cond": name, "sys": ev[it["gold"]]["sys"], "attr": it["attr"],
                                 "gold": ans_f(it), "orig": it["answer"], "greedy": p, "tf_exact": h[k]})
        res[name] = {"exact": sum(hits) / n, "answer_tok_acc": sum(taccs) / n}
    reader.mem = None
    return res, rows


def cmd_train(args):
    tok, model = load_model(args.threads)
    data = load_pools(args.layer)
    d = model.config.hidden_size
    reader = Reader(d)
    attach(model, reader, args.layer)
    opt = torch.optim.AdamW(reader.parameters(), lr=args.lr, weight_decay=0.0)
    rng = random.Random(100 + args.P)
    tr, ts = data["train"], data["train_states"]
    tag = f"P{args.P if args.P else 'full'}" + ("" if args.slots == 4 else f"-S{args.slots}")
    out = os.path.join(HERE, "results", args.out, tag)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1, step / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        items = sample_items(rng, tr, args.bs, slots=args.slots)
        reader.mem = build_mem([it["slots"] for it in items], ts, args.P)
        ids, att, lab = qa_batch(tok, [(question(tr[it["gold"]]["sys"], it["attr"]), it["answer"]) for it in items])
        logits = model(input_ids=ids, attention_mask=att).logits
        lg, lb = logits[:, :-1], lab[:, 1:]
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            m = lb != -100
            tacc = ((lg.argmax(-1) == lb) & m).sum().item() / m.sum().item()
        rec = {"step": step, "loss": loss.item(), "tok_acc": tacc, "grad_norm": float(gn), "lr": lr,
               "sec": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == 1:
            print(tag, json.dumps(rec), flush=True)
    reader.mem = None
    res, rows = eval_reader(model, tok, reader, data, args.P, args.n_eval, seed=7, slots=args.slots)
    summ = {"P": args.P if args.P else "full", "slots": args.slots, "layer": args.layer, "steps": args.steps, "bs": args.bs,
            "lr": args.lr, "reader_params": sum(p.numel() for p in reader.parameters()),
            "payload_bytes_bf16_per_passage": None if args.P == 0 else args.P * d * 2,
            "train_seconds": time.time() - t0, "eval": res, "n_eval": args.n_eval}
    if args.P == 0:
        lens = [s.shape[0] for s in data["eval_states"]]
        summ["payload_bytes_bf16_per_passage"] = sum(lens) / len(lens) * d * 2
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "answers.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summ, indent=1))


def cmd_baseline(args):
    tok, model = load_model(args.threads)
    data = load_pools(args.layer)
    ev = data["eval"]
    rng = random.Random(7)
    items = sample_items(rng, ev, args.n_eval, gold_idx=list(range(args.n_eval)))
    res, rows = {}, []
    for name in ["full_text", "no_memory"]:
        def prompt(it):
            q = question(ev[it["gold"]]["sys"], it["attr"])
            if name == "full_text":
                q = "\n".join(ev[i]["text"] for i in it["slots"]) + "\n\n" + q
            return q
        hits, taccs = [], []
        for b in range(0, len(items), 16):
            h, t = tf_exact(model, tok, [(prompt(it), it["answer"]) for it in items[b:b + 16]])
            hits += h
            taccs += t
        for it in items[:6]:
            rows.append({"cond": name, "gold": it["answer"], "greedy": greedy(model, tok, [prompt(it)])[0]})
        res[name] = {"exact": sum(hits) / len(items), "answer_tok_acc": sum(taccs) / len(items)}
    out = os.path.join(HERE, "results", args.out, "baseline")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "answers.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "train", "baseline"])
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-eval-pool", type=int, default=1000)
    ap.add_argument("--P", type=int, default=1, help="vectors per passage; 0 = all token states")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="smoke")
    a = ap.parse_args()
    {"encode": cmd_encode, "train": cmd_train, "baseline": cmd_baseline}[a.cmd](a)
