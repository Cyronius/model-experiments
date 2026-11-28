"""Compact payload -> pseudo-token states, read by the frozen model's own attention.

ctrl.py showed that the frozen model reads slot notes through its own late-layer
attention when given per-token states (0.30 exact), but not when the states are
pooled to 16 or fewer vectors (0). Here a small trained "writer" expands the
compact payload (P mean-pooled layer-12 vectors per note) into m pseudo-token
states for each late layer. Those are fed as extra keys/values through the
frozen norm/k/v projections, exactly as in ctrl.py. Only the writer trains.
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.granitemoe.modeling_granitemoe import apply_rotary_pos_emb

import run as R
import ctrl as C


class Writer(nn.Module):
    def __init__(self, d, P, m, layers, rank=64):
        super().__init__()
        self.layers = layers
        # P payload vectors -> m pseudo tokens; starts as a copy (pseudo token i = payload chunk i*P//m),
        # i.e. the harmless zero-shot pooled case, rather than random states that derail the model
        mix = torch.zeros(m, P)
        mix[torch.arange(m), torch.arange(m) * P // m] = 1.0
        self.mix = nn.Parameter(mix)
        self.pos = nn.Parameter(torch.zeros(m, d))
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.lemb = nn.Parameter(torch.zeros(len(layers), d))
        self.down = nn.Parameter(torch.randn(len(layers), d, rank) / math.sqrt(d))
        self.up = nn.Parameter(torch.zeros(len(layers), rank, d))

    def forward(self, c):
        """c: [N, P, d] payload -> {layer: [N, m, d]} pseudo-token residual states."""
        z = torch.einsum("mp,npd->nmd", self.mix, c) + self.pos
        z = z + self.mlp(z)
        out = {}
        for i, l in enumerate(self.layers):
            out[l] = z + self.lemb[i] + (z @ self.down[i]) @ self.up[i]
        return out


def set_memory_grad(model, writer, payloads):
    """payloads: [B, S, P, d] (S slots). Fills ctrl.MEM with differentiable K/V."""
    C.MEM.clear()
    B, S, P, d = payloads.shape
    xs = writer(payloads.reshape(B * S, P, d))
    for l, x in xs.items():
        m = x.shape[1]
        x = x.reshape(B, S * m, d)
        M = S * m
        layer = model.model.layers[l]
        att = layer.self_attn
        xn = layer.input_layernorm(x)
        k = att.k_proj(xn).view(B, M, -1, att.head_dim).transpose(1, 2)
        v = att.v_proj(xn).view(B, M, -1, att.head_dim).transpose(1, 2)
        pos = torch.arange(-M, 0)[None].expand(B, M)
        cos, sin = model.model.rotary_emb(x, pos)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        C.MEM[l] = (k, v, torch.ones(B, M, dtype=torch.bool))


def hard_negatives(rng, pool, items, frac, by_attr):
    """Like similarity search: with probability frac, the 3 distractors all contain the asked attribute."""
    for it in items:
        if rng.random() >= frac:
            continue
        cands = by_attr[it["attr"]]
        ds = []
        while len(ds) < len(it["slots"]) - 1:
            c = rng.choice(cands)
            if c != it["gold"] and c not in ds:
                ds.append(c)
        sl = [it["gold"]] + ds
        rng.shuffle(sl)
        it["slots"], it["distractors"] = sl, ds


def payload(states_list, P):
    return torch.stack([torch.stack([R.pool_states(s, P).float() for s in slots]) for slots in states_list])


def evaluate(model, tok, writer, data, a, final=False):
    ev, es, et = data["eval"], data["eval_states"], data["eval_twin_states"]
    writer.eval()
    n = a.n_eval
    rng = random.Random(7)
    items = R.sample_items(rng, ev, n, slots=4, gold_idx=list(range(n)))
    wrong = {}
    for it in items:
        c = rng.randrange(n, len(ev))
        while c in it["slots"]:
            c = rng.randrange(n, len(ev))
        wrong[it["gold"]] = c
    twin_ans = lambda it: dict(ev[it["gold"]]["twin"])[it["attr"]]
    conds = {
        "memory": (lambda it: [es[i] for i in it["slots"]], lambda it: it["answer"]),
        "wrong_memory": (lambda it: [es[wrong[it["gold"]] if i == it["gold"] else i] for i in it["slots"]],
                         lambda it: it["answer"]),
        "counterfactual": (lambda it: [et[i] if i == it["gold"] else es[i] for i in it["slots"]], twin_ans),
        "counterfactual_says_original": (lambda it: [et[i] if i == it["gold"] else es[i] for i in it["slots"]],
                                         lambda it: it["answer"]),
    }
    res = {"P": a.P, "m": a.m, "steps": a.steps, "writer_params": sum(p.numel() for p in writer.parameters()),
           "payload_bytes_bf16_per_note": a.P * model.config.hidden_size * 2}
    samples = []
    with torch.no_grad():
        for cname, (slots_f, ans_f) in conds.items():
            hits, by = [], {}
            for b in range(0, n, 16):
                chunk = items[b:b + 16]
                set_memory_grad(model, writer, payload([slots_f(it) for it in chunk], a.P))
                h, _ = R.tf_exact(model, tok, [(R.question(ev[it["gold"]]["sys"], it["attr"]), ans_f(it)) for it in chunk])
                for it, x in zip(chunk, h):
                    hits.append(x)
                    by.setdefault(C.vtype(it["answer"]), []).append(x)
                if final and b == 0 and cname in ("memory", "counterfactual"):
                    for it in chunk[:8]:
                        set_memory_grad(model, writer, payload([slots_f(it)], a.P))
                        samples.append({"cond": cname, "gold": ans_f(it),
                                        "greedy": C.greedy_nocache(model, tok, R.question(ev[it["gold"]]["sys"], it["attr"]))})
            res[cname] = sum(hits) / n
            if cname == "memory":
                res["memory_by_type"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())}
    C.MEM.clear()
    writer.train()
    if final:
        out = os.path.join(R.HERE, "results", a.out, f"P{a.P}-m{a.m}")
        with open(os.path.join(out, "samples.jsonl"), "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--out", default="expand-20261125")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--hard", type=float, default=0.0, help="fraction of batches items with attribute-sharing distractors")
    ap.add_argument("--init", default="", help="writer checkpoint to start from")
    a = ap.parse_args()
    tok, model = R.load_model(a.threads)
    C.patch(model)
    data = R.load_pools(12)
    tr, ts = data["train"], data["train_states"]
    ev, es, et = data["eval"], data["eval_states"], data["eval_twin_states"]
    layers = list(range(12, model.config.num_hidden_layers))
    writer = Writer(model.config.hidden_size, a.P, a.m, layers)
    if a.init:
        writer.load_state_dict(torch.load(a.init))
    by_attr = {}
    for i, p in enumerate(tr):
        for attr, _ in p["facts"]:
            by_attr.setdefault(attr, []).append(i)
    opt = torch.optim.AdamW(writer.parameters(), lr=a.lr, weight_decay=0.0)
    tag = f"P{a.P}-m{a.m}"
    out = os.path.join(R.HERE, "results", a.out, tag)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    rng = random.Random(200 + a.P)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1, step / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        items = R.sample_items(rng, tr, a.bs)
        if a.hard > 0:
            hard_negatives(rng, tr, items, a.hard, by_attr)
        set_memory_grad(model, writer, payload([[ts[i] for i in it["slots"]] for it in items], a.P))
        ids, att, lab = R.qa_batch(tok, [(R.question(tr[it["gold"]]["sys"], it["attr"]), it["answer"]) for it in items])
        lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1]
        lb = lab[:, 1:]
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            mk = lb != -100
            tacc = ((lg.argmax(-1) == lb) & mk).sum().item() / mk.sum().item()
        rec = {"step": step, "loss": loss.item(), "tok_acc": tacc, "grad_norm": float(gn), "sec": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 25 == 0 or step == 1:
            print(tag, json.dumps(rec), flush=True)
        if a.eval_every and step % a.eval_every == 0 and step < a.steps:
            C.MEM.clear()
            r = evaluate(model, tok, writer, data, a)
            r["step"] = step
            log.write(json.dumps({"eval": r}) + "\n")
            log.flush()
            print(tag, "EVAL", json.dumps(r), flush=True)
            torch.save(writer.state_dict(), os.path.join(R.CACHE, f"writer-{a.out}-{tag}.pt"))
    C.MEM.clear()
    res = evaluate(model, tok, writer, data, a, final=True)
    res["train_seconds"] = time.time() - t0
    torch.save(writer.state_dict(), os.path.join(R.CACHE, f"writer-{a.out}-{tag}.pt"))
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
