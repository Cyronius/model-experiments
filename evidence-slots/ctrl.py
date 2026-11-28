"""Zero-training control: read slot passages through the model's OWN frozen attention.

For each selected layer l, every slot passage's residual states entering layer l
(computed by running the frozen model on that passage alone) become extra
keys/values for layer l's self-attention, via the frozen input_layernorm,
k_proj and v_proj. Memory keys get RoPE positions -M..-1, as if the slots were
prepended to the question. Nothing is trained.

With all layers and full states, this is "each passage encoded separately, then
attended", close to the full-text prompt. Shrinking the layer set and pooling
states into P vectors per passage shows where reading breaks.

Same eval items, conditions and seed as run.py's eval.
"""
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
from transformers.models.granitemoe.modeling_granitemoe import apply_rotary_pos_emb

import run as R

MEM = {}  # layer -> (k [B,kvh,M,hd] roped, v [B,kvh,M,hd], mask [B,M])


def patch(model):
    for layer in model.model.layers:
        att = layer.self_attn
        att._orig_forward = att.forward

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None,
                _att=att, **kw):
            if _att.layer_idx not in MEM:
                return _att._orig_forward(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
            B, T, _ = hidden_states.shape
            hs = (B, T, -1, _att.head_dim)
            q = _att.q_proj(hidden_states).view(hs).transpose(1, 2)
            k = _att.k_proj(hidden_states).view(hs).transpose(1, 2)
            v = _att.v_proj(hidden_states).view(hs).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            mk, mv, mm = MEM[_att.layer_idx]
            K = torch.cat([mk, k], 2)
            V = torch.cat([mv, v], 2)
            M = mk.shape[2]
            causal = torch.ones(T, T, dtype=torch.bool).tril()
            mask = torch.cat([mm[:, None, None, :].expand(B, 1, T, M),
                              causal[None, None].expand(B, 1, T, T)], -1)
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=_att.scaling, enable_gqa=True)
            o = o.transpose(1, 2).reshape(B, T, -1)
            return _att.o_proj(o), None
        att.forward = fwd


@torch.no_grad()
def encode_all_layers(tok, model, texts, bs=32):
    """Per text: tensor [L, T, d] of residual states entering each layer (bf16)."""
    out = []
    tok.padding_side = "right"  # left padding would shift the passage's RoPE positions
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding=True)
        hs = model.model(**b, output_hidden_states=True, use_cache=False).hidden_states
        H = torch.stack(hs[:-1], 1)  # [B, L, T, d]; hs[l] is the input to layer l
        for j in range(H.shape[0]):
            idx = b["attention_mask"][j].nonzero().squeeze(-1)
            out.append(H[j][:, idx].to(torch.bfloat16).clone())
    return out


@torch.no_grad()
def set_memory(model, slot_states, layers, P):
    """slot_states: list (batch) of lists (slots) of [L, T, d]."""
    MEM.clear()
    B = len(slot_states)
    for l in layers:
        layer = model.model.layers[l]
        rows = []
        for slots in slot_states:
            rows.append(torch.cat([R.pool_states(s[l], P).float() for s in slots]))
        M = max(r.shape[0] for r in rows)
        d = rows[0].shape[1]
        x = torch.zeros(B, M, d)
        mm = torch.zeros(B, M, dtype=torch.bool)
        for i, r in enumerate(rows):
            # right-align so every row's memory ends at position -1, like a prepended prompt
            x[i, M - r.shape[0]:] = r
            mm[i, M - r.shape[0]:] = True
        xn = layer.input_layernorm(x)
        att = layer.self_attn
        k = att.k_proj(xn).view(B, M, -1, att.head_dim).transpose(1, 2)
        v = att.v_proj(xn).view(B, M, -1, att.head_dim).transpose(1, 2)
        pos = torch.arange(-M, 0)[None].expand(B, M)
        cos, sin = model.model.rotary_emb(x, pos)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        MEM[l] = (k, v, mm)


def vtype(code):
    return "hex" if code.startswith("0x") else ("letters" if "_" in code else "words")


@torch.no_grad()
def greedy_nocache(model, tok, prompt, n=16):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    out = []
    for _ in range(n):
        nxt = model(input_ids=ids, use_cache=False).logits[0, -1].argmax().item()
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return tok.decode(out).strip().split("\n")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--out", default="ctrl-20261125")
    a = ap.parse_args()
    tok, model = R.load_model(a.threads)
    patch(model)
    data = R.load_pools(a.layer)
    ev = data["eval"]
    n = a.n_eval
    rng = random.Random(7)  # identical item draw to run.py eval_reader
    items = R.sample_items(rng, ev, n, slots=4, gold_idx=list(range(n)))
    wrong = {}
    for it in items:
        c = rng.randrange(n, len(ev))
        while c in it["slots"]:
            c = rng.randrange(n, len(ev))
        wrong[it["gold"]] = c

    need = sorted({i for it in items for i in it["slots"]} | set(wrong.values()))
    t = time.time()
    st = dict(zip(need, encode_all_layers(tok, model, [ev[i]["text"] for i in need])))
    tw = dict(zip(range(n), encode_all_layers(tok, model, [ev[i]["twin_text"] for i in range(n)])))
    print(f"encoded {len(need)} passages + {n} twins in {time.time() - t:.0f}s", flush=True)

    NL = model.config.num_hidden_layers
    layer_sets = {"all": list(range(NL)), "early": list(range(0, 12)), "mid": list(range(6, 18)),
                  "late": list(range(12, NL)), "L12": [12]}
    Ps = [0, 16, 4, 1]
    twin_ans = lambda it: dict(ev[it["gold"]]["twin"])[it["attr"]]
    conds = {
        "memory": (lambda it: [st[i] for i in it["slots"]], lambda it: it["answer"]),
        "wrong_memory": (lambda it: [st[wrong[it["gold"]] if i == it["gold"] else i] for i in it["slots"]],
                         lambda it: it["answer"]),
        "counterfactual": (lambda it: [tw[i] if i == it["gold"] else st[i] for i in it["slots"]], twin_ans),
        "counterfactual_says_original": (lambda it: [tw[i] if i == it["gold"] else st[i] for i in it["slots"]],
                                         lambda it: it["answer"]),
    }
    out = os.path.join(R.HERE, "results", a.out)
    os.makedirs(out, exist_ok=True)
    results, samples = [], []
    for ls_name, ls in layer_sets.items():
        for P in (Ps if ls_name == "all" else [0]):
            row = {"layers": ls_name, "P": P if P else "full"}
            for cname, (slots_f, ans_f) in conds.items():
                hits, by = [], {}
                for b in range(0, n, 16):
                    chunk = items[b:b + 16]
                    set_memory(model, [slots_f(it) for it in chunk], ls, P)
                    h, _ = R.tf_exact(model, tok, [(R.question(ev[it["gold"]]["sys"], it["attr"]), ans_f(it))
                                                    for it in chunk])
                    for it, x in zip(chunk, h):
                        hits.append(x)
                        by.setdefault(vtype(it["answer"]), []).append(x)
                    if b == 0 and cname == "memory" and P in (0, 1):
                        for k, it in enumerate(chunk[:4]):
                            set_memory(model, [slots_f(it)], ls, P)
                            samples.append({"layers": ls_name, "P": row["P"], "gold": it["answer"],
                                            "greedy": greedy_nocache(model, tok, R.question(ev[it["gold"]]["sys"], it["attr"]))})
                row[cname] = sum(hits) / n
                if cname == "memory":
                    row["memory_by_type"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())}
            MEM.clear()
            results.append(row)
            print(json.dumps(row), flush=True)
    json.dump(results, open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "samples.jsonl"), "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
