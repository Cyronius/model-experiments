"""Which token mixers the carve can lose.

The user, 2026-11-29: the carve runs every mixer (24 DeltaNet blocks, 1.62B parameters; 8 full-attention
blocks, 0.47B) plus a quarter of the MLPs, 3.3B active parameters a token against Qwen3.5-2B's 1.4B, and
still scores below the 2B. Idea: drop some DeltaNet blocks ("3 to 1 or even 2 to 1") and spend the savings
on more MLP experts. "ok measure it."

A skipped block's mixer outputs zero (the layer keeps its MLP), with no retraining, so every number is a
lower bound for a model healed without the block. The model is whole-pieces4-375steps (its pieces).

  single      each of the 32 layers' mixers skipped alone: end-to-end KL from the dense model on the 100
              eval documents (the unskipped carve reproduces its last piece's KL first).
  cumulative  the k cheapest DeltaNet blocks skipped together (k = 4, 8, 12, 16) and "one a group" (the
              cheapest DeltaNet block of each group of four layers: the 2-to-1 pattern): KL and the dev
              questions (60 a category), beside the unskipped carve, the 2B and the 9B on the same questions.

    mixer_scan.py single --pieces p1/block.pt ...
    mixer_scan.py cumulative --pieces p1/block.pt ...
"""
import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import heal_block_check as hbc
import heal_knowledge as hk
import knowledge_data as kd
import moe_carve as mc
from h0_mlp_probe import token_kl

OUT = kd.OUT / 'mixer_scan'


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def mixer(layer):
    """(the layer's token mixer, its kind)."""
    if hasattr(layer, 'linear_attn'):
        return layer.linear_attn, 'deltanet'
    return layer.self_attn, 'attention'


@contextmanager
def skipped(copies, layers):
    """The mixers of these layers (of the student's copies) output zero."""
    def zero(module, args, kwargs, output):
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]),) + tuple(output[1:])
        return torch.zeros_like(output)

    hooks = [mixer(copies[i])[0].register_forward_hook(zero, with_kwargs=True) for i in layers]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def dense_states(model, slim, docs, batch):
    """The dense model's final hidden states of each batch of documents (kept for every measurement)."""
    slim.on = False
    out = []
    for b in range(0, len(docs), batch):
        ids = torch.tensor([d['input_ids'] for d in docs[b:b + batch]], device=mc.DEVICE)
        out.append(model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1])
    return out


@torch.no_grad()
def carve_kl(model, block, docs, dense, batch, chunk=256):
    """end_to_end's number (mean over domains of the documents' mean token KL), from saved dense states."""
    head, by = model.lm_head, {}
    with hbc.Student(block):
        for n, b in enumerate(range(0, len(docs), batch)):
            part = docs[b:b + batch]
            ids = torch.tensor([d['input_ids'] for d in part], device=mc.DEVICE)
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
            for j, doc in enumerate(part):
                kl = torch.cat([token_kl(head(dense[n][j, c:c + chunk].to(head.weight.dtype)),
                                         head(h[j, c:c + chunk].to(head.weight.dtype)))
                                for c in range(0, h.shape[1], chunk)])
                by.setdefault(doc['domain'], []).append(float(kl.mean()))
    domains = {d: float(np.mean(v)) for d, v in sorted(by.items())}
    return {'kl': float(np.mean(list(domains.values()))), 'by_domain': domains}


def same_length(docs):
    if len({len(d['input_ids']) for d in docs}) != 1:
        raise ValueError('The eval documents must share one length to batch')
    return docs


def stage_single(args):
    model, slim, block, record = hbc.build(args)
    copies = dict(block.prefix)
    docs = same_length(block.docs)
    dense = dense_states(model, slim, docs, args.batch)
    base = carve_kl(model, block, docs, dense, args.batch)
    log(f"unskipped: KL {base['kl']:.4f} (end_to_end: {record['kl']['kl']:.4f})")
    if abs(base['kl'] - record['kl']['kl']) > 0.005:
        raise RuntimeError('carve_kl does not reproduce end_to_end')
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'single.json'
    out = json.loads(path.read_text()) if path.exists() else {'baseline': base, 'layers': {}}
    for i in sorted(copies):
        if str(i) in out['layers']:
            continue
        kind = mixer(copies[i])[1]
        with skipped(copies, [i]):
            e = carve_kl(model, block, docs, dense, args.batch)
        out['layers'][str(i)] = {'kind': kind, 'kl': e['kl'], 'rise': e['kl'] - base['kl'], 'by_domain': e['by_domain']}
        log(f"layer {i} ({kind}) skipped: KL {e['kl']:.4f} (+{e['kl'] - base['kl']:.4f})")
        path.write_text(json.dumps(out, indent=1))


def cheapest(single, k):
    """The k DeltaNet layers whose single skip raises the KL least."""
    rows = sorted((v['rise'], int(i)) for i, v in single['layers'].items() if v['kind'] == 'deltanet')
    return sorted(i for _, i in rows[:k])


def one_a_group(single, group=4):
    """The cheapest DeltaNet layer of each group of four layers (3 DeltaNet + 1 attention -> 2 + 1)."""
    layers = {int(i): v for i, v in single['layers'].items()}
    out = []
    for g in range(0, len(layers), group):
        rows = [(layers[i]['rise'], i) for i in range(g, g + group) if layers[i]['kind'] == 'deltanet']
        out.append(min(rows)[1])
    return out


def stage_cumulative(args):
    single = json.loads((OUT / 'single.json').read_text())
    if len(single['layers']) != 32:
        raise RuntimeError('single is not finished')
    rules = json.loads(hbc.BENCH_RULES.read_text())
    model, slim, block, _ = hbc.build(args)
    copies = dict(block.prefix)
    docs = same_length(block.docs)
    dense = dense_states(model, slim, docs, args.batch)
    rows = hk.dev_rows(args.dev_cap)
    refs = hk.reference_accuracy(rows, args.start)
    path = OUT / 'cumulative.json'
    out = json.loads(path.read_text()) if path.exists() else {'dev_rows': len(rows), 'refs': refs, 'configs': {}}
    configs = {f'cheapest {k}': cheapest(single, k) for k in (4, 8, 12, 16)}
    configs['one a group (2 to 1)'] = one_a_group(single)
    for name, layers in configs.items():
        if name in out['configs']:
            continue
        with skipped(copies, layers):
            e = carve_kl(model, block, docs, dense, args.batch)
            with hbc.Student(block):
                logprobs = hk.score(model, rows, rules['batch_tokens'])
        acc = {c: v['accuracy'] for c, v in hk.by_category(rows, hk.right(rows, logprobs)).items()}
        out['configs'][name] = {'layers': layers, 'saved_parameters': sum(p.numel() for i in layers
                                                                         for p in mixer(copies[i])[0].parameters()),
                                'kl': e['kl'], 'rise': e['kl'] - single['baseline']['kl'], 'dev': acc,
                                'dev_mean': float(np.mean(list(acc.values())))}
        log(f"{name} {layers}: KL {e['kl']:.4f} (+{e['kl'] - single['baseline']['kl']:.4f}), dev mean "
            f"{out['configs'][name]['dev_mean']:.3f} (unskipped {np.mean(list(refs[args.start].values())):.3f}, "
            f"2B {np.mean(list(refs['qwen3.5-2b'].values())):.3f})")
        path.write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['single', 'cumulative'])
    ap.add_argument('--pieces', nargs='+', type=Path, required=True)
    ap.add_argument('--start', default='whole-pieces4-375steps')
    ap.add_argument('--batch', type=int, default=10, help='eval documents a forward pass')
    ap.add_argument('--dev-cap', type=int, default=60)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    mc.DEVICE = args.device
    {'single': stage_single, 'cumulative': stage_cumulative}[args.stage](args)


if __name__ == '__main__':
    main()
