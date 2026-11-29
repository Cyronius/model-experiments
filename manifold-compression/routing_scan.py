"""How much the routers' choices matter at each depth, and what experts are worth there.

The user, 2026-11-29: "more and smaller experts help more towards middle->late layers ... we should merge
early experts and drop half of them, or something ... you should measure how much random routing matters
in the beginning". The model is the own-text model (heal_knowledge's whole.pt): 96 experts of 128 neurons
a layer, the router's top 24 a token. Nothing is retrained, so every number is a lower bound for a model
healed with the change. KL: end-to-end from the dense model on the 100 eval documents.

  groups    for each group of four layers alone:
              random       24 experts picked at random for each token, the router ignored
              half kept    the 48 experts the router picked least on the eval documents are deleted;
                           the router's top 24 of the other 48 run
              merged       the experts joined in pairs into 48 experts of 256 neurons (the user: "merging them
                           into bigger experts, not destroying them by averaging the weights"): the two the
                           router most often picked together make a pair, a pair scores its members' summed
                           probability, and the top 12 pairs run (the same neurons a token as now)
              12 run       the router's top 12 (half the neurons)
              36 run       the router's top 36 (half again as many)
  combined  several depths at once, with the dev questions (60 a category):
              random routing in layers 0-7; half the experts deleted in layers 0-7; experts merged in
              pairs in layers 0-7; 12 run in layers 0-7 and 28 in layers 8-31 (the same total a token), its
              two halves alone, and the same shift with the early experts merged (6 pairs run).

    routing_scan.py groups --whole .../runs/own-text/whole.pt
    routing_scan.py combined --whole .../runs/own-text/whole.pt
"""
import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import heal_block as hb
import heal_block_check as hbc
import heal_knowledge as hk
import knowledge_data as kd
import mixer_scan as ms
import moe_carve as mc

OUT = kd.OUT / 'routing_scan'
GROUPS = [list(range(g, g + 4)) for g in range(0, 32, 4)]


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


class Random(nn.Module):
    """In place of a router: scores drawn at random, so the top k are k random experts for each token."""

    def __init__(self, experts, seed):
        super().__init__()
        self.experts, self.seed, self.gen = experts, seed, None

    def forward(self, x):
        if self.gen is None:
            self.gen = torch.Generator(device=x.device).manual_seed(self.seed)
        return torch.rand(x.shape[0], self.experts, device=x.device, generator=self.gen)


class Counting(nn.Module):
    """A router that also counts how often each expert is among its top k, and each two together."""

    def __init__(self, router, k, experts):
        super().__init__()
        self.router, self.k, self.counts = router, k, torch.zeros(experts, dtype=torch.long)
        self.together = torch.zeros(experts, experts)

    def forward(self, x):
        scores = self.router(x)
        chosen = mc.topmask(scores, self.k).float()
        self.counts += chosen.sum(0).long().cpu()
        self.together += (chosen.T @ chosen).cpu()
        return scores


def pairs_by_use(together):
    """Every expert paired with another, greedily by how often the router picked the two for one token."""
    n = len(together)
    t = together.clone().float()
    t.fill_diagonal_(-1)
    free, pairs = set(range(n)), []
    for idx in torch.argsort(t.flatten(), descending=True).tolist():
        a, b = divmod(idx, n)
        if a < b and a in free and b in free:
            pairs.append((a, b))
            free -= {a, b}
            if len(pairs) == n // 2:
                break
    return pairs


class Merged(nn.Module):
    """A router over experts merged in pairs: a pair's score is the log of its members' summed
    probability, and each member carries its pair's score, so the top 2k experts are the top k pairs."""

    def __init__(self, router, pairs, experts):
        super().__init__()
        self.router = router
        self.a = torch.tensor([a for a, _ in pairs])
        self.b = torch.tensor([b for _, b in pairs])
        pair_of = torch.zeros(experts, dtype=torch.long)
        for j, (a, b) in enumerate(pairs):
            pair_of[a] = pair_of[b] = j
        self.pair_of = pair_of

    def forward(self, x):
        logp = self.router(x).float().log_softmax(-1)
        a, b, pair_of = self.a.to(x.device), self.b.to(x.device), self.pair_of.to(x.device)
        pair = torch.logsumexp(torch.stack([logp[:, a], logp[:, b]], -1), -1)
        return pair[:, pair_of]


class Kept(nn.Module):
    """A router that can only pick the kept experts (the others are deleted)."""

    def __init__(self, router, keep):
        super().__init__()
        self.router, self.keep = router, keep

    def forward(self, x):
        return self.router(x).masked_fill(~self.keep.to(x.device), float('-inf'))


@contextmanager
def routed(slim, routers=None, top_k=None):
    """Layers' routers replaced ({layer: module}) and experts a token changed ({layer: k}), then restored."""
    routers, top_k = routers or {}, top_k or {}
    saved_r = {i: slim.routers[i] for i in routers}
    saved_k = slim.s['K'] if not isinstance(slim.s['K'], list) else list(slim.s['K'])
    for i, r in routers.items():
        slim.routers[i] = r
    hb.set_top_k(slim, [], 0)                       # makes K a list by depth
    for i, k in top_k.items():
        slim.s['K'][i] = int(k)
    try:
        yield
    finally:
        for i, r in saved_r.items():
            slim.routers[i] = r
        slim.s['K'] = saved_k


def least_used_dropped(slim, counts, layers, fraction=0.5):
    """{layer: Kept router} deleting each layer's least-picked fraction of experts."""
    out = {}
    for i in layers:
        n = len(counts[i])
        keep = torch.ones(n, dtype=torch.bool)
        keep[torch.argsort(counts[i])[:round(fraction * n)]] = False
        out[i] = Kept(slim.routers[i], keep)
    return out


def build(args):
    """The model with whole.pt's copies in, its eval documents, and the dense model's states of them."""
    model, slim, docs, _ = hb.setup(args)
    pieces, gone = hk.load_whole(model, slim, args.whole, mc.DEVICE)
    block = hb.Pieces(model, slim, pieces)
    docs = ms.same_length(docs)
    dense = ms.dense_states(model, slim, docs, args.batch)
    return model, slim, block, docs, dense


def usage(model, slim, block, docs, dense, batch):
    """(the unchanged model's KL, {layer: how often each expert was picked}) on the eval documents."""
    experts = slim.s['experts']
    counting = {i: Counting(slim.routers[i], mc.at(slim.s, 'K', i), experts) for i in range(len(slim.routers))}
    with routed(slim, counting):
        base = ms.carve_kl(model, block, docs, dense, batch)
    return base, {i: c.counts for i, c in counting.items()}, {i: c.together for i, c in counting.items()}


def merged_routers(slim, together, layers):
    return {i: Merged(slim.routers[i], pairs_by_use(together[i]), slim.s['experts']) for i in layers}


def stage_groups(args):
    model, slim, block, docs, dense = build(args)
    base, counts, together = usage(model, slim, block, docs, dense, args.batch)
    last = json.loads((args.whole.parent / 'run.json').read_text())['checks'][-1]['kl']['kl']
    log(f"unchanged: KL {base['kl']:.4f} (the training run's last check: {last:.4f})")
    if abs(base['kl'] - last) > 0.01:
        raise RuntimeError('The rebuilt model does not reproduce its training run')
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({'counts': counts, 'together': together}, OUT / 'usage.pt')
    path = OUT / 'groups.json'
    out = json.loads(path.read_text()) if path.exists() else {'baseline': base, 'groups': {}}
    out['usage'] = {str(i): {'never': int((c == 0).sum()), 'share_of_top_half': float(c.sort().values[len(c) // 2:].sum() / c.sum())}
                    for i, c in counts.items()}
    experts = slim.s['experts']
    for layers in GROUPS:
        name = f'{layers[0]}-{layers[-1]}'
        row = out['groups'].setdefault(name, {})
        arms = {'random': dict(routers={i: Random(experts, 26112900 + i) for i in layers}),
                'half kept': dict(routers=least_used_dropped(slim, counts, layers)),
                'merged': dict(routers=merged_routers(slim, together, layers)),
                '12 run': dict(top_k={i: 12 for i in layers}),
                '36 run': dict(top_k={i: 36 for i in layers})}
        for arm, change in arms.items():
            if arm in row:
                continue
            with routed(slim, **change):
                e = ms.carve_kl(model, block, docs, dense, args.batch)
            row[arm] = {'kl': e['kl'], 'change': e['kl'] - base['kl']}
            log(f"layers {name}, {arm}: KL {e['kl']:.4f} ({e['kl'] - base['kl']:+.4f})")
            path.write_text(json.dumps(out, indent=1))


def stage_combined(args):
    rules = json.loads(hbc.BENCH_RULES.read_text())
    model, slim, block, docs, dense = build(args)
    saved = torch.load(OUT / 'usage.pt')
    counts, together = saved['counts'], saved['together']
    base = json.loads((OUT / 'groups.json').read_text())['baseline']
    rows = hk.dev_rows(args.dev_cap)
    refs = hk.reference_accuracy(rows, 'whole-pieces4-375steps')
    experts = slim.s['experts']
    early, rest = list(range(0, 8)), list(range(8, 32))
    configs = {
        'unchanged': {},
        'random routing in layers 0-7': dict(routers={i: Random(experts, 26112900 + i) for i in early}),
        'half the experts deleted in layers 0-7': dict(routers=least_used_dropped(slim, counts, early)),
        'experts merged in pairs in layers 0-7': dict(routers=merged_routers(slim, together, early)),
        '12 run in layers 0-7, 28 in layers 8-31': dict(top_k={**{i: 12 for i in early}, **{i: 28 for i in rest}}),
        'merged pairs in layers 0-7 with 6 pairs run, 28 run in layers 8-31': dict(
            routers=merged_routers(slim, together, early), top_k={**{i: 12 for i in early}, **{i: 28 for i in rest}}),
        '12 run in layers 0-7': dict(top_k={i: 12 for i in early}),
        '28 run in layers 8-31': dict(top_k={i: 28 for i in rest}),
    }
    path = OUT / 'combined.json'
    out = json.loads(path.read_text()) if path.exists() else {'dev_rows': len(rows), 'refs': refs, 'configs': {}}
    for name, change in configs.items():
        if name in out['configs']:
            continue
        with routed(slim, **change):
            e = ms.carve_kl(model, block, docs, dense, args.batch)
            with hbc.Student(block):
                logprobs = hk.score(model, rows, rules['batch_tokens'])
        acc = {c: v['accuracy'] for c, v in hk.by_category(rows, hk.right(rows, logprobs)).items()}
        out['configs'][name] = {'kl': e['kl'], 'change': e['kl'] - base['kl'], 'dev': acc,
                                'dev_mean': float(np.mean(list(acc.values())))}
        log(f"{name}: KL {e['kl']:.4f} ({e['kl'] - base['kl']:+.4f}), dev mean {out['configs'][name]['dev_mean']:.3f}")
        path.write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['groups', 'combined'])
    ap.add_argument('--whole', type=Path, required=True)
    ap.add_argument('--batch', type=int, default=10)
    ap.add_argument('--dev-cap', type=int, default=60)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    mc.DEVICE = args.device
    {'groups': stage_groups, 'combined': stage_combined}[args.stage](args)


if __name__ == '__main__':
    main()
