import torch

import heal_block as hb
import moe_carve as mc
import routing_scan as rs
import slim_heal as sh
from test_moe_carve import BUDGET, fake_sets
from test_slim_batch import ids, tiny_qwen


def carve():
    torch.manual_seed(0)
    model = tiny_qwen(layers=4)
    s = fake_sets(model)[BUDGET]
    routers = [torch.nn.Linear(model.config.hidden_size, s['experts']) for _ in model.model.layers]
    return model, sh.Slim(model, s, routers, {}, 0, 1)


def picks(slim, i, x):
    return mc.topmask(slim.routers[i](x), mc.at(slim.s, 'K', i))


def test_routers_and_expert_counts_change_inside_the_context_and_come_back():
    model, slim = carve()
    experts, k = slim.s['experts'], mc.at(slim.s, 'K', 1)
    x = torch.randn(50, model.config.hidden_size)
    original, before, saved_k = slim.routers[1], picks(slim, 1, x), slim.s['K']
    with rs.routed(slim, {1: rs.Random(experts, 7)}, {2: k + 1}):
        a = picks(slim, 1, x)
        assert a.sum(-1).eq(k).all() and not torch.equal(a, before)
        assert not torch.equal(picks(slim, 1, x), a)                   # new draws for every call
        assert mc.at(slim.s, 'K', 2) == k + 1 and mc.at(slim.s, 'K', 1) == k
    assert slim.routers[1] is original and slim.s['K'] == saved_k and torch.equal(picks(slim, 1, x), before)


def test_counting_and_deleting_the_least_used_half():
    model, slim = carve()
    experts, k = slim.s['experts'], mc.at(slim.s, 'K', 0)
    x = torch.randn(200, model.config.hidden_size)
    counting = rs.Counting(slim.routers[0], k, experts)
    with rs.routed(slim, {0: counting}):
        picks(slim, 0, x)
    assert int(counting.counts.sum()) == 200 * k
    kept = rs.least_used_dropped(slim, {0: counting.counts}, [0])[0]
    assert int(kept.keep.sum()) == experts - round(0.5 * experts)
    assert counting.counts[kept.keep].min() >= counting.counts[~kept.keep].max()
    if int(kept.keep.sum()) >= k:
        with rs.routed(slim, {0: kept}):
            chosen = picks(slim, 0, x)
        assert not chosen[:, ~kept.keep].any() and chosen.sum(-1).eq(k).all()


def test_merged_experts_are_picked_as_whole_pairs_of_the_most_co_picked():
    together = torch.tensor([[9., 1., 8., 0.], [1., 9., 0., 2.], [8., 0., 9., 1.], [0., 2., 1., 9.]])
    assert rs.pairs_by_use(together) == [(0, 2), (1, 3)]
    torch.manual_seed(1)
    router = torch.nn.Linear(6, 8)
    pairs = [(0, 5), (1, 2), (3, 7), (4, 6)]
    merged = rs.Merged(router, pairs, 8)
    x = torch.randn(40, 6)
    scores = merged(x)
    chosen = mc.topmask(scores, 4)                                # 2 pairs of the 4
    for a, b in pairs:
        assert torch.equal(chosen[:, a], chosen[:, b])            # both members or neither
        assert torch.equal(scores[:, a], scores[:, b])
    p = router(x).softmax(-1)
    mass = torch.stack([p[:, a] + p[:, b] for a, b in pairs], -1)
    best = mass.argmax(-1)
    assert all(chosen[n, pairs[int(best[n])][0]] for n in range(40))   # the heaviest pair always runs
