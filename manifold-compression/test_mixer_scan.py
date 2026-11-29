import torch

import heal_block as hb
import mixer_scan as ms
import moe_carve as mc
import slim_heal as sh
from test_moe_carve import BUDGET, fake_sets
from test_slim_batch import ids, tiny_qwen


def carve(layers=8):
    torch.manual_seed(0)
    model = tiny_qwen(layers=layers)
    s = fake_sets(model)[BUDGET]
    routers = [torch.nn.Linear(model.config.hidden_size, s['experts']) for _ in model.model.layers]
    slim = sh.Slim(model, s, routers, {}, 0, 1)
    pieces = [(i, hb.copy_layer(model, slim, i).requires_grad_(False)) for i in range(layers)]
    block = hb.Pieces(model, slim, pieces)
    block.autocast = False
    return model, slim, block


def docs(n=6):
    return [{'input_ids': ids(k, length=24), 'domain': 'ab'[k % 2]} for k in range(n)]


def test_carve_kl_from_saved_dense_states_is_end_to_end(monkeypatch):
    monkeypatch.setattr(mc, 'DEVICE', 'cpu')
    model, slim, block = carve()
    d = docs()

    class Plain:        # heal_block_check.Student without the bf16 autocast, as end_to_end runs with autocast off
        def __init__(self, b):
            self.b = b

        def __enter__(self):
            self.b.swap(True)
            self.b.slim.on = True

        def __exit__(self, *exc):
            self.b.slim.on = False
            self.b.swap(False)

    monkeypatch.setattr(ms.hbc, 'Student', Plain)
    dense = ms.dense_states(model, slim, d, batch=3)
    got = ms.carve_kl(model, block, d, dense, batch=3, chunk=7)
    want = hb.end_to_end(block, d)
    assert abs(got['kl'] - want['kl']) < 1e-5 and got['by_domain'].keys() == want['by_domain'].keys()
    assert got['kl'] > 1e-4


def test_a_skipped_mixer_outputs_zero_only_inside_the_context():
    model, slim, block = carve()
    copies = dict(block.prefix)
    kinds = {ms.mixer(c)[1] for c in copies.values()}
    assert kinds == {'deltanet', 'attention'}
    x = torch.tensor([ids(1, length=24)])

    def run():
        block.swap(True)
        slim.on = True
        try:
            with torch.no_grad():
                return model.model(input_ids=x, use_cache=False).last_hidden_state
        finally:
            slim.on = False
            block.swap(False)

    before = run()
    for kind in ('deltanet', 'attention'):
        i = next(i for i, c in copies.items() if ms.mixer(c)[1] == kind)
        with ms.skipped(copies, [i]):
            inside = run()
        assert not torch.allclose(inside, before, atol=1e-5), kind
    assert torch.equal(run(), before)


def test_the_cheapest_blocks_are_deltanet_and_one_comes_from_each_group():
    rise = [0.5, 0.01, 0.2, 0.0, 0.03, 0.3, 0.02, 0.0]
    single = {'layers': {str(i): {'kind': 'attention' if i % 4 == 3 else 'deltanet', 'rise': r} for i, r in enumerate(rise)}}
    assert ms.cheapest(single, 3) == [1, 4, 6]         # the attention layers' zero rise does not count
    assert ms.one_a_group(single) == [1, 6]
