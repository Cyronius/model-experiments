"""heal_block_check's bench and gsm8k checks for a model saved by heal_knowledge train (whole.pt).

The same test rows, prompts, scoring and comparisons as the piece-healed models' checks. Only the
rebuild differs: the model must reproduce the training run's last end-to-end KL (run.json's last
check) instead of a piece's last eval.

    knowledge_check.py bench --pieces .../runs/own-text/whole.pt --name own-text --folder .../checks-own-text
    knowledge_check.py gsm8k --pieces .../runs/own-text/whole.pt --name own-text --folder .../checks-own-text
"""
import json

import heal_block as hb
import heal_block_check as hbc
import moe_carve as mc


def build(args):
    import heal_knowledge as hk
    model, slim, docs, _ = hb.setup(args)
    pieces, gone = hk.load_whole(model, slim, args.pieces[0], mc.DEVICE)     # with any removed DeltaNet blocks
    if gone:
        hbc.log(f'DeltaNet blocks removed in layers {gone}')
    block = hb.Pieces(model, slim, pieces)
    block.docs = docs
    e2e = hb.end_to_end(block, docs)
    last = json.loads((args.pieces[-1].parent / 'run.json').read_text())['checks'][-1]['kl']['kl']
    hbc.log(f'end-to-end KL {e2e["kl"]:.4f} (the training run\'s last check: {last:.4f})')
    if abs(e2e['kl'] - last) > 0.01:
        raise RuntimeError('The rebuilt model does not reproduce its training run')
    return model, slim, block, {'kl': e2e, 'kl_last_check': last, 'pieces': [str(p) for p in args.pieces]}


if __name__ == '__main__':
    hbc.build = build
    hbc.main()
