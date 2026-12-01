"""Compare domain experts with one mixed chunk, from the paired loss files of eval_paired.py.

Reads `paired-<domain>.json` (domains the experts trained on), `paired-unseen-<domain>.json`
(raw text no chunk trained on) and `paired-retained-<source>.json` (chat data the original chunk
handles). A domain's own expert is the "<name> expert" route whose name contains the domain.
Intervals come from resampling test windows, the same windows for every route.
"""

import argparse
import json
from pathlib import Path

import numpy as np

MIXED = "{}mixed chunk, {} updates"


def load(path, split="test"):
    return {k: np.array(v) for k, v in json.loads(path.read_text())["losses"][split].items()}


def interval(values):
    return "{:+.3f} to {:+.3f}".format(*np.percentile(values, [2.5, 97.5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=8,
                        help="Depth of the chunks to report. Chunks of other depths in the same "
                             "files are named '<depth>-layer ...' and are left out.")
    parser.add_argument("--expert-updates", type=int, default=2000)
    parser.add_argument("--mixed-updates", type=int, default=14000)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    files = {path.stem.removeprefix("paired-"): path for path in sorted(args.run.glob("paired-*.json"))}
    trained = {k: v for k, v in files.items() if not k.startswith(("unseen-", "retained-"))}
    prefix = "" if args.layers == 8 else f"{args.layers}-layer "
    equal = MIXED.format(prefix, args.expert_updates)
    full = MIXED.format(prefix, args.mixed_updates)
    is_expert = lambda k: k.endswith(" expert") and (
        k.startswith(prefix) if prefix else not k[0].isdigit())

    def draws(losses):
        """Bootstrap means [resample] of each route, windows resampled within each mask band."""
        count = losses["dense"].shape[1]
        picks = rng.integers(count, size=(args.resamples, 8, count))
        return {k: np.take_along_axis(a[None], picks, 2).mean((1, 2)) for k, a in losses.items()}

    print("Domains the experts trained on (test masked CE)\n")
    print(f"{'domain':16s} {'dense':>6s} {'WikiText':>8s} {'own':>6s} {'best other':>10s} "
          f"{'mixed, ' + str(args.expert_updates):>12s} {'mixed, ' + str(args.mixed_updates):>12s}"
          f"   own minus mixed {args.mixed_updates} (95%)     own minus mixed {args.expert_updates} (95%)")
    bank, single, rows = [], [], []
    for domain, path in trained.items():
        losses = load(path)
        experts = [k for k in losses if is_expert(k)]
        if full not in losses or not experts:
            print(f"{domain:16s} not scored after training yet")
            continue
        own = next(k for k in experts
                   if domain in k.removeprefix(prefix).removesuffix(" expert").split("-and-"))
        others = [k for k in experts if k != own]
        # The best other expert is picked on validation, then read on test.
        valid = load(path, "valid")
        other = min(others, key=lambda k: valid[k].mean())
        boot = draws(losses)
        mean = lambda k: losses[k].mean()
        wikitext = next((k for k in losses if k.startswith("WikiText")), None)
        print(f"{domain:16s} {mean('dense'):6.3f} {mean(wikitext) if wikitext else float('nan'):8.3f} "
              f"{mean(own):6.3f} {mean(other):10.3f} {mean(equal):12.3f} {mean(full):12.3f}"
              f"   {mean(own) - mean(full):+.3f} ({interval(boot[own] - boot[full])})"
              f"   {mean(own) - mean(equal):+.3f} ({interval(boot[own] - boot[equal])})")
        bank.append((mean(own), boot[own]))
        single.append((mean(full), boot[full]))
        rows.append((domain, own, {k: mean(k) for k in experts}))
    if bank:
        gap = np.mean([b[1] for b in bank], 0) - np.mean([s[1] for s in single], 0)
        print(f"\nMean over {len(bank)} domains: experts routed by domain "
              f"{np.mean([b[0] for b in bank]):.3f}, mixed chunk {np.mean([s[0] for s in single]):.3f}, "
              f"difference {np.mean([b[0] for b in bank]) - np.mean([s[0] for s in single]):+.3f} "
              f"({interval(gap)})")
        names = sorted({k for _, _, means in rows for k in means})
        print("\nEvery expert on every domain (row: test domain; * marks the domain's own expert)\n")
        print(" " * 16 + " ".join(f"{k.removeprefix(prefix).removesuffix(' expert')[:12]:>12s}"
                                   for k in names))
        for domain, own, means in rows:
            print(f"{domain:16s} " + " ".join(
                f"{means[k]:11.3f}{'*' if k == own else ' '}" for k in names))

    for prefix, title in (("unseen-", "Raw domains no chunk trained on"),
                          ("retained-", "Chat data the original chunk handles")):
        group = {k.removeprefix(prefix): v for k, v in files.items() if k.startswith(prefix)}
        if not group:
            continue
        print(f"\n{title} (test masked CE)\n")
        print(f"{'domain':16s} {'dense':>6s} {'WikiText':>8s} {'mixed':>6s} {'best expert':>11s} "
              f"{'worst expert':>12s}   mixed minus dense (95%)      best expert (picked on validation)")
        for domain, path in group.items():
            losses, valid = load(path), load(path, "valid")
            experts = [k for k in losses if is_expert(k)]
            if full not in losses or not experts:
                continue
            best = min(experts, key=lambda k: valid[k].mean())
            worst = max(experts, key=lambda k: losses[k].mean())
            boot = draws(losses)
            wikitext = next((k for k in losses if k.startswith("WikiText")), None)
            print(f"{domain:16s} {losses['dense'].mean():6.3f} "
                  f"{losses[wikitext].mean() if wikitext else float('nan'):8.3f} "
                  f"{losses[full].mean():6.3f} {losses[best].mean():11.3f} {losses[worst].mean():12.3f}"
                  f"   {losses[full].mean() - losses['dense'].mean():+.3f} "
                  f"({interval(boot[full] - boot['dense'])})   {best.removesuffix(' expert')}")


if __name__ == "__main__":
    main()
