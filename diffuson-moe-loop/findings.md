# Domain specialists for a block-diffusion language model

Can a block-diffusion LM get better on new text by routing each 32-token window through one of
several small specialist chunks, at a fixed per-window compute? This records the experiments, the
numbers and the caveats. One seed and small budgets throughout.

**Result in one line.** Seven specialist chunks of four layers each (one per text domain, picked by
the true domain label) reach a masked CE of 3.320 on held-out text from eight domains. The original
checkpoint scores 5.555, and one four-layer chunk trained on all domains with the same per-chunk
budget scores 3.720. The route is an oracle: a learned router is not built yet.

## The model

**Original model (dense):** the Qwen3-0.6B block-diffusion checkpoint
[dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1)
(`a2d-qwen3`). 28 transformer layers, hidden size 1024, MLP size 3072, 16 attention heads with 8
key/value heads (head size 128), 151,936-token vocabulary with tied embeddings, about 0.6B
parameters of which roughly 0.44B are in the 28 layers. It denoises 32-token blocks: the block is
bidirectional within itself and attends to the clean prefix (block-causal, "staircase" mask). Its
post-training data was chat-template instruction data, so raw text such as WikiText or documents is
out of its domain.

**Specialist model (the winner):** the same network with one change. Layers 0–9 and 18–27 stay
frozen and shared. The middle bank, layers 10–17, is replaced for each window by one four-layer
chunk. A window therefore runs 10 + 4 + 10 = 24 layers instead of 28. Each chunk starts from dense
layers 10, 12, 15 and 17 (an evenly spaced subset, not four consecutive layers, so the untrained
subset is worse than dense: 7.353 against 5.555) and is trained on its own domain with the true
tokens as labels, at every mask count, 14,000 updates of batch 4 (64-token windows, about 3.6M
tokens). Seven chunks are stored (about 63M parameters each), one per domain; one is used per
window. Nothing is distilled from the dense model.

## What was tried, in order

All numbers are masked cross-entropy on held-out test windows, lower is better. Every route is
scored on identical windows and masks (`eval_paired.py`); routes are picked on validation text and
judged on test text; intervals resample test windows.

1. **Mask-band split buys nothing.** Splitting the denoising schedule into eight mask-count bands
   with one expert each, trained on WikiText: dense 6.499, band schedule 4.397, one expert for all
   bands 4.378, best-per-band lookup 4.365. One chunk trained on every mask count for 16,000
   updates reached 4.153. On held-out chat, code and smoltalk text the band schedule was the worst
   trained route.
2. **Chat-format data has no headroom.** On UltraChat (dense 2.139), Magicoder (0.857) and smoltalk
   (1.568) every trained chunk was slightly worse than dense, and specialists did not beat a
   generalist on their own source.
3. **Raw text from new domains is where dense is weak.** On five public raw-text sets (arXiv
   abstracts, TREC-COVID papers, IMDB reviews, unix-forum questions, finance posts) dense scores
   5.6–6.3. One chunk trained only on WikiText recovers 1.0–1.5 of that on every set, so much of
   the gain is generic raw-text skill. A specialist has to beat a generalist raw-text chunk, not
   only dense.
4. **Eight personal text domains** (text from the owner's machine; kept private, so they appear
   here as P1–P8 with no names, text or weights). Two closely related domains share one expert, so
   seven specialists.

## The winner against the others (test CE, eight personal domains)

| | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | mean |
|---|---|---|---|---|---|---|---|---|---|
| Original model (dense) | 5.504 | 5.838 | 4.955 | 5.535 | 5.560 | 5.377 | 5.445 | 6.227 | 5.555 |
| One WikiText chunk (8 layers) | 4.443 | 4.820 | 3.684 | 4.472 | 4.402 | 4.352 | 4.330 | 5.403 | 4.488 |
| Specialists, 8 layers, 2,000 updates each | 3.893 | 4.011 | 2.881 | 3.620 | 3.522 | 3.402 | 3.579 | 4.358 | 3.658 |
| One chunk on all domains, 8 layers, 14,000 updates | 3.778 | 3.882 | 2.832 | 3.488 | 3.428 | 3.286 | 3.459 | 4.304 | 3.557 |
| Specialists, 4 layers, 2,000 updates each | 4.156 | 4.235 | 3.120 | 3.837 | 3.757 | 3.661 | 3.845 | 4.526 | 3.892 |
| One chunk on all domains, 4 layers, 14,000 updates | 3.978 | 4.076 | 3.006 | 3.614 | 3.578 | 3.483 | 3.644 | 4.384 | 3.720 |
| **Specialists, 4 layers, 14,000 updates each (winner)** | **3.815** | **3.759** | **2.449** | **3.238** | **3.230** | **2.924** | **3.302** | **3.843** | **3.320** |

- Winner against the 4-layer all-domains chunk: −0.400 (95% interval −0.414 to −0.386), and the
  winner is ahead on every domain, each interval clear of zero (−0.16 to −0.56).
- Each specialist beats every other specialist on its own domain, by about 0.5–1.2. A wrong pick is
  costly: a specialist on another domain's text is usually worse than the all-domains chunk.
- At 2,000 updates each the specialists *lose* to the all-domains chunk at equal total updates
  (4 layers: 3.892 against 3.720; 8 layers: 3.658 against 3.557). They win once each trains as long
  as the all-domains chunk. The all-domains chunk was still improving at 14,000 updates (4 layers:
  4.200, 4.002, 3.844, 3.720 at 2k, 4k, 8k, 14k).
- Four layers cost about 0.16 against eight for the all-domains chunk (3.720 against 3.557).

## Unseen text and chat (8-layer chunks only; the winner was not scored here)

Chunks trained on the personal domains, scored on raw text none of them trained on, and on chat
data the dense model handles. Dense / one all-domains chunk / range over the seven specialists:

| Set | Dense | All-domains chunk | Specialists |
|---|---|---|---|
| arXiv abstracts | 6.016 | 4.546 | 4.63–5.17 |
| TREC-COVID | 6.177 | 4.717 | 4.79–5.48 |
| IMDB reviews | 6.281 | 5.229 | 5.25–5.66 |
| unix questions | 5.579 | 4.125 | 4.26–4.55 |
| finance posts | 5.789 | 4.574 | 4.66–4.98 |
| UltraChat (retention) | 2.097 | 2.206 | 2.13–2.14 |
| Magicoder code (retention) | 0.868 | 0.996 | 0.90–0.92 |
| smoltalk (retention) | 1.614 | 1.710 | 1.64–1.66 |

The all-domains chunk generalizes best to new raw text but forgets chat and code the most;
specialists forget little. Chat can be routed to the original layers.

## Caveats

- The route is an oracle (true domain label). A learned router will sometimes pick wrongly.
- The bank stores seven times the middle-layer weights and received seven times the total training
  (98,000 updates against 14,000). Per-window compute is equal. A 98,000-update all-domains chunk
  has not been run; extrapolating its curve suggests about 3.5, short of 3.32, but that is a guess.
- Small domains repeat heavily in training (one is about 7 passes), and near-duplicate text inside
  a domain would help a specialist more than the all-domains chunk. A domain with only about one
  pass of data gained as much (0.56) as the ones repeated 5–7 times, so repetition does not
  explain the result alone.
- Only layers 10–17 changed, so the winner runs 24 of 28 layers; the saving is about 14% of layer
  compute, not half. Decode speed was not measured.
- One seed; one learning rate (2e-5); no tuning of the four-layer choice. Contiguous four layers
  were not tried.
- Chunks were scored on retention and unseen text at eight layers only.

## Reproduce

```sh
python diffuson-moe-loop/domain_data.py --out data/domains          # public raw-text domains
python diffuson-moe-loop/train_small.py --qwen-init <checkpoint> --layers 4 --loss labels \
    --lr 2e-5 --train <domain>/train.txt --snapshots 2000 4000 8000 14000 --out <run>/expert-<domain> \
    --device cuda --bf16
python diffuson-moe-loop/eval_paired.py --qwen-init <checkpoint> --valid <domain>/valid.txt \
    --test <domain>/test.txt --windows-per-band 128 --out <run>/paired-<domain>.json --device cuda \
    --bf16 --chunks "4-layer <domain> expert=<run>/expert-<domain>/chunk-14000.pt"
python diffuson-moe-loop/domain_report.py --run <run> --layers 4 --expert-updates 14000
```

`train_all_counts.py` trains one chunk on every mask count (used for the all-domains chunks) and
accepts raw text, a chat window file, or a `.list` of raw files drawn equally often. Run folders,
data and weights are not in the repository: the personal text and everything trained on it stay on
the machine that produced them.
