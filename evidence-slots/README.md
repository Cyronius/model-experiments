# Evidence slots: retrieved memory read by a frozen MoE's own attention

**Status (2026-11-28): successful proof of concept on a small model.** The model is a frozen
Granite-3.1-1B-A400M MoE. A 5.8M-parameter trained "writer" turns 32 stored vectors per
retrieved chunk into memory that the model reads through its own late-layer attention, with
no prompt tokens. With bge-small top-4 search, it reaches 85% of same-chunks RAG on held-out
notes and 74% on an unseen corpus, without retraining. Further work moves to a different,
larger model. The writer is tied to the model it was trained for.

## Summary

The question: can a frozen MoE recall facts from a vector database through a few "evidence
slots" instead of putting retrieved text in the prompt? The answer here is yes, but not by
the route first planned.

| step | what was tried | result |
|---|---|---|
| 1. smoke (11-16) | a learned additive reader beside layer 12's experts, oracle slots, 1–full vectors per note | **failed**: learned the code format only, same as [xattn](../context-memory/xattn/README.md) |
| 2. control (11-25) | no training: per-token slot states as extra K/V in the model's **own** frozen attention | **reads**: 0.30 exact with all layers, 0.22 with late layers; pooled to ≤16 vectors gives 0 |
| 3. writer (11-25) | train a writer: P pooled vectors → 32 pseudo-token states per late layer (12–23) | P=16: 0.285 → **0.565** after 1,500 steps (oracle, synthetic); P=4: 0 |
| 4. search (11-25) | bge top-4 instead of oracle | look-alike distractors broke it (0.12); look-alike training brought it to 0.30 |
| 5. real notes (11-26/27) | generated QA from xdna2-notes (local Qwen3.6-35B-A3B), SQuAD, abstention; P=16 vs P=32 | P=32 on the full 48k-pair set: **0.41 vs RAG 0.48** on held-out notes, 8/16 vs 11/16 on handwritten questions |
| 6. out of domain (11-28) | the same writer, no retraining | SQuAD-val **85%** of RAG, unseen cadence docs **74%** |

What made it work, in order of effect:
1. **Read through the model's own attention.** New reader layers beside the experts never learned lookup.
2. **Enough vectors per chunk.** 4 lose the digits, 16 keep most, 32 keep near-exact values.
3. **Look-alike distractors in training,** because search returns them.
4. **Varied, real-format training data.** This helped only once the payload was big enough.

Limits:
- one seed;
- one small model;
- exact-span scoring is strict, so absolute numbers are low for RAG too;
- abstention is weak;
- the 64 KB-per-chunk payload (P=32 at width 1,024, bf16) saves prompt tokens, not storage;
- not measured: whether irrelevant slots hurt general prompts. It is zero by construction when no memory is set.

Code: `run.py` (data, smoke reader), `ctrl.py` (zero-training control), `expand.py` (writer),
`retrieve.py` (search, xdna2 eval), `gen_qa.py` (QA generation), `train_real.py`, `build_v2.py`,
`train_v2.py`, `ood.py`. Large artifacts are not committed: cached states and payloads, generated
QA, writer checkpoints. Paths are given per section below. Generated QA samples from the private
cadence docs are also left out.

The sections below are the experiment log, in order.

---

## Step 1: smoke test (the original design)

The first design: a local vector database, 4–8 evidence slots filled by similarity search,
and one shared reader whose output is mixed in beside the normal experts. This smoke test
checks **reading only**. Retrieval is oracle: the correct passage is always in one of the four
slots. Compared with the earlier [`../context-memory/`](../context-memory/) work, the payload
is the frozen model's **own** residual stream, and the task is a small synthetic copy task.

## Setup

- **Model:** `ibm-granite/granite-3.1-1b-a400m-instruct`, frozen. It is an MoE with 1.3B total parameters, 400M active, 24 layers, 32 experts with top-8 routing, and width 1024. It runs on the CPU in fp32.
- **Passages:** synthetic notes like `Notes on the Korvane cluster. The port for Korvane is velvet-heron-4821. The fuse value for Korvane is 0x3A7F2C. ...`.
  - Each note has three facts with random codes, about 60 tokens.
  - The train pool has 4,000 notes. The eval pool has 1,000 notes with new system names and new codes.
  - Each eval note also has a *twin*: the same system and attributes with different codes.
- **Payload:** the residual stream entering layer 12, from reading the note alone, cached in bf16. It is mean-pooled into P contiguous chunks, with P = 1, 4 or 16, or "full" (all token states).
- **Slots:** 4 per question: the gold note and 3 random distractors, shuffled. Each slot vector gets a learned chunk-position embedding.
- **Reader** (2.2M parameters): it takes as input the input to layer 12's MoE block, which is the post-attention-norm state that has already read the question.
  - Its output is added to the MoE output: `moe(x) + sigmoid(g·x) · W_o · Attn(q = W_q x, k, v = W_k, W_v · (norm(slots) + pos))`.
  - It uses 8 heads of width 64. `W_o` and the gate start at zero, so step 0 is exactly the stock model.
- **Training:** answer-token cross-entropy on `Question: What is the <attr> for the <sys> cluster? ...\nAnswer: <code>`.
  - 300 steps, batch 32 (9,600 questions), AdamW at 1e-3 with cosine decay.
  - Only the reader trains.

## Evaluation (200 held-out questions, fixed seed)

Exact match is teacher-forced: every answer token must be the argmax, which is what greedy decoding would start with. EOS is not scored. A few greedy samples per condition are kept in `answers.jsonl`.

| condition | slots | expected if the reader reads |
|---|---|---|
| `memory` | gold + 3 distractors | high |
| `wrong_memory` | gold replaced by another unrelated note | ≈ 0 |
| `counterfactual` | gold replaced by its twin; scored against the twin's code | high |
| `counterfactual_says_original` | same slots, scored against the original code | ≈ 0 |
| `no_memory` | reader off (stock model) | 0 |
| baseline `full_text` | stock model, all 4 notes as prompt text | upper bound |

Random codes make memorization impossible: no eval code appears in training.

## Run

```bash
PY=../target/manifold-rocm/env/bin/python
$PY run.py encode --threads 24                 # ~4 min, writes ../target/evidence-slots/pools_L12.pt (0.75 GB)
$PY run.py train --P 1 --out smoke-20261116    # P=0 means full token states
$PY run.py baseline --out smoke-20261116
```

## Results: smoke-20261116 (CPU, $0)

**Status: negative at this budget. With 4 slots the reader never learned to read, even from full token states. With 1 slot it began copying content, but got no exact answers.**

Each cell is exact match / answer-token accuracy, on 200 held-out questions.

| run | payload per note | memory | wrong memory | counterfactual (follows twin) | counterfactual (says original) | no memory |
|---|---:|---:|---:|---:|---:|---:|
| P=1, 4 slots | 2 KB | 0 / .351 | 0 / .352 | 0 / .355 | 0 / .350 | 0 / .133 |
| P=4, 4 slots | 8 KB | 0 / .356 | 0 / .352 | 0 / .358 | 0 / .351 | 0 / .133 |
| P=16, 4 slots | 32 KB | 0 / .357 | 0 / .353 | 0 / .363 | 0 / .355 | 0 / .133 |
| full (≈60 vectors), 4 slots | ≈123 KB | 0 / .349 | 0 / .345 | 0 / .364 | 0 / .349 | 0 / .133 |
| **full, 1 slot (gold only)** | ≈123 KB | 0 / **.414** | 0 / .310 | 0 / **.430** | 0 / .316 | 0 / .143 |
| stock, 4 notes as prompt text | — | **.86** / .983 | | | | 0 / .133 |

- **4 slots, every P: the reader learned only the format.** Token accuracy rises from 0.13 to about 0.35 under every condition, wrong memory included. That gain is the code's shape: `0x`, dashes, words from a 30-word list. Greedy output is always some `0x9444`-style string. The training loss stayed at about 2.0 from step 100 to 300.
- **1 slot, full states: reading has started.** Correct memory beats wrong memory by about 10 points of token accuracy, and the counterfactual follows the twin's code, not the original. Greedy outputs copy the words but not the digits, for example `thistle-ember-5055` for `thistle-ember-6217` and `saffron-saffron-5052` for `saffron-saffron-1839`. The training loss was still falling at step 300 (1.90 → 1.40).
- **The task is easy for the model's own attention.** With the four notes in the prompt, the untrained model copies 86% of codes exactly.

### What this does and does not show

- It shows that a 2.2M-parameter reader at one layer, trained for 300 steps (9,600 questions), cannot learn to select the gold slot among four. The selection step comes before the payload-size question. P made no difference because no run got past selection.
- It does not show that the payload size is irrelevant, or that a reader beside the experts cannot work. The 1-slot run was still improving when it stopped, and 300 steps is short for a learned copy circuit to form.
- The pattern matches the xattn failure: content-independent gains first, and lookup that never arrives within budget.

### Next tests, cheapest first

1. **Zero-training control.** Insert each slot's layer-12 states into layer 12's frozen self-attention as extra keys and values (frozen `k_proj`/`v_proj`), in the style of Memorizing Transformers, and give the new layer nothing to learn. This is the strongest version of "use the model's own representation". If one layer of the model's own attention cannot read the slots, a learned reader at that layer has little chance.
2. Run 1 slot for longer, about 1,500 steps, to see whether exact copies arrive at all.
3. Only then, 4 slots with a separate retrieval-style score, for example a slot-level softmax from a query projection, so that selection and copying are learned separately.

Every test above will also **score each value type separately**: closed-set words (the `word-word` part), hex digits, and `XX_` letter codes. This shows whether the payload carries the category but loses the digits, as in `thistle-ember-5055` for `-6217`.

## Results: ctrl-20261125, zero-training control through the model's own attention

`ctrl.py` makes each slot note's own residual states extra keys and values in the frozen self-attention. They pass through the frozen norm and k/v projections, with RoPE positions placed before the question. Nothing is trained. It uses the same 200 items as above. Exact match is teacher-forced.

| layers with memory | payload per note | memory | hex / letters / words | wrong memory | counterfactual (twin) | says original |
|---|---|---:|---|---:|---:|---:|
| all 24 | full (~60 tokens) | **.30** | .74 / .10 / .06 | 0 | **.235** | 0 |
| all 24 | 16 / 4 / 1 pooled vectors | 0 | 0 | 0 | 0 | 0 |
| 12–23 (late) | full | .22 | .49 / .15 / .03 | 0 | .145 | 0 |
| 6–17 (mid) | full | .035 | .11 / 0 / 0 | 0 | .035 | 0 |
| 0–11 (early) | full | 0 | 0 | 0 | 0 | 0 |
| 12 only | full | 0 | 0 | 0 | 0 | 0 |
| *stock, notes as prompt text* | — | *.86* | | | | |

- **The frozen model reads slot memory with no training.** The right memory beats wrong memory (0.30 vs 0). The answer follows the twin's code and never the original, so it is reading the slot content, not guessing.
- **Pooling kills it.** At 16 or fewer vectors per note, the result is exactly 0 at every layer set. Compact pooled payloads cannot be read zero-shot. The model needs per-token states.
- **Late layers carry the reading.** Layers 12–23 alone keep most of the effect. Early, middle or layer 12 alone give nearly nothing. This goes against the "insert at early-to-middle layers" plan, at least for zero-shot reading.
- **Hex codes are read far better than words or `XX_` codes** (0.74 vs about 0.1). Part of this may be first-token formatting: greedy output sometimes restates the question ("The firmware tag for ... is PQ_"). This was not checked further.
- **Kill rule:** base 0 and RAG 0.86, so this closes about 35% of the gap. That is in the "worth tweaks" band. But it is a cached-KV form of RAG at 1–3 MB per note, not the compact vector design. The compact design (16 or fewer vectors) scores 0 both zero-shot and with the trained reader.

## Results: expand-20261125, trained writer from compact payload to frozen late-layer attention

`expand.py` trains a 5.8M-parameter writer. It takes P pooled layer-12 vectors per note and expands them into 32 pseudo-token states for each of layers 12–23. The frozen model reads those through its own attention, exactly as in `ctrl.py`. Only the writer trains: 400 steps at batch 32, about 75 minutes on a shared CPU. The writer starts as a copy of the payload, which is the harmless zero-shot pooled case.

| payload per note | memory | hex / letters / words | wrong memory | counterfactual (twin) | says original | final train loss |
|---|---:|---|---:|---:|---:|---:|
| P=4 (8 KB) | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 1.52 |
| **P=16 (32 KB)** | **.285** | .24 / .44 / .17 | 0 | **.355** | 0 | 0.51 (still falling) |
| *zero-shot, full per-token states, all layers (1–3 MB)* | *.30* | | | | | |
| *stock, notes as prompt text* | *.86* | | | | | |

- **With P=16, compact memory now matches the zero-shot full-state result** (0.285 vs 0.30). That is at 32 KB per note, about 45 times smaller than raw late-layer states.
  - Wrong memory scores 0. The counterfactual follows the twin (0.355) and never the original.
  - Misses are mostly near-misses in the digits: `VP_0419` for `VP_0418`, `0x7E29` for `0x77E2`, `orchid-ember-1794` for `-1749`.
  - Training loss was still falling at step 400.
- **With P=4, it fails.** Words come through (`thistle-ember-6555`, `quartz-quartz-8444`) but the digits do not. That matches the earlier sign that small payloads carry the category but not the exact characters.
- **Kill rule:** 0.285 of the 0.86 RAG ceiling closes about 33% of the gap, so it is in the "worth tweaks" band. This is the first compact-payload result above 0.
- **Not yet tested:** a longer run, larger m or P=8, real retrieval instead of oracle slots, and the general-benchmark drop, which here is zero by construction because the model is unchanged when memory is empty.

## Results: expand-long-20261125, P=16 writer trained for 1,500 steps

The setup is the same as above, with 1,500 steps instead of 400. It took about 1h45m on the CPU, and the writer is saved at `../target/evidence-slots/writer-expand-long-20261125-P16-m32.pt`.

| step | memory | hex / letters / words | wrong memory | counterfactual (twin) | says original |
|---:|---:|---|---:|---:|---:|
| 500 | .205 | .18 / .30 / .12 | 0 | .15 | 0 |
| 1000 | .41 | .33 / .49 / .40 | 0 | .45 | 0 |
| **1500** | **.565** | .56 / .67 / .46 | **0** | **.595** | **0** |

- **Kill rule:** 0.565 of the 0.86 RAG ceiling closes about **66% of the gap**, which is in the ">50% = success" band. This holds for synthetic notes with oracle slots and one seed.
- This is from a 32 KB payload per note. It beats the zero-shot read of full per-token states (0.30) by a wide margin.
- **Still improving at the end.** Eval rose by about 0.15–0.2 per 500 steps.
- **Train and eval have diverged.** Training token accuracy reached 0.96 at loss 0.11, while eval is 0.565 exact. Training uses only 4,000 notes, so some of that gap is likely overfitting to them.
- **Failure modes in greedy samples:**
  - near-miss digit swaps: `VP_0148` for `VP_0418`, `0x7E72` for `0x77E2`;
  - a repeated fallback string `0x765F` when it apparently fails to find the right note;
  - a wrong code of the right type: `PQ_8723` for `JE_550C`.

**Not yet tested:**
- real similarity search instead of oracle slots;
- real notes (xdna2-notes) instead of synthetic ones;
- more training notes, against the overfitting;
- a second seed.

## Results: retrieve-20261125, similarity search instead of oracle slots

`retrieve.py` uses bge-small-en-v1.5 search (top-4) and the 1,500-step P=16 writer, with no retraining.

**Synthetic notes, searching all 1,000 eval notes (200 questions, teacher-forced exact):**

| slots | writer | RAG (same notes as prompt text) |
|---|---:|---:|
| oracle (gold + 3 random distractors) | .565 | .86 |
| search top-4 (recall@4 = 1.00) | **.12** | .85 |
| search top-4, order shuffled | .155 | .765 |

- **Search is not the problem:** the gold note is always in the top 4.
- **Look-alike distractors are.** Searched distractors almost all contain the asked attribute: 2.94 of 3, against 0.41 for random distractors. The writer learned to find the note that has this attribute rather than to match the system name, so look-alike notes break it. Slot order matters little.
- **Fix, set up but not run:** `expand.py --hard 0.75 --init <writer>` fine-tunes with attribute-sharing distractors, like search returns.

**Real notes: all of xdna2-notes, 14,899 chunks of about 56 tokens, 16 scored context-memory questions:**

| | no memory | writer + search | RAG + search | writer + oracle chunks | RAG + oracle chunks |
|---|---:|---:|---:|---:|---:|
| correct (of 16) | 0 | **3** | 11 | 4 | 15 |

- Search put the source note in the top 4 for 14 of 16 questions, and the answer text for 12.
- The writer, trained only on synthetic `0x…` codes, transfers a little. It gets `0x1800`, `0x3000`, `0.447` and `mosaic-lantern-4829`. Otherwise it answers in code shape, like `0x26BD` for `-Os` and `0x3996` for NaN.
- It closes 3 of the 11-point gap between no memory and RAG, about 27%, which sits at the bottom of the "worth tweaks" band. Training only ever showed it one answer format.

## Results: expand-hard-20261125, look-alike-distractor fine-tune

This fine-tunes the 1,500-step writer for 1,000 more steps at lr 5e-4. In 75% of training questions, all 3 distractors contain the asked attribute (`--hard 0.75`). Training took 1 hour on the CPU. The writer is saved at `../target/evidence-slots/writer-expand-hard-20261125-P16-m32.pt`.

| synthetic, 200 questions | before | after |
|---|---:|---:|
| writer, oracle slots | .565 | **.635** (wrong memory 0, twin .66) |
| writer, search top-4 | .12 | **.30** |
| RAG, search top-4 | .85 | .85 |

| real xdna2-notes, 16 questions | before | after |
|---|---:|---:|
| writer + search | 3 | 2 |
| writer + oracle chunks | 4 | 2 |
| RAG + search / oracle | 11 / 15 | 11 / 15 |

- **Synthetic notes with search:** look-alike training raised the writer from 0.12 to 0.30. That is 35% of the RAG gap, in the "worth tweaks" band. Oracle performance also improved, so nothing was traded away. A large gap to RAG remains: telling apart notes that share an attribute is still the weak point.
- **Real notes:** no gain, 2 of 16. The writer still answers almost everything in synthetic code shape (`0x9931`, `26H`). Moving to real notes needs training data with real question styles and answer formats. More synthetic fine-tuning will not do it.

## Results: real-ft-20261126, writer fine-tuned on real-format QA

- **Data (`gen_qa.py`):** Qwen3.6-35B-A3B Q4 GGUF (llama.cpp, GPU) wrote QA pairs from xdna2-notes chunks. Each answer must be a span of at most 8 words copied verbatim from the chunk.
  - Training: 2,075 pairs from 1,500 chunks across 407 notes.
  - Held-out eval: 56 pairs from the six held-out notes, which are never used in training.
- **Training (`train_real.py`):** 1,000 steps starting from the look-alike writer, lr 5e-4, about 2.2 h on the CPU.
  - Slots: the source chunk plus the top-3 search hits for the question.
  - 25% of each batch is synthetic look-alike items.

**Held-out notes, generated questions (56, teacher-forced exact span, search over all 14,899 chunks; recall@4 = 0.875):**

| no memory | writer + search | RAG + search | writer + oracle | RAG + oracle |
|---:|---:|---:|---:|---:|
| 0 | **.18** | .48 | .18 | .43 |

**The 16 handwritten context-memory questions (greedy, regex):**

| | before (look-alike writer) | after |
|---|---:|---:|
| writer + search | 2 | **5** (4 after review) |
| RAG + search | 11 | 11 |

- **The writer now answers in real formats.** For example `16 KB`, `4`, `0.65 to 0.70 ms`, and `0.626 ms` for 0.602 ms.
- **One regex pass is false.** The `stack-working` answer is `0x18000`, which matches the pattern `0x1800`, so the honest count is 4 of 16.
- **Kill rule:**
  - Generated held-out questions: 0.18 of RAG's 0.48, about 37% of the gap.
  - Handwritten questions: 4 of RAG's 11, about 36%.
  - Both are in the "worth tweaks" band.
- **Remaining misses:**
  - near-miss numbers (`0.464 ms` for 0.447, `0x1000` for 0x3000);
  - fallback to a memorized canary string (`mosaic-lantern-4829` for the pilot code);
  - no attempt to abstain on absent facts.

## Results: v2-20261127, varied data, P=16 vs P=32

- **Data:**
  - Generated xdna2-notes QA: v1 plus the first v2 phase, 6,836 records from 415 notes. The v2 prompt writes 2 phrasings per fact and prefers precise values.
  - 1,195 SQuAD v2 questions, each with 3 look-alike windows from the same article.
  - Abstention items: the source chunk is removed and the answer is `UNKNOWN`.
  - Synthetic look-alike items.
  - Mix: real 0.5, abstain 0.1, SQuAD 0.3, synth 0.1.
- **Training:** 1,500 steps from the real-ft writer. P=32 reuses everything except the mixing matrix. About 8 h each on a shared CPU, run in parallel. Built by `build_v2.py` and `train_v2.py`.
- v2 generation continued on the GPU in 30-minute arbiter phases while this trained, so these writers saw only part of it.

**Six held-out notes, 56 generated questions:**

| | P=16 v1 data | P=16 v2 | **P=32 v2** | RAG |
|---|---:|---:|---:|---:|
| writer + search | .18 | .20 | **.30** | .48 |
| writer + oracle | .18 | .20 | **.34** | .43 |
| UNKNOWN when answer chunks removed | — | .25 | .41 | |
| UNKNOWN with source present (false abstain) | — | .21 | .23 | |

**The 16 handwritten questions (greedy, regex):**

| writer + search | P=16 v2 | **P=32 v2** | RAG |
|---|---:|---:|---:|
| correct | 2 | **5** | 11 |

**Conclusions:**
- **More varied data barely moved P=16** (0.18 → 0.20). **P=32 is the gain:** 0.30 with search, about 63% of RAG on generated questions, and 5 of 11 (45%) on the handwritten ones. Payload size, not data volume, was the main limit on exact values.
- **P=32 sometimes swaps similar values.** It answered `0.447 ms` for classic-time, but 0.447 is the elf-time value from the same note.
- **Abstention is partial and over-eager.** P=32 says UNKNOWN on 6 of the 16 answerable handwritten questions. It now abstains correctly on the absent firmware version, but not on the absent canary.
- **Payload:** P=32 is 64 KB per chunk in bf16, against about 230 B of chunk text, so this is not storage compression. What it saves is context: the frozen model reads memory without spending prompt tokens.

## Results: v2full-20261127, P=32 on the full generated set

- **Data:** v2 generation finished over all 14,133 training chunks: 47,902 real QA records from 592 notes, plus 1,195 SQuAD questions.
- **Training:** P=32, starting from the v2 P=32 writer, 1,500 steps, about 2.8 h.
  - Mix: real 0.55, abstain 0.05 (halved, to cut false UNKNOWNs), SQuAD 0.3, synth 0.1.
- **Caveat:** another session upgraded torch in the shared env (2.14.1 → 2.16.0.dev) before this run. It runs on the CPU, and RAG is re-measured in the same eval, so comparisons inside the run are unaffected.

**Six held-out notes, 56 generated questions:**

| | P=32 partial data | **P=32 full data** | RAG |
|---|---:|---:|---:|
| writer + search | .30 | **.41** | .48 |
| writer + oracle | .34 | **.46** | .43 |
| UNKNOWN when answer chunks removed | .41 | .18 | |
| false UNKNOWN with source present | .23 | **.09** | |

**The 16 handwritten questions:**

| writer + search | P=32 partial | **P=32 full** | RAG |
|---|---:|---:|---:|
| correct | 5 | **8** | 11 |

All 8 passes were checked by hand: `16 KB`, `0x3000`, `NaN`, `4`, `bf16 lowest`, `0.65-0.79 ms`, `velvet-heron-7316`, `mosaic-lantern-4829`.

- **Kill rule:**
  - Generated held-out questions: 0.41 of 0.48 closes **85% of the gap to RAG**.
  - Handwritten questions: 8 of 11, **73%**.
  - Both are well past the ">50% = success" line.
  - With oracle slots, the writer beats RAG (0.46 vs 0.43).
- **More data mattered once the payload was big enough.** At P=16 it did not.
- **Remaining misses:** near-miss timings (`0.647 ms` for 0.602, `0.474 ms` for 0.447), mangled identifiers (`get_get` for get_cycles, `XAIE` for XAIE_INVALID_ELF), and a wrong hex (`0xD00`).
- **Abstention traded off:** false UNKNOWNs dropped to 0.09, but it now abstains on only 18% of answer-missing cases. It still invents an answer for the absent canary.
- **Not yet measured:** the general-benchmark drop. It is zero by construction when no memory is set, but nobody has checked behaviour with irrelevant slots on ordinary prompts. Also untested: a second seed, and latency or storage at the real 64 KB-per-chunk payload.

## Results: ood-20261128, out-of-domain tests of the full-data P=32 writer (no retraining)

`ood.py` uses bge top-4 search over each test database. Exact match is teacher-forced on the answer span.

| test | database | questions | answer in top-4 | no memory | writer + search | RAG + search | writer / RAG |
|---|---|---:|---:|---:|---:|---:|---:|
| xdna2 held-out notes (in-domain, for reference) | 14,899 chunks | 56 | .875 | 0 | .41 | .48 | **85%** |
| SQuAD v2 validation (unseen articles; SQuAD *style* was 30% of training) | 1,773 windows, 10 articles | 300 | .89 | .01 | .17 | .20 | **85%** |
| cadence docs (a private, unrelated product-planning corpus, never seen; samples not published) | 3,190 chunks, 42 files | 289 (generated) | .85 | .01 | .16 | .21 | **74%** |

With oracle slots: SQuAD writer .18 vs RAG .21; cadence writer .17 vs RAG .23.

- **It is not tied to xdna2.**
  - On new SQuAD articles it keeps the same 85% of RAG.
  - On an unrelated corpus in an unseen style it keeps 74%.
  - Without memory it scores about 0 on both, so the gains come from reading.
- **Absolute scores are low for RAG too** (about 0.2), because exact-span matching is strict with these questions. Equivalent paraphrases count as misses: a synonym for a frequency word, a longer form of a product name, `Red Army` for `the Red Army`. The writer-to-RAG ratio is the comparable number.
- **Cadence failure modes:**
  - UNKNOWN on answerable questions;
  - a value of the right kind but wrong (a different price for a price);
  - long multi-word answers replaced by UNKNOWN.
- **What this means:** in-domain training adds about 10 points of the RAG ratio (85% vs 74%). Training across several domains, or a short per-corpus fine-tune on generated QA, are both options for closing that gap.

### Folded in from a retired parallel session (2026-11-16)

A duplicate design discussion on Windows ("Looped Transformer with vector db knowledge packs") was retired, and this folder is now the home of the idea. The useful parts:

- **Kill rule (user's).** Measure how much of the gap between the base model and RAG is closed: under 25% = dead; 25–50% = worth tweaks and analysis; over 50% = success. The general benchmark must not drop by more than about 1 point. Baselines: no retrieval, RAG with the same chunks in context, and oracle RAG.
- **Dropped:** that session's planned "Experiment 0" (oracle single-vector additive injection on Qwen3-0.6B). It is the same pattern that failed here and in xattn.
- **Kept for when a reader works:**
  - insert at early-to-middle layers only;
  - 4 DB slots that do not compete with the native experts, with gates near 0 on weak hits;
  - sticky slots that decay with age and expire, where a new hit replaces the weakest slot;
  - a query projection warm-started to match Qwen3-Embedding's query embedding;
  - chunk sizes of 32, 64 and 128 tokens, also compared at a matched token budget;
  - train on templated fictional-entity facts, evaluate on xdna2-notes split by pack.
- **Cost:** cheap tests first. A frozen 4-bit base on a 24 GB card is acceptable for later runs.
- **Out of scope here:** a looped core over a global expert pool. That belongs to the "Global expert pool with looped transformer" session.
