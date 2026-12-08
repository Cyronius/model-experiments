# Adaptive op-loop

**Question:** can a tiny looped transformer do better if it chooses *what* to compute at each step, not just *how long*? Each step, a router picks one learned operation for each token from a small library shared by all steps, and each token decides for itself when it is done. Everything is trained from scratch.

**Result:** yes, on text cleanup. The shipped model is [**ocr-cleaner-v1** on Hugging Face](https://huggingface.co/Cyronius/ocr-cleaner-v1), with 0.65M parameters (2.6 MB). It cuts the character error rate of OCR-style damaged English from 4.28% to 0.98%, at about 28,000 characters per second on one CPU thread. On circuit bias points the design also wins. On pedal audio waveforms it fails, and so does every baseline.

Full lab notebook: [findings.md](findings.md). Plan and testbed notes: [PLAN.md](PLAN.md).

## The model

- **Re-injection loop.** At step *t*, each token's state is `h + embedding + step embedding`. A shared attention layer runs, then the per-step block.
- **Op library.** The per-step block is one of K = 8 small MLPs ("ops"). A router picks one per token per step, with straight-through Gumbel during training. The ops are shared across steps, so the model learns a vocabulary of operations, not a stack of layers.
- **Per-token halting.** Halting follows PonderNet: each step outputs a halting probability, and the loss is the task loss weighted by the halting distribution, plus a cost per expected step. Two details were essential:
  - A **KL term toward a geometric prior** from step 0. Without it the op library never learned to stop.
  - At test time a token stops at the first step where the probability that it has halted reaches 0.5 (`HALT_RULE=cdf`), the rule that matches training.
- **Sparse inference.** A token that has halted is frozen. Its keys and values stay cached and it costs nothing more, so clean input runs fast ([infer.py](infer.py)).

Controls in every grid:
- a **plain loop**: the same model with one op, so the same compute per step;
- a **wide loop**: one op 8× wider, matching the op library's parameters;
- **standard MoE** transformers with separate layers;
- **routing shuffled** at test time, to check the router's choices matter.

## Results

### OCR cleanup (the shipped model)

Each character is a token and emits 0–2 output characters, so a single pass can delete, insert and split. Training text is FineWeb-Edu with synthetic OCR damage. Architecture comparison (earlier version of the task, same damage model, held-out text):

| model | params | MLP compute per step | character error rate | damaged chars fixed | steps, clean / damaged |
|---|---|---|---|---|---|
| input | — | — | ~4.3% | — | — |
| **op library, 8 ops** | 0.65M | 1× | **1.17%** | **69.5%** | 2.7 / 4.9 |
| plain loop | 0.19M | 1× | 1.27% | 65.4% | 2.7 / 4.2 |
| wide loop (8×) | 0.65M | 8× | 1.18% | 68.3% | 4.5 / 7.0 |
| standard MoE, 4 layers × 8 experts | 2.42M | 1× | 1.27% | 66.3% | 2.1 / 2.8 |
| standard MoE, 16 layers × 8 experts | 9.52M | 1× | 1.20% | 67.8% | 3.3 / 5.5 |

- **Seeds:** over 3 seeds each, every op-library seed beat every plain-loop seed on every measure.
- **Compute:** the op library matches the wide loop at about 1/12 of its total MLP compute, and beats MoE models 4–15× its size.
- **Adaptive without labels:** it spends about 1.8× more steps on damaged characters than on clean ones.
- **The routing is used:** shuffling the router's choices drops damaged characters fixed from 69.5% to 47.8%.

**v1** ([run_ocr_v1.sh](run_ocr_v1.sh)) adds line breaks and hyphenated wraps and trains for 40k steps on 2M windows. On held-out text it gets 4.28% → 0.79% character error rate when every character runs the full step budget, and 0.98% in the fast mode where finished characters stop. It fixes 84% of damaged characters. Usage, limitations and licence are on the [model card](https://huggingface.co/Cyronius/ocr-cleaner-v1). The main limitation: the damage is synthetic, and the model has not been measured on real scanner output.

### Boolean circuits

Each gate is a token, and the model predicts every gate's output. Adaptive depth works: steps follow dependency depth, and the model runs deeper circuits than it was trained on. Routing matters there too: shuffling drops accuracy from 99.96% to 86%. The library is also more stable: run past its halting point on deeper circuits, it keeps 99.4%, where the single block drops to 68%. But a parameter-matched single block beat the op library at width 48, so on this task the library acted like a plain capacity/compute trade. That led to choosing a task with more varied operations (OCR).

### Analog pedal circuits (Big Muff family)

Netlists of resistors, capacitors, transistors and diodes are tokenized one token per component and node. Ground truth comes from our own nodal solver ([analog.py](analog.py)).

- **DC bias point: learnable, and the op library wins.**
  - 89.9% of node voltages within 50 mV, against 86.7% for the plain loop and 87.9% for the wide loop.
  - On deeper circuits (5–6 stages, never seen in training) it keeps 73.9%. A 4-layer MoE collapses to 6% there.
- **Full waveform in one shot: no model learns it.** All models, dense and wide included, stop at "right DC level, no signal". They can't memorise even 1k circuits, so the task is ill-posed as stated, not short on capacity.
- **One 48 kHz audio sample at a time: no model generalises it.** Fuzz output is nearly square, and the rare single-sample jumps (up to 8 V) carry ~90% of the signal.
  - With a compressed target and oversampled edges, the models still predict "no change" at the edges.
  - fp32 doesn't help.
  - The models *can* memorise 256 edge samples (97.5% within 50 mV), so the problem is generalisation, not what they can represent.
  - Parked; see [HANDOFF-pedals.md](HANDOFF-pedals.md).

## Reproducing

Scripts expect the repo's ROCm venv at `../target/manifold-rocm/env/bin/python` (set `PY` in the `run_*.sh` scripts to change it). Training scripts import `memguard` from `../npu-kernel-coder/train/` to cap RAM use. Generated data goes to `cache/` and results to `results/`; neither is committed.

| task | data | train | runs |
|---|---|---|---|
| circuits | `circuits.py` | `train_circuit.py` | `run_grid1.sh`–`run_grid3.sh` |
| OCR | `gen_ocr.py`, `gen_ocr2.py` | `train_ocr.py` | `run_ocr1.sh`–`run_ocr3.sh`, `run_ocr2_cdf.sh`, `run_ocr_v1.sh` |
| pedals | `gen_analog.py`, `gen_analog_step.py`, `gen_audio.py` | `train_analog.py`, `train_audio.py`, `eval_rollout.py` | `run_analog*.sh`, `run_dc1.sh`, `run_moe1.sh`, `run_step1.sh`, `run_step2.sh`, `run_audio_diag.sh` |

All runs used the local AMD iGPU (Radeon 8060S, bf16). No cloud spend.
