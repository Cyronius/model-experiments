# model-experiments

Small, cheap experiments with language models, mostly aimed at shared-memory hardware (CPU and iGPU boxes, no discrete GPU). Each experiment gets one folder. Failures are written up as carefully as the wins, because they hold most of the useful information.

Website: **https://cyronius.github.io/model-experiments/** (summary of the results, with the titler demo at [`/titler/`](https://cyronius.github.io/model-experiments/titler/)).

## Successful experiments

| result | what it is | size | links |
|---|---|---:|---|
| **Qwen3.6-27B-A2.8B** | Qwen3.6-35B-A3B with 10 of its 40 layers removed, then healed with a $53 LoRA run | 16.5 / 12 GB GGUF (from 22.9 GB Q4) | [write-up](qwen36-moe/qwen36-27b-a2.8b.md) · [folder](qwen36-moe/) · [Hugging Face](https://huggingface.co/Cyronius/Qwen3.6-27B-A2.8B) |
| **Qwen3.8-Flash-Next-131B-A6B** | Qwen3.8-Flash-Next with 87.5% of its 51B-parameter n-gram table removed. No training. Scores at parity with the full model on tool use, GSM8K and MMLU | 64.8 GB GGUF (from 90 GB Q3) | [write-up](qwen38-flash-next-ngram/qwen38-flash-next-131b-a6b.md) · [folder](qwen38-flash-next-ngram/) · [Hugging Face](https://huggingface.co/Cyronius/Qwen3.8-Flash-Next-131B-A6B-GGUF) |
| **FLUX.2-klein-4B-Trim17** | The FLUX.2 [klein] 4B image denoiser with 8 of its 25 blocks removed, linear bridges over the gaps, and the kept blocks healed against the full model (about $26 of GPU time). 1.32x faster on the AMD NPU (2.90 s against 3.84 s per 512² image); faces and small text drift | 5.4 GB bf16 blocks / 4.3 GB Q8_0 GGUF | [write-up](flux-conditioning/BLOCK_ABLATE.md) · [folder](flux-conditioning/) · [Hugging Face](https://huggingface.co/Cyronius/FLUX.2-klein-4B-Trim17) |
| **Loop-breaker neurons** | Four hand-written neurons that stop the greedy thinking loops of a Qwen3.5-9B carved into a mixture of experts. On 96 blind GSM8K prompts loops fall from 36 to 1 and right answers rise from 46 to 56. No training. Greedy decoding and reasoning prompts only (they cut short lists and code that repeat by right), and the carved model itself is still in progress | 4 neurons (49,152 weights) | [write-up](manifold-compression/loop-breaker.md) · [folder](manifold-compression/) |
| **Evidence slots** | A frozen Granite-3.1-1B-A400M MoE recalls facts from a vector database without putting retrieved text in the prompt. A 5.8M-parameter writer turns 32 stored vectors per chunk into memory the model reads through its own late-layer attention. With bge-small top-4 search it reaches 85% of same-chunks RAG on held-out notes, and 74% on an unseen corpus without retraining. Proof of concept; one seed, small model | 5.8M-parameter writer; 64 KB per chunk | [README](evidence-slots/README.md) · [folder](evidence-slots/) |
| **titler** | A 5.8M-parameter Llama-architecture model that turns a prompt into a short title. Runs on the CPU in 15–100 ms. Ships a Rust engine and C, Python, npm and WebAssembly packages | 4 MB GGUF | [README](titler/README.md) · [embedding guide](titler/app/EMBEDDING.md) · [folder](titler/) · [Hugging Face](https://huggingface.co/Cyronius/titler) · [try it](https://cyronius.github.io/model-experiments/titler/) |
| **uncanny-valley-ai-voice** | A stylized robot voice (robotic lead plus a quiet octave-down bass) distilled from an LLM + Piper + effects pipeline into a 563k-parameter timing model and a 12.7M-parameter ONNX voice with its own synthesizer. CPU only: about 45 ms for a 3 s sentence on one thread. Whisper WER 7.75 / 3.45 (base.en / small.en) against 5.9 / 2.2 for the big pipeline | 15 MB int8 ONNX + 2.2 MB | [write-up](uncanny-valley-ai-voice/uncanny-valley-ai-voice.md) · [folder](uncanny-valley-ai-voice/) · [Hugging Face](https://huggingface.co/Cyronius/uncanny-valley-ai-voice) |

The two Qwen prunes reached nearly opposite conclusions one model generation apart. On Qwen3.6, layer pruning was survivable and $53 of healing recovered it. On Qwen3.8, the same layer cut was fatal without healing, but most of the n-gram table came out for free.

Total cloud spend: about $80 for Qwen3.6 and $8 for Qwen3.8.

## In progress

| folder | question | state |
|---|---|---|
| [`healing-schedules/`](healing-schedules/) | After pruning, which healing schedule (whole network, block-wise, layer-wise, adaptive, random windows) recovers the model fastest per FLOP? | 15 schedules on a 25%-pruned Qwen3.5-2B, one seed: whole-network distillation with a cosine-decayed learning rate healed fastest and best (47% of the loss gap in 6e15 FLOPs); block-wise schedules took 4–7× the FLOPs to close a quarter of it. Stock Qwen3.5-0.8B still beats every healed model. See [findings.md](healing-schedules/findings.md). [Adaptive MLP follow-up closed](healing-schedules/adaptive-mlp/README.md). |
| [`manifold-compression/`](manifold-compression/) | Can a big model's activations be projected onto a smaller architecture to give a usable small model for a few dollars? | A Qwen3.5 2B → 0.8B projection beats the stock 0.8B on perplexity (13.85 vs 15.48), but loops in open-ended generation. Distillation has not fixed the loops yet. See [findings.md](manifold-compression/findings.md). |
| [`manifold-compression/`](manifold-compression/carve-record.md) (MoE carve) | Can a dense Qwen3.5-9B be carved into a mixture of experts, 24 of 96 MLP experts per token, and beat dense models of its active size? | Healed in four-layer pieces, then trained end to end on plain text for 1M tokens: it went from 41% to 80% of the 9B's benchmark accuracy above chance. MMLU is 50.0 against Qwen3.5-2B's 53.4; the four-benchmark average is above the 2B, partly from question format. It still runs 3.3B parameters per token against the 2B's 1.4B. See [carve-record.md](manifold-compression/carve-record.md). |
| [`asd-ste100/`](asd-ste100/) | A tiny non-autoregressive editor that rewrites English into ASD-STE100 Simplified Technical English | Lexicon, checker and model tokenizer/slotter are built. Strict vocabulary/copy gates retain 13,414 teacher-corpus pairs and 610,642 checker-only local augmentation pairs. The model is not built yet. See [HANDOFF.md](asd-ste100/HANDOFF.md). |
| [`ternary-embedder/`](ternary-embedder/) | A text-embedding model with ternary weights and int8 activations, sized for the Strix NPU | The first training grid is done. The 2 × 384 model matches all-MiniLM-L6-v2 on STS and is 5.1 points lower on retrieval. No NPU engine yet. |
| [`sprite-diffusion/`](sprite-diffusion/) | A 24M-parameter diffusion transformer for 32x32 RGBA pixel-art sprites on the AMD XDNA2 NPU | Generates 64-sprite sheets in about 5 seconds at 8 steps. Sampling defaults are 16 steps normally and 8 for fast mode; data coverage and balanced training are ongoing. Weights stay local. See [README](sprite-diffusion/README.md). |
| [`npu-kernel-coder/`](npu-kernel-coder/) | Fine-tune a small open MoE to write AMD XDNA2 NPU kernels | Scoping only. See [plan.md](npu-kernel-coder/plan.md). |
| [`flux-conditioning/`](flux-conditioning/) | Make FLUX.2 [klein] 4B cheaper on the NPU: a compact text encoder and a small prompt enricher instead of the 4B text encoder and LLM prompt rewriting, plus a depth-pruned denoiser | The compact encoder (Qwen3-Embedding-0.6B + ridge probe, R² 0.927) works on CPU; its NPU port is next. The 32M enricher runs on the NPU in 0.87 s per prompt, against 12.8 s for stock LLM rewriting. The pruned denoiser is done and listed above as Trim17. See [ENRICHER_V2.md](flux-conditioning/ENRICHER_V2.md). |
| [`encoded-memory/`](encoded-memory/) | Can a frozen small Llama read new facts from retrieved, encoded memory vectors? | Two SmolLM2-360M pilots did not pass the encoder gate: correct and wrong memories both scored 2/16 after fixing insertion placement, versus 15/16 with source text. See [the report](encoded-memory/results/smol360-reference/report.md). |

## Failed experiments

| folder | question | result |
|---|---|---|
| [`mow-nested-width/`](mow-nested-width/) | Do nested variable-width MLPs with a router ("Mixture of Widths") beat mixture-of-experts at matched cost? | No. Routed MoW is worse than a plain fixed width at every compute level, and the specialization predictions were refuted. One side result held: one nested weight matrix matches four separately trained dense widths. See [README](mow-nested-width/README.md). |
| [`ternary/`](ternary/) | Can post-training ternary quantization reproduce Prism's Ternary-Bonsai-1.7B from Qwen3-1.7B? | No. Every post-training method collapses the model (wikitext perplexity 63k–297k against 16.8 for the parent). Bonsai keeps 18.3, so its weights came from fine-tuning, not rounding. See [results/summary.md](ternary/results/summary.md). |

## Shared tools

[`bench/`](bench/) is the shared benchmark harness: tool use, GSM8K, MMLU, perplexity, IFEval and MT-Bench (Haiku as judge), plus pod scripts and the result logs. See [bench/README.md](bench/README.md).

Model weights, adapters and quantized builds are not in this repo. Use the Hugging Face links above.

## License

Code is Apache-2.0. See [LICENSE](LICENSE). The exception is [`titler/`](titler/), which is dual-licensed under MIT or Apache-2.0, at your option ([LICENSE-MIT](titler/LICENSE-MIT), [LICENSE-APACHE](titler/LICENSE-APACHE)). Model weights are on Hugging Face under their own licenses: Apache-2.0 for the Qwen3.6 derivative, MIT or Apache-2.0 for titler, and qwen-community-1.0 for the Qwen3.8 derivative.
