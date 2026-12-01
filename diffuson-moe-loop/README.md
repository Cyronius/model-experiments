# Looped diffusion language model

Results so far (domain specialists on a Qwen3-0.6B block-diffusion model): [findings.md](findings.md).

## Eight-layer expert banks

The full-depth experiment keeps Qwen's 28-layer path. Layers 0–1 and 26–27, embeddings, final norm, and vocabulary head are shared. The three candidate banks cover layers 2–9, 10–17, and 18–25. Each run trains one bank while all other weights stay frozen at the dense checkpoint.

`train_bank.py` copies the active bank eight times. Each expert trains independently on one band of four remaining-mask counts (1–4, 5–8, …, 29–32). A single expert processes the entire sequence for each denoising step. The runner first checks that all eight initial routes exactly match dense Qwen. It saves one checkpoint per expert and can resume at those boundaries. Evaluation covers the original dense path, the scheduled path, a shifted schedule, and all eight fixed paths across all eight bands.

```sh
python diffuson-moe-loop/train_bank.py --bank middle --qwen-init /path/to/local/snapshot \
  --train wiki.train.raw --valid wiki.valid.raw --device cuda --bf16 \
  --out diffuson-moe-loop/runs/qwen-middle-bank
```

`eval_bank.py` compares two completed bank runs on a separate test file. It chooses the best fixed expert and the best expert for each mask band using validation loss, then keeps those choices fixed for the test. It also samples the same prompts at 16 and 32 denoising steps with the standard run settings.

```sh
python diffuson-moe-loop/eval_bank.py --short runs/short-bank --long runs/long-bank \
  --test wiki.test.raw --device cuda --out runs/long-bank/test-report.json
```

## Shared recurrent core pilot

One recurrent Transformer core denoises a 32-token block. The prefix uses block-causal attention, and the active block attends bidirectionally within itself and to the prefix. The shared core runs again at each denoising step. With multiple core passes per step, the shortlist stays fixed across all passes.

The pilot compares three policies on the same training windows, random masks, initialization, and sampling schedule.

| Policy | Eligible expert MLPs for each active block |
| --- | --- |
| Scheduled | A pair determined by the number of masks remaining, with a different pair for each of four phases |
| Fixed | The same pair throughout denoising |
| Unrestricted | All eight experts |

Tokens pick one expert from the eligible set. The model gathers those tokens and runs only the MLPs they select. Each batch uses a common mask count and therefore one shortlist. The scheduled run also evaluates a cyclic shift of the four pairs with the same model weights.

## Run

Use a Python environment with PyTorch 2.4 or later. In this repo, `target/manifold-rocm/env/bin/python` is one such environment.

```sh
python diffuson-moe-loop/pilot.py --smoke
python -m unittest discover -s diffuson-moe-loop -q
```

For the byte-level pilot, provide separate training and validation UTF-8 files. With the default prefix length, each split needs at least one file with 64 tokens. Teacher-written continuations can be included among the training files.

```sh
python diffuson-moe-loop/pilot.py \
  --train train.txt --valid valid.txt --steps 1000 \
  --out diffuson-moe-loop/runs/byte-pilot
```

For Qwen tokenization and warm initialization, install `safetensors` and `tokenizers` in that environment and add `--qwen-init /path/to/local/snapshot`. The loader copies a single layer's attention, norms, and shared MLP, along with the tied embeddings and final norm. The phase embedding, router, and residual experts are initialized by the pilot. The starting checkpoint for this experiment is [Qwen3-0.6B block diffusion](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1).

For the dense reference, add `--routing dense` and use a Python environment with Transformers. This runs all the original layers with the checkpoint's mask token and the pilot's block-attention mask. Use `--steps 0 --routing scheduled` to evaluate the recurrent warm start before training. Both evaluations require only `--valid`. The same `--seed`, `--batch-size`, and `--prefix-size` give both models the same held-out tokens and masks.

## Read the results

The JSON report contains held-out masked cross-entropy and accuracy by phase, generated continuations, and step-by-step traces of the shortlist and dispatched experts. `expert_weight_bytes` counts the stored weight footprint of distinct dispatched experts. Hardware traffic requires a device profiler. The runner recomputes prefix state each step.

Set `--generation-samples` to evaluate multiple held-out prompts and `--generation-blocks` to generate longer continuations. Use `--load path/to/student.pt --routing POLICY` with the same tokenizer and core pass count to re-evaluate a trained student at different `--sample-steps`. The two tests for specialization are improvement over the fixed pair and loss of quality when the scheduled pairs are shifted.
