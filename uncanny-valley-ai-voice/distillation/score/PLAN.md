# Distill Qwen into a five million parameter voice-score model

Build a small CPU model that takes text and optional delivery direction and returns a valid v1 voice score. Keep the score editable and usable by the existing renderers. Aim for about 5 million trainable parameters and measure whether a smaller student preserves the same behavior.

## Teacher and baseline

- Start with `score-generator/api.mjs` and `score-generator/config.mjs`. Use the existing Qwen3.6-35B-A3B Q4 teacher path, score prompt, parser, and validator. Record the actual model identifier and prompt revision with generated labels.
- Use the existing eSpeak path for the input phonemes and `score-generator/phoneme-durations.mjs` for deterministic duration priors. Keep this baseline runnable so it can show which timing and pitch choices the student learns.
- Use `voice-presets/uncanny-valley-ai-voice/reference.txt` and `reference.score` as an integration fixture. Label its source separately from Qwen examples.

## Implementation

1. Implement a replayable teacher-data pipeline. Cache input text, direction, validated score, model and prompt versions, and alignment diagnostics. Align the deterministic phone stream to the teacher output, retain pronunciation disagreements for inspection, and exclude ambiguous matches from phone-level regression. Split by source text before expanding delivery directions or near-duplicate templates.
2. Train a compact phoneme encoder with a small direction encoder, initially covering neutral, calm, deadpan, and emphatic delivery. Predict per-phone duration adjustments, pause placement and length, and a small number of voiced pitch control points. Keep punctuation and word boundaries as features. Serialize and validate v1 scores in ordinary code. Test direction paraphrases and exercise pronunciation exceptions, numerals, and names.
3. Compare a smaller convolutional or transformer baseline with a student near 5M parameters. Count all trainable parameters, including style conditioning. Export the simplest CPU model that meets the quality checks, with a CLI that takes text and optional direction and emits a score consumed by the current renderer.

## Evaluation

- Report validation rate, duration and pause errors, and voiced pitch error in cents on held-out text and direction paraphrases. Inspect repeated phrases and unusual pronunciations alongside the aggregate metrics.
- Render identical inputs with the heuristic baseline, Qwen, and the student through one fixed renderer. Compare intelligibility, pacing, and response to direction. Measure score-generation latency separately from rendering and record CPU, model size, and parameter count.

## First checkpoint

Work under `distillation/score/` and read the shared renderer and score contract from the repository root. Build and run a small offline, fixture-backed smoke test that exercises normalization, alignment, score serialization, and validation before starting a teacher server or collecting a corpus. Coordinate shared-port use, GPU work, large downloads, and benchmarks through Arbiter. Keep credentials out of datasets and logs. Leave reproducible commands and measured results in this project directory.
