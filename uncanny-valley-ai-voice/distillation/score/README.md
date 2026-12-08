# Score student: status and results

Goal and design are in [PLAN.md](PLAN.md). This file records what exists, how to rerun it, and what was measured on 2026-12-01.
Machine: AMD Ryzen AI 9 HX PRO 370, 12 cores / 24 threads, 88 GB RAM, no discrete GPU. Node 24.9, Python 3.11, torch 2.13 (CPU).

**Read this first.** Only **3** Qwen labels exist. The student numbers below come from **heuristic-baseline labels** (`source.kind = "heuristic-baseline"`), which check the pipeline and the model's capacity. They say nothing yet about how well a student copies Qwen.

## Commands

All paths are relative to `distillation/score/`. Heavy steps ran under Arbiter (see the last section).

```bash
node --test smoke.test.mjs                      # offline: contract, text, alignment, baseline, cache, renderer, runtime (32 tests, ~1 s)
node make-bootstrap.mjs                         # heuristic labels for all 708 requests -> data/bootstrap-labels.jsonl
bash teacher-run.sh --limit 3                   # Qwen labels via the root generator -> data/qwen-labels.jsonl (needs LM Studio; hold gpu + port-1234 first)
node collect.mjs --replay                       # re-read cached labels with no server
node export-dataset.mjs --inputs data/bootstrap-labels.jsonl --out data/ds-bootstrap.json
(cd student && python train.py --data ../data/ds-bootstrap.json --config full --out ../out/student-full-bootstrap)
node evaluate.mjs --model out/student-full-bootstrap --data data/ds-bootstrap.json --split test --latency --out results/bootstrap-full-test.json
node student-cli.mjs --model out/student-full-bootstrap --text "Hello, robot." --direction "Speak in a low, flat voice" --output hello.score
node ../../score-generator/cli.mjs play hello.score
node compare-render.mjs --model out/student-full-bootstrap --cache data/qwen-labels.jsonl
```

`student/make_fixture.py` rebuilds `fixtures/tiny-student.*`, the seeded model the smoke test uses to pin the JS runtime to torch. `parity.mjs` does the same check for a full model.

## What was built

| Piece | File |
|---|---|
| Score contract adapter (renderer `parseScore` and generator `formatScore`) | `lib/contract.mjs` |
| Text and direction normalization, split by source text | `lib/text.mjs` |
| eSpeak phone stream with word, clause, stress, and punctuation features | `lib/phones.mjs` |
| Phone alignment with ambiguity detection, pause placement, targets | `lib/align.mjs`, `lib/features.mjs` |
| Heuristic baseline (duration priors plus fixed styles) | `lib/baseline.mjs` |
| Replayable teacher cache (model, prompt revision, alignment stored) | `lib/teacher.mjs`, `collect.mjs` |
| Corpus: 127 source texts, 6 paraphrases per direction class | `corpus/` |
| Student: transformer, direction encoder, FiLM per layer | `student/model.py`, `student/train.py` |
| Dependency-free CPU runtime and score decoder | `lib/student.mjs` |
| CLI: text and optional direction in, v1 score out | `student-cli.mjs` |

## Findings that change the plan

1. **The generator contract is stricter than the renderer.** `formatScore` rejects scores above 160 events, and the approved reference fixture has 206. The renderer accepts it. Records carry both flags (`valid`, `generatorValid`). The reference fixture is labelled `fixture-reference` and is `valid` but not `generatorValid`.
2. **The reference fixture is eSpeak-derived.** It aligns to the deterministic phone stream with 197/197 exact matches. It tests the integration path. It does not test pronunciation disagreement.
3. **Qwen is slow and its phones disagree with eSpeak.** Latency per label was 227 s, 96 s, and 140 s (3 requests, `qwen3.6-35b-a3b-q4`, reasoning off, context 8192). The full list of 708 requests would take about 29 hours. All three scores were valid v1 scores. Phone agreement with eSpeak was 10/13, 11/13, and 11/13. One score repeated the word "light". Qwen also placed pauses inside words in all three. Ambiguous phones and pauses are masked, as the plan requires. The first alignment rule counted only reference matches, so it passed the repeated word. A test now covers that case.
4. **Direction wording does not generalize from four phrases per class.** With plain hashed words, pitch error on unseen paraphrases was 120 cents against 4 cents on seen ones. Character trigrams, token dropout, and same-class wording augmentation cut it to 56 cents for the 5M model. Neutral still drifts (+78 cents against +13 expected).

## Measured results (bootstrap labels, test split, 168 examples)

Raw output: `results/bootstrap-full-test.json`, `results/bootstrap-small-test.json`.

| | 5M student (`full`) | 0.56M (`small`) | Baseline |
|---|---|---|---|
| Trainable parameters (all, incl. direction encoder and FiLM) | 5,023,813 | 563,237 | none |
| Weights file (float32) | 20.1 MB | 2.25 MB | none |
| Validation rate (renderer and generator contract) | 100% | 100% | 100% |
| Duration MAE, all test examples | 3.1 ms | 4.4 ms | 0 (it made the labels) |
| Pause F1 / pause length MAE where both have a pause | 1.00 / 21 ms | 0.96 / 37 ms | 1.00 / 0 |
| Pitch error, seen paraphrases | 12 cents | 19 cents | 0 |
| Pitch error, held-out paraphrases | 56 cents | 92 cents | 0 |
| Model time per line, median (p95) | 218 ms (228) | 24 ms (28) | not measured |

Phonemizing took 0.4 ms median. Rendering a score to WAV took about 90–180 ms. Model time is naive single-threaded JavaScript on the CPU above. A matrix library or float16 weights would cut it.

The baseline error is zero by construction, because the baseline wrote these labels. Do not read it as a quality bar for Qwen.

`results/compare-render.json` lists baseline, Qwen, and student scores for one text under three directions, all rendered by `score-generator/render.mjs`. Nobody has listened to them yet. Intelligibility and pacing need a listening pass.

## 2026-12-02: eSpeak-phones teacher on the Linux host (mightymouse)

**Decision (user, 2026-12-02):** Qwen no longer writes the pronunciation. eSpeak fixes the phones and Qwen chooses only per-phone duration, pitch points, and the pause after each word. The student reads eSpeak phones anyway, so it could never learn Qwen's pronunciations. This replaces the plan's "existing score prompt". The old prompt still works with `--mode free`.

- `lib/teacher-phones.mjs` builds a JSON schema for each request. The phones are `const` entries inside `prefixItems` tuples, so the server's grammar enforces the exact eSpeak sequence, and unvoiced phones get `maxItems: 0` pitch. The reply becomes a v1 score through the same `formatScore`, and is checked again in code. Labels go to `data/qwen-labels-phones.jsonl` with `source.kind = "qwen-espeak-phones"`, the prompt revision, and the sampling settings (temperature 0.7, top_p 0.8, the Qwen non-thinking values).
- Teacher: `/home/cyrus/models/qwen36moe/gguf/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` served by llama.cpp (`teacher-server.sh`, Vulkan, `--reasoning off`). This is **UD-Q4_K_S**, not the Q4_K_M that LM Studio used on Windows. The model id `qwen3.6-35b-a3b-ud-q4_k_s` is in every record and in the cache key, so the two never mix.
- `collect.mjs` now takes `--mode`, `--concurrency N`, and visits requests in hash order, so a partial run covers texts, splits, and direction classes evenly. `collect-loop.sh` repeats GPU phases of about 22 minutes under `arbiter run gpu` until no new labels arrive. Its log is `data/collect-loop.log`.
- Smoke test: 33 tests (one added for eSpeak-phones mode: the schema fixes the phones, every phone aligns, and a changed phone is rejected and stored as a failure).

### CPU pilot (3 labels, llama.cpp CPU build, 16 threads, `data/pilot-cpu-phones.jsonl`)

| Text | Direction | Valid / generator-valid | Phone match | Time | Reply tokens |
|---|---|---|---|---|---|
| Maybe. | emphatic | yes / yes | 4/4 | 59 s | 274 |
| Mr. Okonkwo arrived from Lagos this morning. | emphatic (held-out) | yes / yes | 35/35 | 297 s | 2595 |
| Watch out for the step! | emphatic | yes / yes | 13/13 | 93 s | 779 |

Every phone aligns and no pause falls inside a word, compared with 10–11 of 13 phones matching under the old prompt. CPU generation ran at 5–9 tokens per second. The long reply came from pretty-printed JSON, so the prompt now asks for compact JSON on one line, which changes the prompt revision. Qwen still starts from the reference averages (for example `m` 64 ms, `s` 78 ms) and raises pitch on stressed words for emphasis.

### Full Qwen corpus (2026-12-03): 708 of 708 labels

- Collected by `collect-loop.sh` in 4 GPU phases (220 + 234 + 219 + 35 labels), with 4 parallel slots on llama.cpp Vulkan. About 10 labels per minute while the loop held the GPU: 24 s median per label (p95 37 s), 747 reply tokens median. The Windows CPU estimate was 29 hours. Wall time was 20:37 to 03:18, almost all of it spent queueing behind other sessions' GPU work.
- **0 failed, 0 invalid, 0 unusable, 0 ambiguous phones.** `export-dataset.mjs` keeps all 708 (train 408 / val 132 / test 168): `data/ds-qwen-phones.json`.
- `export-dataset.mjs` now recovers the paraphrase index from the request list when a record lacks it. Without it, the seen and held-out paraphrase metrics were empty.
- `student/train.py` gained `--select best|last` (default `best`). `best` exports the epoch with the lowest weighted validation loss. Pitch validation loss stops improving early while training loss keeps falling, which is overfitting.
- Training: `$PY train.py --data ../data/ds-qwen-phones.json --config full|small --out ../out/student-<config>-qwen`, CPU torch, 4 threads, under `arbiter run cpu-train`. Evaluation: `node evaluate.mjs --model out/student-<config>-qwen --data data/ds-qwen-phones.json --split test --out results/qwen-<config>-test.json`.

**Results on Qwen labels, test split (168 examples). Raw output: `results/qwen-full-test.json`, `results/qwen-small-test.json`.**

| | 5M (`full`) | 0.56M (`small`) | Heuristic baseline |
|---|---|---|---|
| Validation rate | 100% | 100% | 100% |
| Duration MAE (all / seen paraphrase / held-out) | 5.1 / 4.7 / 5.4 ms | 4.6 / 4.0 / 4.8 ms | 6.8 ms |
| Pause F1 / length MAE where both pause | 0.99 / 35 ms | 0.99 / 32 ms | 0.04 / 145 ms |
| Pitch MAE (all / seen / held-out) | 112 / 105 / 115 cents | 110 / 105 / 113 cents | 146 cents |
| Exported epoch (of 40) | 18 | 20 | |

Selecting the last epoch instead gives `full` 4.4 ms duration and 118 cents pitch, and `small` 4.6 ms and 114 cents. **Recommendation: export `small`.** It is as good as or better than `full` on every metric, at a ninth of the size.

### What the Qwen labels teach (and do not)

1. **Pauses are the main thing Qwen adds over the baseline.** 87% of words are followed by a pause, mostly about 100 ms, whatever the direction. The students copy this closely (F1 0.99). Audibly it gives a word-by-word robot cadence.
2. **Durations barely respond to direction.** Average time per phone including pauses is 107 ms for emphatic, 110 neutral, 113 deadpan, and 118 calm. Qwen starts from the reference averages and changes them little.
3. **Pitch is flat at 145 Hz for neutral, deadpan, and nearly so for calm. Emphatic pitch is mostly noise.** For emphatic lines the average pitch of an utterance varies by 315 cents (standard deviation) across lines. It depends strongly on the wording: "Speak with strong emphasis" averages +147 cents, "Excited and strong…" +615. Even within one wording the spread is 150–380 cents, and it does not correlate with length. A predictor that outputs only the training mean for each direction class scores 90 cents on the test pitch endpoints, better than either student (about 110). The students under-predict emphatic pitch (+58 to +121 cents against Qwen's +398). Some of this noise probably comes from sampling at temperature 0.7.
4. **Next options for pitch (decision needed):** relabel the pitch with greedy decoding (temperature 0) or average several samples to remove sampling noise; or replace emphatic pitch targets with a smoothed per-paraphrase register. Either needs about 2 hours of GPU time for a full relabel.

Listening set: `out/listen-qwen-small/` holds baseline, Qwen, and `small` student WAVs and scores for 3 test texts × 4 directions (`results/listen-qwen-small.json`). Nobody has listened to them yet.

### Listening through the Piper bass hybrid (2026-12-03)
- The formant robot renderer (`score-generator/render.mjs`) is hard to understand; judge timing by ear through the hybrid instead: `.voice-venv/bin/python distillation/score/listen_hybrid.py` (repo root, about 35 s on CPU). Output: `out/listen-qwen-small-hybrid/`, including each sentence with the hybrid's own Piper timing (`*-hybridteacher.wav`).
- The hybrid only shapes robot audio that ends in a pause (`hybrid.shape_robot`), and its own scores always end with `pause 200ms`. Student and Qwen scores usually end on a phone, so the script appends that pause; without it the adapter raises "silent audio".
- The hybrid takes pitch from the Piper carrier and ignores score pitch (see `../voice/README.md`), so only durations and pauses from these scores are audible.
- First listen (user): much better than the formant renders; both the timing model and the voice need fine-tuning.

### Chained small models (2026-12-03)
`node distillation/score/chain.mjs --text "..." --direction "..." --out-dir DIR` (or `--items items.jsonl`): timing student `out/student-small-qwen` (0.56M params) then the voice student `../voice/work/student/f0s-v2-oct07/ckpt.pt` (4.9M, octave level 0.7) through `chain_voice.py`. No LLM, Piper or FFmpeg (learned octave mode). The voice student reads stress only from the hybrid's vowel marker, so `chain.mjs` keeps the timing student's durations and pauses, writes 155 Hz on primary-stressed vowels and 140 Hz on other vowels, and ends with a 200 ms pause. CPU: about 15–30 ms timing + 120–230 ms voice for a 3–4 s sentence (1 thread, unmeasured window).

Whisper base.en WER (`results/chain-asr.json`, octave 0.7 everywhere; tiny sets, rough):

| Voice | Timing | n | WER |
|---|---|---|---|
| hybrid (big) | hybrid's own | 3 | 21.4% |
| hybrid (big) | Qwen | 12 | 25.0% |
| hybrid (big) | timing student | 12 | 20.5% |
| voice student | hybrid's own | 3 | 21.4% |
| voice student | timing student (chain) | 12 | 39.3% |
| voice student | timing student, 4 new sentences | 4 | 14.3% |

Each part alone is near the big pipeline; together they lose. The voice student was trained only on the hybrid's timing (fast, few pauses); the timing student's scores are about 40% longer with a pause after most words, which is outside that training set. First listen (user): the big hybrid with its own timing is the easiest to understand.

### STT improvement loop (2026-12-04)
Result: the chain (timing student `out/student-small-syn2` + voice `../voice/work/student/v6-wide/ckpt-final.pt`, now the `chain.mjs` defaults) is within 0.8 points of the big hybrid on both Whisper judges. Exported to `/home/cyrus/models/uncanny-valley-ai-voice/`. CPU: about 15 ms timing + 135 ms voice per 2.4 s sentence, one thread; the wider voice is no slower because the synth dominates.

Harness: `distillation/pipeline/run.sh NAME [chain.mjs args]` renders 200 held-out sentences (`pipeline/holdout.txt`, in neither corpus) through the big hybrid, the chain, and the mixes, then `pipeline/stt.py` scores them with Whisper base.en and small.en (WER, capped at 1.0 per sentence because base.en sometimes loops). Big-voice renders vary by about ±1 point from run to run.

| Iteration | Change | Chain WER base.en / small.en |
|---|---|---|
| it0 | chain as of 2026-12-03 (Qwen timing student, f0s-v3 voice) | worst; dropped function words after every-word pauses |
| it1 | pauses only at eSpeak clause ends (150 ms, 200 ms final) | 16.2 → 11.7 on base.en (80 lines) |
| it2 | voice fine-tuned on chain-style scores (`chain-v1`) | 12.2 / 7.1 |
| it6 | phone-map fixes (BATH `aa`→æ, CURE `U@`→ʊɹ, NEAR `i@3`→ɪɹ) + timing student on hybrid durations × class tempo (`out/student-small-syn2`) | 11.3 / 5.2 |
| it7 | voice v5: learned-phase residual + adversarial critic | 12.5 / 5.7 (rejected) |
| it8 | render with the Linux platform embedding (`--platform linux`, now the default) | **8.9 / 4.7** |
| it9–10 | same 4.9M voice trained 12k more steps (`v6-long`) | 8.7 / 4.7, final 9.5 / 4.7 (no gain) |
| it11 | 12.7M voice (`--width 320`, from scratch), step 14k of 30k (`v6-wide`) | 8.1 / 4.0 |
| it12 | `v6-wide` step 22k | 6.9 / 4.1 |
| **it13** | **`v6-wide` final (30k steps); small voice on teacher timing: 6.3 / 2.7** | **6.7 / 3.0** |
| reference | big hybrid with its own timing | 5.9 / 2.2 |

Findings:
- Qwen's tempo barely moves with direction (class rates 0.943–0.971) and its clause pauses are the same for every class, so the timing student now learns from hybrid (Piper) durations scaled by class tempo. The big voice on the timing student's scores scores 5.4 / 2.7, so timing is no longer the gap.
- The voice student's Windows platform embedding saw only 28 training lines; the Linux one saw about 5,000. Rendering with Windows cost about 2.4 points of base.en WER.
- Synth ceiling (`pipeline/synth_ceiling.py`, 48 training lines): fitting the harmonic-plus-noise synth parameters directly to each teacher clip gives 10.6 / 6.7 against the teacher's 11.9 / 6.3 and the trained voice's 14.4 / 7.9. The synth can carry the teacher's intelligibility; the network that predicts its parameters is the limit. A wider network (12.7M) closes most of the gap where longer training at 4.9M did not. Remaining errors are mostly consonants (gate→day, gust→dust, thick→fix) and sentence-initial "A" heard as "The" (6 of 200 on small.en; the big voice has 2). The scores for those sentences match the teacher's, so it is the voice, not the timing.

## Not done yet

- ~~A real Qwen corpus~~ (done 2026-12-03, see above). Old note: `arbiter hold gpu port-1234 --eta 15m`, then `bash teacher-run.sh --max-minutes 12`, repeat. This yields about 5 labels per phase. Decide first whether to keep the existing prompt or give Qwen the eSpeak phones, so only timing and pitch vary. Constrained phones would raise the usable yield. It changes the plan's "existing score prompt", so it needs your decision.
- Training on Qwen labels, then the real held-out report: duration, pause, and pitch error in cents against Qwen, and a baseline-versus-student comparison on those labels.
- A listening pass on the rendered comparison clips.
- Choice between `full` and `small` for export. On the Qwen set the answer may differ from the bootstrap set, where `small` generalized worse across wording.
- Punctuation per word is `unknown` when eSpeak and whitespace words disagree (for example `$4.50`).
- Direction classes are the four named ones. Other directions, such as singing, are out of scope for this student.

## Arbiter use

The model load, collection, and training ran under Arbiter holds: `gpu` and `port-1234` for the Qwen run, and `cpu-train` for training. `arbiter run` failed on this machine with "Cannot initialize the Windows Job Object", so holds with explicit release were used. Another session's whole-machine measurement paused all commands for about 10 minutes. No credentials are written to datasets or logs. The cache stores model name, served model name, prompt hash, and reasoning setting, with no URL or key.

### ONNX voice (2026-12-06)
The voice runs in ONNX Runtime from Node (`score/lib/voice-onnx.mjs`, `onnxruntime-node`; `npm install` in `score/`), so `chain.mjs` needs no Python. `--voice torch` keeps the old path. Export: `voice/student/export_onnx.py` (checks wrapper and ORT against torch); int8: `voice/student/quantize_onnx.py` (static QDQ on network Conv/MatMul, synth and output conv left float). Runtime knobs: `--bass-level`, `--pitch-shift`, `--seed`.
The graph rewrites the synth for speed: lead and octave share one bank of 160 sines (lead harmonic j = octave harmonic 2j), amplitudes blend per 5 ms block by MatMul, the noise inverse FFT is a MatMul. With equal noise phases ONNX fp32 matches torch to 5e-4.
Whisper WER (base.en / small.en), mean over noise seeds: torch 6.55 / 3.2 (2 runs), fp32 7.4 / 3.6 (3), int8 7.75 / 3.45 (2); single runs spread up to 1.4 points on base.en from noise phases alone, so the earlier 6.7 / 3.0 was one draw. Speed, one thread: torch 33, fp32 16.5, int8 11.2 ms per audio second. Runs: `pipeline/runs/it14-*`, `it15-*`, `it16-*`.
