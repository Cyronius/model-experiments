# uncanny-valley-ai-voice: a robot voice in two small models

A stylized robot voice (a robotic lead with a quiet octave-down bass layer) was first built as a large pipeline:
an LLM writes a phone score with durations and pauses, and a Piper carrier voice is run through robot, timbre,
pitch-shift and octave-layer effects. This experiment distilled that pipeline into two small CPU models:

- **Timing student:** 563k parameters, plain JS. Phones, stress and a speaking direction go in; per-phone durations
  and pauses come out.
- **Voice student:** 12.7M parameters, one ONNX graph with its own harmonic-plus-noise synthesizer. A phone score
  goes in; 24 kHz audio comes out.

Weights and a Node runtime: [Hugging Face](https://huggingface.co/Cyronius/uncanny-valley-ai-voice). Code:
[`distillation/`](distillation/). The teacher pipeline and the browser score editor are the rest of this folder.

## Result

Whisper word error rate on 200 held-out sentences that appear in neither training corpus (base.en / small.en):

| System | WER |
|---|---|
| Large teacher pipeline | 5.9 / 2.2 |
| Small chain, PyTorch voice (mean of 2 noise seeds) | 6.55 / 3.2 |
| Small chain, ONNX fp32 (mean of 3) | 7.4 / 3.6 |
| Small chain, ONNX int8 (mean of 2) | 7.75 / 3.45 |

Voice speed on one CPU thread over 473 s of audio:

| Voice | ms per second of audio |
|---|---|
| PyTorch | 33.2 |
| ONNX fp32 | 16.5 |
| ONNX int8 | 11.2 |

The timing student adds about 10 ms per sentence, so a 3 s sentence takes about 45 ms end to end.

## How the WER came down

The chain started at 16.2% base.en WER (on an early 80-line set) and reached 6.7 / 3.0 over 13 iterations of
render → Whisper → read the errors → fix. The changes that mattered:

| Change | Chain WER after |
|---|---|
| Pauses only at clause ends; the timing labels had a pause after almost every word | 16.2 → 11.7 (base.en) |
| Voice fine-tuned on chain-style scores | 12.2 / 7.1 |
| Phone-map fixes, and timing learned from teacher durations scaled per direction instead of from the LLM's labels | 11.3 / 5.2 |
| Render with the right platform conditioning (one embedding had seen 28 lines, the other about 5,000) | 8.9 / 4.7 |
| Voice widened from 4.9M to 12.7M parameters | 6.7 / 3.0 |

## What did not work, and what that showed

- **The LLM as timing teacher.** Its tempo barely moved with the direction (class rates 0.943–0.971), its clause
  pauses were the same for every class, and labelling was slow (96–227 s per sentence). The timing student now learns
  from the teacher voice's own durations, scaled per direction class. With that, the big voice reading the timing
  student's scores scores 5.4 / 2.7, so timing is no longer the gap.
- **Training the 4.9M voice longer** (12k more steps): no gain (8.7 / 4.7, then 9.5 / 4.7).
- **A learned-phase residual plus an adversarial critic** for sharper consonants: worse (12.5 / 5.7).
- **Finer synth frames** (2.5 ms instead of 5 ms): no gain.
- **Synth ceiling test.** Fitting the synthesizer's parameters directly to each teacher clip gave 10.6 / 6.7,
  against 11.9 / 6.3 for the teacher and 14.4 / 7.9 for the trained voice on the same 48 lines. The synthesizer can
  carry the teacher's intelligibility; the network that predicts its parameters was the limit. That is why widening
  the network worked when training longer did not.

## ONNX and int8

- **Speed comes from the synthesizer, not int8.** The PyTorch synthesizer computed 200 sines per sample and took
  three-quarters of the time. In the ONNX graph:
  - lead and bass share one bank of 160 sines, because lead harmonic *j* is bass harmonic 2*j*;
  - amplitudes are blended per 5 ms block with matrix multiplies instead of being stretched to every sample;
  - the noise inverse FFT is a matrix multiply.

  With the same noise phases, ONNX fp32 matches PyTorch to within 5e-4 per sample.
- **int8 covers only the network's Conv and MatMul weights** (static QDQ, calibrated on 64 training scores); the
  synthesizer stays in float. It cut the file from 52 MB to 15 MB and the time from 16.5 to 11.2 ms per audio second.
- **Run-to-run noise.** The synthesizer's random noise phases alone move a single run's base.en WER by up to
  1.4 points. The first 6.7 / 3.0 was one draw, so the table above uses averages over seeds. ONNX still sits about
  0.4 behind PyTorch on small.en; with 2–3 runs each, that is not clearly real.

## Remaining errors

- Mostly consonants: gate → day, gust → dust, thick → fix.
- A sentence-initial "A" is heard as "The" in 6 of 200 sentences on small.en; the big voice has 2. Those sentences'
  scores match the teacher's, so the cause is the voice rendering, not the timing.
