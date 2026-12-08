# Distill the uncanny-valley-ai-voice voice

Build a phoneme- and prosody-conditioned speech renderer for the approved uncanny-valley-ai-voice voice. Use the final hybrid audio as the acoustic teacher. Preserve the pacing, pitch, intelligibility, and selective octave-down reinforcement heard in the approved clip.

## Teacher and reference

- Start with `voice-presets/uncanny-valley-ai-voice/preset.json`, `reference.wav`, `reference.txt`, and `reference.score`. Use the preset and recorded reference to verify the exact approved settings and any cached teacher inputs.
- Use `score-generator/hybrid.py` and `score-generator/hybrid-source.mjs` to reproduce labels. The hybrid uses Piper Lessac Medium as its carrier and combines it with the robot timbre, smoothing, sibilant shaping, and selective octave-down layer. Keep raw Piper as an alignment and listening baseline.
- The existing hybrid generates its own timing score. Inspect how it uses duration and pitch, then prototype an adapter that accepts a validated v1 score. Verify that changing a phone duration, a pause, or a voiced pitch target changes the corresponding rendered region. Establish the approved clip's reproduction separately, using its original settings.

## Implementation

1. Build a pilot of roughly 20–50 varied sentences with disjoint train, validation, and listening text. Include short stops and clusters such as the /pʃ/ in “optional,” /s/ and /ʃ/, deliberate pauses, numerals, and names. Record the input score, teacher fingerprint and preset, sample rate, alignment, and final waveform. Capture lead F0 before the octave layer and the layer's gate or stem when accessible so pitch and octave placement can be supervised separately.
2. Start with a compact duration- and pitch-conditioned acoustic model and a lightweight vocoder. Compare learning the lead plus applying the existing octave DSP with learning the final mix directly. Condition on score timings, pauses, and pitch so the renderer can accept either Qwen or the separate score student's output. Profile parameter count, model size, and CPU speed before scaling.
3. Expand the corpus once the reference and pilot checks pass. Export a local renderer that accepts a v1 score and writes a WAV suitable for the existing playback path. Keep the approved reference and its preset available for comparisons.

## Evaluation

- Listen to the same held-out lines rendered by the hybrid teacher, raw Piper, and the student. Include the approved reference and short diagnostic clips for sibilant hiss, stop-cluster clarity, boundary clicks, and octave-down placement. Use transcription as a secondary intelligibility measure.
- Measure duration and pause adherence, lead F0 where available, octave placement and relative level, and real-time factor. Test a pair of deliberately edited scores to verify that the renderer follows both duration and pitch changes. Report where the student differs audibly from the approved voice.

## First checkpoint

Work under `distillation/voice/` and read the shared preset and hybrid renderer from the repository root. Verify the reference asset and run a three-utterance local pilot against the existing teacher, using the cached Lessac model if present. Show one timing or pitch perturbation through the score-conditioned adapter before scaling the dataset. Coordinate shared-port use, GPU work, large downloads, and benchmarks through Arbiter. Leave reproducible commands and measured results in this project directory.
