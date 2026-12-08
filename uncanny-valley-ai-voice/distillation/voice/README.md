# uncanny-valley-ai-voice distillation: first checkpoint

Date: 2026-12-01. Plan: [PLAN.md](PLAN.md). All commands run from `distillation/voice/` with the repo venv:
`PY=../../.voice-venv/Scripts/python.exe` (set `PYTHONIOENCODING=utf-8` on Windows).

## Commands

| Step | Command |
| --- | --- |
| Reproduce the approved clip | `$PY ../../score-generator/hybrid.py --text-file ../../voice-presets/uncanny-valley-ai-voice/reference.txt --output work/ref/repro.wav --score-output work/ref/repro.score` |
| Compare with the reference | `$PY tools/compare_ref.py ../../voice-presets/uncanny-valley-ai-voice/reference.wav ../../voice-presets/uncanny-valley-ai-voice/reference.score work/ref/repro.wav work/ref/repro.score` |
| Three-utterance pilot | `$PY tools/pilot_check.py` (output in `work/pilot3/`) |
| Edited-score checks | `$PY tools/perturb_check.py`, then `$PY tools/pitch_source_probe.py` |
| Piper noise probe | `$PY tools/nondeterminism_probe.py` |
| Pilot corpus (40 lines) | `$PY tools/build_pilot.py` (text in `corpus/pilot.json`, output in `work/pilot/`) |

The adapter is `tools/teacher.py`. `Teacher.render(text, score)` takes the text (for the Piper carrier) and a v1 score (timing, pauses, pitch). It returns the final mix, the lead before the octave layer, the octave stem, the octave gate, the robot stem, and the retimed carrier.

## Results

### Reference asset
- `reference.wav` SHA-256 matches `preset.json` (`e8f6b744…`). (Before 2026-12-03. The octave was then turned down and the reference re-rendered: see "Octave turned down" at the end. The clip checked here is now `reference-octave1.0.wav`.) The Lessac model SHA-256 matches (`5efe09e6…`). The model is cached in `.voice-models/`.
- The current teacher renders `reference.txt` to 16.67 s and 206 score rows. The labels equal `reference.score`.
- 15 of 206 durations differ from `reference.score` by 1 to 3 ms. The total differs by 1 ms. The waveform is not bit-equal (log-spectral distance 5.5).
- **Cause of the waveform gap:** Piper keeps a random-noise state inside one ONNX session. The first call in a fresh session is repeatable. Later calls differ (max sample gap 1.6 in the probe). Two separate runs of `hybrid.py` on the same text give the same score but different audio (distance 5.4). So the approved clip comes from an earlier session state. The student cannot match it bit for bit. Compare by listening and by metrics.
- Rubber Band (the pitch shifter in FFmpeg) is repeatable on identical input.

### Adapter equals the teacher
- The adapter uses a fresh Piper session per render. With the teacher's own score as input, the output equals the teacher output exactly. The check ran on 3 pilot lines and on all 40 corpus lines (max sample gap 0.0, 0 unaligned phones).
- `tools/teacher.py:octave_with_gate` is a copy of `hybrid.add_selective_octave` that also returns the gate. It matches the original exactly (gap 0.0).

### Edited scores (`work/pilot3/perturbations.json`)
| Edit | Result |
| --- | --- |
| u1: lengthen /oʊ/ by 80 ms | Length +80.0 ms. Audio after the edit, shifted by 80 ms, matches the base (distance 3.7). Unshifted foil: 11.0. Region before the edit: 3.3. |
| u3: lengthen a pause by 200 ms | Length +200.0 ms. Shifted tail 3.1. Unshifted foil 16.1. |
| u1: raise one vowel target by 70 Hz | **No effect.** Vowel F0 213.6 to 215.8 Hz. |
| u1: lower the same target by 40 Hz | **No effect.** 213.6 to 210.0 Hz. |

Distances are log-spectral RMS (STFT, 1024 points, 24 kHz). A repeat render gives 0.0, so non-zero values come from the edit. Some distance remains outside the edit because the global pitch ratio and the octave gate use the whole utterance.

### Finding: the teacher ignores score pitch
`tools/pitch_source_probe.py` on u1:
- Lead F0 is the Piper carrier F0 times about 0.78 (correlation of log F0: 0.993).
- The robot stem follows the score (152.8 Hz to 210.2 Hz after the +70 Hz edit), but the lead does not (216.5 to 217.0 Hz).
- The robot stem only gives the spectral envelope to the timbre morph (`hybrid.py:timbre_morph`). Then `pitch_ratio` moves the median to `pitchTargetHz` (165 Hz).
- The octave gate set (which phones get the octave) did not change for any edit.

So today the voice is duration-conditioned. Score pitch is not an input to the approved sound.

### Pilot corpus
- 40 distinct lines, 111.1 s of audio, 39 of 40 phone types. Splits are disjoint by sentence: train 28 lines (76.2 s), validation 6 (16.3 s), listening 6 (18.6 s).
- The listening set covers /pʃ/ ("optional"), /s/ and /ʃ/, stop clusters ("texts, facts"), short sentences with pauses, numerals and a name. Train also uses "optional", "Room 214" and "Anna and Marcus".
- Each line has: `input.score` (teacher score), `text.txt`, `teacher.wav`, `piper_raw.wav` (native 22.05 kHz baseline), `stems.npz` (final, lead before octave, octave stem, gate, retimed carrier, lead F0 every 10 ms), and `meta.json` (phone sample ranges, timings). `work/pilot/fingerprint.json` holds file hashes and the preset.
- Lead F0 median is 165 Hz (5th to 95th percentile: 114 to 232 Hz). 51% of frames are voiced. The octave gate covers 11% to 28% of samples (mean 21%).
- Total size: 34 MB.
- Teacher and adapter both took about 2.2 s per second of audio. Each run loads Piper (about 3 s) and starts Node twice. This is not a clean real-time factor.

## Decision needed before the model design

Pick one:

1. **Duration-only (keep the approved sound).** The student takes phones and durations. It learns pitch from the carrier habit. Pitch edits do nothing, as in the teacher. This is the smallest risk to the approved voice.
2. **Pitch-following teacher variant.** Add a time-varying pitch shift to the carrier, driven by the score, in the adapter only. Unedited teacher scores must still reproduce the approved sound. This needs a rule that maps the score values (140 and 155 Hz defaults) to a ratio. It is a new teacher, so it needs a listening check.

Recommendation: start the student with option 1. It matches the approved clip. Test option 2 as a separate teacher variant.

## Open items
- Real-time factor of the teacher: unmeasured. Timing in `meta.json` comes from ordinary runs, not from an `arbiter run --measure` window. Measure the student, not the teacher.
- `distillation/` is untracked. `/distillation/voice/work/` and `/distillation/voice/.venv-train/` were added to the root `.gitignore` on 2026-12-02.
- Listening check by a person: not done. The listening set is `work/pilot/listen/` (`teacher.wav`, `piper_raw.wav`, and stems in `stems.npz`).

## Remote copy (2026-12-02)
- Copy: `cyrus@mightymouse:~/code/voice-score` (all files except `.voice-venv` and `.env.local`). 387 files, SHA-256 hashes equal to the Windows tree. `git status` shows 3 extra entries on Linux because of line endings.
- Another session writes a second copy to `~/voice-score` on the same host. Do not use that folder.
- Environment on the remote host: `python3 -m venv .voice-venv`, then `pip install "piper-tts[alignment]==1.8.0" numpy scipy`. Node 26.12, Python 3.14.8, onnxruntime 1.32.0, FFmpeg with Rubber Band.
- `tools/crosscheck.py` re-renders stored pilot lines. On the remote host the length is equal but the audio is **not** bit-equal to the Windows teacher audio (log-spectral distance 6.5 to 6.9 on 3 lines). The ONNX runtime version differs (1.29 vs 1.32), so the Piper noise differs. Keep the Windows-made `work/pilot/` as the label set. Do not regenerate labels on the remote host.
- Arbiter was not running on this machine during the copy, so the transfer had no network reservation.

## Student pilot on Linux (2026-12-02)

Run on mightymouse (32 cores, CPU only; the GPU queue was full). All commands run from `distillation/voice/`.
`PY=../../.voice-venv/bin/python` (teacher). `TPY=.venv-train/bin/python` (student, separate venv so the teacher environment stays unchanged).

### Decisions (made by the user, 2026-12-02)
- **Model design: explicit-F0 student.** The student predicts lead F0 from the score. Its synth is driven by that F0 track, so an edited track changes the pitch. Unedited scores use the predicted F0, matching the current duration-only teacher. Pitch-following comes later as a fine-tune, with no redesign: either teacher-variant labels rendered entirely on one machine, or a score-pitch input to the F0 predictor.
- **Corpus expansion: new labels made on Linux**, kept as a separate set (`work/linux/`). The 40 Windows lines in `work/pilot/` are untouched and stay the reference label set (validation and listening).

### Commands
| Step | Command |
| --- | --- |
| Training venv | `python3 -m venv .venv-train && .venv-train/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch && .venv-train/bin/pip install numpy scipy openai-whisper jiwer` (torch 2.15.0+cpu) |
| Replay post-Piper stages from stored carriers | `$PY tools/replay_downstream.py` |
| Linux label set (1267 lines) | `arbiter run --cpu 24 --memory-mb 12000 --label '...' --eta 20m -- $PY tools/build_linux_corpus.py --workers 8` (text in `corpus/expand.json`; resumable) |
| Training caches | `$TPY student/prep.py` (writes `work/cache/`) |
| Train (one 28-minute phase; repeat to resume) | `arbiter run --cpu 16 --memory-mb 8000 --label '...' --eta 30m -- $TPY student/train.py --run work/student/f0s-v1 --minutes 28 --threads 16 --total-steps 12000` |
| Evaluate, listening WAVs, edit tests | `$TPY student/evaluate.py --ckpt work/student/f0s-v1/ckpt.pt` (writes `eval.json` and `listen/`) |
| Whisper intelligibility check | `$TPY student/asr_check.py --ckpt work/student/f0s-v1/ckpt.pt` (base.en, writes `asr.json`) |
| Render a score | `$TPY student/render.py --ckpt work/student/f0s-v1/ckpt.pt --score in.score --output out.wav [--f0-edit INDEX:SEMITONES] [--octave learned\|rule]` |
| Real-time factor | `arbiter run --measure -- $TPY student/bench.py --ckpt work/student/f0s-v1/ckpt.pt` |

### Post-Piper stages don't replay exactly on Linux either
`tools/replay_downstream.py` reruns everything after Piper (Node robot, shaping, timbre morph, pitch ratio, Rubber Band, octave layer) from the stored Windows carriers on all 40 pilot lines:
- The final mix is **not** equal to the Windows audio: log-spectral distance 3.4 to 6.0 (about 4.4 typical), max sample gap up to 1.7. The octave gate differs on 30 of 40 lines.
- Bisected on train-00: the timbre morph and pitch ratio agree (ratio 0.743 here vs 0.746 from the stored F0). The rendered F0 agrees within 0.05% (median), but the Rubber Band output differs in phase and latency. The envelope lag against the morph is about 4 ms here and about 11 ms in the Windows labels. This host has Rubber Band 4.0.0 (FFmpeg n9.0.2). The Windows FFmpeg build was not recorded.
- Consequence: Linux and Windows labels differ by Piper noise **and** by Rubber Band. Any A/B comparison (for example a later pitch-following teacher variant against its unedited base) must be rendered entirely on one machine. The student gets a label-set (platform) embedding, so it can absorb the latency difference. Renders default to the Windows label set.

### Linux label set (`work/linux/`)
- Text: 1132 CMU ARCTIC prompts (`corpus/src/cmuarctic.data`, SHA-256 `60e3d9a4…`) and 135 hand-written lines (`corpus/src/custom.txt`: numerals, times, phone numbers, names, short commands, stop and sibilant clusters, more "optional"-type /pʃ/). Disjoint from `corpus/pilot.json` by normalized text. Shuffled split: 1219 train lines, 48 validation lines.
- 1267 of 1267 rendered, 0 errors, 0 unaligned phones, 58.4 min of audio (train 56.3 min, validation 2.1 min). The octave gate covers 22.8% of samples on average (Windows pilot: 21%).
- Each line has the same files as `work/pilot/`, with `"platform": "linux"` in `meta.json`. `work/linux/fingerprint.json` holds file hashes, the preset, and versions (onnxruntime 1.32.0, Node 26.12.0, FFmpeg n9.0.2, Rubber Band 4.0.0).
- `teacher_score()` in the builder is the first half of `hybrid.render_text`. Every 20th line was also rendered by the full unmodified teacher. All 64 checks gave a max sample gap of 0.0.
- Wall time: 449 s with 8 workers (0.13 s per audio second). Size: 1.1 GB.

### Model (`student/`)
- **Input:** v1 score only (phones, durations, pauses). Stress is read from the teacher's 155 Hz vowel marker. Score pitch values are not used yet.
- **Encoder:** phone, stress, log-duration and label-set embeddings, then 3 gated conv blocks and 2 transformer layers (d=192). It is expanded to 10 ms frames with the exact score durations, plus position-in-phone and position-in-utterance features.
- **Predictor (frame level):** lead log-F0, voicing and octave gate.
- **Decoder:** conv stack driven by F0 and voicing (teacher-forced with the teacher's lead F0 in training), upsampled to 5 ms synth frames.
- **Synth (no learned parameters):** lead = 80 harmonics of F0 plus filtered noise. Octave layer = 120 harmonics of F0/2 times the gate. The score's phone/pause mask and the teacher's 3 ms edge taper are applied, so pauses are exactly silent.
- **Losses:** multi-resolution STFT on final, lead and octave stem (each against its teacher stem), L1 on log-F0, BCE on voicing and gate.
- **Size:** 4,885,068 parameters (18.6 MB fp32).
- `--octave rule` renders only the student lead, then applies the teacher's own octave rule to it (gate from lead band energy, Rubber Band one octave down). This is the PLAN's "learn the lead and apply the existing octave DSP" option.

### Training run `work/student/f0s-v1`
- 3 phases of 28 min under Arbiter. 12,454 steps, batch 8 × 1 s crops, AdamW 1e-3 with cosine decay, 0.3 to 0.48 s per step on 16 threads.
- Training data: 28 Windows lines + 1219 Linux lines (57.5 min).
- Validation sets: `val_win` is the 6 Windows validation lines, `listen` the 6 Windows listening lines, `val_lx` the 48 Linux validation lines.

### Results (`eval.json`, `asr.json`)
Log-spectral distance (LSD) is the `tools/metrics.py` measure against the teacher's final mix. For scale: the same teacher text rendered on Linux vs Windows gives 6.5 to 6.9 (`tools/crosscheck.py`), and the post-Piper replay gives about 4.4.

| Set | LSD, predicted F0 | LSD, teacher F0 (oracle) | F0 RMSE (cents) | Voicing acc. | Gate IoU learned / rule | Octave level vs lead (dB) student learned / rule / teacher |
| --- | --- | --- | --- | --- | --- | --- |
| val_win | 6.76 | 6.08 | 298 | 0.87 | 0.66 / 0.74 | −2.1 / −0.5 / +0.1 |
| listen | 6.65 | – | 239 | 0.90 | 0.60 / 0.81 | −2.3 / −0.0 / +0.2 |
| val_lx | 6.94 | 5.95 | 292 | 0.86 | 0.55 / – | −3.1 / – / +0.2 |

Whisper base.en word error rate, against the input text:

| Set | Teacher | Raw Piper | Student | Student, rule octave | Student, teacher F0 |
| --- | --- | --- | --- | --- | --- |
| val_win (6) | 12.5% | 4.2% | 8.3% | 12.5% | 14.6% |
| listen (6) | 21.3% | 10.6% | 17.0% | 21.3% | 29.8% |
| val_lx (48) | 13.0% | 4.0% | 16.5% | – | 16.5% |

Edited scores (6 Windows validation lines, longest vowel):
- **Pitch:** ±3 semitones on the F0 track. Measured in the rendered lead with the teacher's pitch picker: +2.77/−2.63, +2.86/−3.17, +2.79/−3.01 and +2.99/−3.00 on 4 lines. On val-01 (base 108 Hz, at the picker's 105 Hz floor) the reading is not reliable (+6.2/+2.0). On val-00 the picker found no pitch. Inside the vowel the LSD change is 2.2 to 7.8. Beyond ±100 ms it is 0.07 to 1.9: the decoder's ±320 ms context carries a small part of the edit further.
- **Duration:** +80 ms on the vowel. Length +80.0 ms on every line. Tail after the edit, shifted by 80 ms: LSD 3.5 to 4.2. Unshifted foil: 11.9 to 12.5. The teacher gave 3.1 to 3.7 against 11 to 16.
- **Pauses:** pause-to-speech level is below −157 dB on every set (exact silence from the score mask).

Speed (2026-12-03): `arbiter run --measure -- .venv-train/bin/python student/bench.py --ckpt work/student/f0s-v1/ckpt.pt`. Workload: 12 Windows val + listening lines (34.9 s of audio), 3 runs, median, CPU, model load excluded. Real-time factor = render time / audio length.

| Octave mode | 1 thread | 4 threads |
|---|---|---|
| learned (model only) | 0.027 | 0.011 |
| rule (student lead + FFmpeg Rubber Band) | 0.062 | 0.060 |

The arbiter verdict was **NOISY**: one outside process used up to 1.9 cores for about 19 s of the window, so treat these as upper bounds. The rule mode costs about 0.05 real-time factor more, spent in the FFmpeg/Rubber Band subprocess, and extra threads do not help it. Raw output: `work/student/f0s-v1/bench.json`.

### What this shows
- **Timing follows the score exactly.** Pitch edits are followed to within about 0.4 semitone where they can be measured. This is the explicit-F0 property the later pitch-following fine-tune depends on.
- **Intelligibility on the Windows lines is at the teacher's level.** On Linux validation the student is 3.5 points worse. All sets are small, so treat these numbers as rough.
- **Learned octave vs teacher octave rule:** the rule places the octave better (IoU 0.74 to 0.81 vs 0.60 to 0.66) and at the teacher's level (within 0.5 dB, vs 2 to 3 dB too quiet when learned). The learned octave scores better on Whisper. The rule needs FFmpeg with Rubber Band at render time.
- **Main gap: F0 prediction.** Teacher F0 varies a lot within a sentence (median 391 cents standard deviation, 5th to 95th percentile 113 to 249 Hz). The predictor reaches about 300 cents RMSE on validation, but 0.11 normalized L1 (about 45 cents) on training. That is memorization: the score has no words or punctuation, only phones, stress and pauses. Expect flatter, more averaged intonation than the teacher. With the teacher's own F0, LSD drops by 0.7 to 1.0.
- Rendering with the teacher's own F0 gave a *higher* Whisper error than the predicted F0 (14.6% vs 8.3% and 29.8% vs 17.0%), even though its LSD is lower. A likely cause is that the smoother predicted contour and voicing are easier to transcribe. Check this by listening.
- **The synth sets a floor.** Even with the teacher's F0, LSD is about 6.0, the same as the Linux-vs-Windows teacher gap. No person has listened yet.

### Listening
`work/student/f0s-v1/listen/` has, per listening line: `*_teacher.wav`, `*_piper_raw.wav`, `*_student.wav` (learned octave), `*_student_rule.wav` (teacher octave rule) and `*_student_teacher_f0.wav` (oracle F0). All are 24 kHz 16-bit mono, except raw Piper at 22.05 kHz.

### Next steps
1. A person listens to the files above (sibilants, stop clusters, octave placement, intonation).
2. Regularize the F0 predictor (dropout, early stopping on validation F0, stop-gradient into the encoder). Consider giving the score student the teacher's measured lead F0 as vowel pitch points. That would make the score pitch describe the real pitch, and is the natural route to pitch-following. It is a design change, so ask first.
3. If the harmonic-plus-noise synth is the quality limit, add an adversarial loss or a small neural vocoder (GPU time through Arbiter).
4. Run the queued measured real-time factor. Export an inference-only model to `/home/cyrus/models/` once a checkpoint is accepted.

## Octave turned down: 0.7, then 0.3 (2026-12-03)
**Current value: 0.3.** The 0.7 step is described first, then the 0.3 step ("Then to 0.3" below).
The octave layer dominated on large speakers, so the user turned it down. `preset.json` `octaveLevel` went from 1.0 (octave as loud as the lead over the gated phones) to 0.7. The user chose 0.7 over 0.8, 0.6 and 0.9 from teacher A/B files (scratch `work/bass-ab/`, built from the stored stems, since deleted).

- **Live voice, teacher and `--octave rule`:** these read `octaveLevel` from the preset, so they changed with it. Nothing else in the voice changed.
- **Reference:** `reference.wav` was re-rendered on Linux with the new preset. It used `tools/teacher.Teacher().render(reference.txt, reference.score)`, so the timing is exactly `reference.score`; Piper noise is from this platform. `referenceSha256` is now `5efe569c…`. Octave vs lead over the gate: −2.8 dB. The approved equal-level clip is kept unchanged as `voice-presets/uncanny-valley-ai-voice/reference-octave1.0.wav` (`e8f6b744…`).
- **Labels:** not regenerated. `student/prep.py` scales each label set's octave stem by (current `octaveLevel`) / (level in its `fingerprint.json`), here 0.7, and rebuilds final = lead + octave. The lead/octave ratio is exact. The overall gain can differ from a fresh render by the teacher's final peak normalization, which the student redoes at render time. `evaluate.py` and `asr_check.py` now write the teacher's listening and ASR audio from the cache, so it is at the current level, instead of copying `teacher.wav`.

| Step | Command |
|---|---|
| Rebuild caches | `arbiter run --cpu 4 --memory-mb 6000 --label '...' --eta 5m -- $TPY student/prep.py` |
| Fine-tune (one 28-minute phase) | `arbiter run --cpu 16 --memory-mb 8000 --label '...' --eta 30m -- $TPY student/train.py --run work/student/f0s-v2-oct07 --init work/student/f0s-v1/ckpt.pt --lr 3e-4 --total-steps 4000 --minutes 28 --threads 16` |
| Evaluate | `arbiter run --cpu 4 --memory-mb 6000 --label '...' --eta 15m -- $TPY student/evaluate.py --ckpt work/student/f0s-v2-oct07/ckpt.pt` |

`--init` loads weights only, with a fresh optimizer and schedule. The run reached 4,078 steps.

Results for `f0s-v2-oct07` against the 0.7 targets. Octave levels are in dB relative to the lead over the teacher's gate; under the 1.0 preset the teacher measured +0.1 to +0.2 dB.

| Set | LSD learned / rule | F0 RMSE (cents) | Gate IoU learned / rule | Octave dB: teacher / learned / rule |
|---|---|---|---|---|
| val_win (6) | 6.72 / 6.77 | 295 | 0.67 / 0.70 | −2.95 / −3.71 / −3.57 |
| listen (6) | 6.70 / 6.67 | 242 | 0.58 / 0.74 | −2.93 / −3.93 / −3.36 |
| val_lx (48) | 6.92 / – | 294 | 0.56 / – | −2.85 / −4.73 / – |

- The teacher's octave is now about 3 dB below the lead, as intended.
- The learned octave went from 2 to 3 dB below the teacher to 0.8 to 1.9 dB below it. It remains a little light.
- LSD, F0 and voicing are unchanged from f0s-v1, within noise.
- Rule-mode gate IoU fell from 0.74–0.81 to 0.70–0.74. The rule picks vowels from the student's lead, so a small change in the lead moves a few choices.

Listening: `work/student/f0s-v2-oct07/listen/` has the same files as f0s-v1. The teacher file there is at the 0.7 level.

### Then to 0.3
Played at 0.7 on large speakers, the octave was still too heavy. The user picked 0.3 (about −10.5 dB) from a sweep of the reference at 0.7, 0.5, 0.4, 0.3, 0.2 and 0, made from re-rendered reference stems.

- **Preset and reference:** `octaveLevel` is 0.3. `reference.wav` was re-rendered the same way as for 0.7. `referenceSha256` is now `7a239c86…`, which replaces `5efe569c…`. Octave vs lead over the gate on the reference: −10.2 dB.
- **Caches and fine-tune:** caches rebuilt with gain 0.3 (same `prep.py` command). Fine-tune command: `train.py --run work/student/f0s-v3-oct03 --init work/student/f0s-v2-oct07/ckpt.pt --lr 3e-4 --total-steps 4000 --minutes 28 --threads 16`. It reached 2,815 steps in the 28 minutes; the machine was busier than for 0.7. Evaluated with `evaluate.py --ckpt work/student/f0s-v3-oct03/ckpt.pt`.

Results for `f0s-v3-oct03` against the 0.3 targets (octave level in dB relative to the lead over the teacher's gate):

| Set | LSD learned / rule | F0 RMSE (cents) | Gate IoU learned / rule | Octave dB: teacher / learned / rule |
|---|---|---|---|---|
| val_win (6) | 6.71 / 6.72 | 295 | 0.68 / 0.66 | −10.3 / −9.9 / −11.1 |
| listen (6) | 6.71 / 6.70 | 241 | 0.62 / 0.74 | −10.3 / −10.9 / −10.8 |
| val_lx (48) | 6.96 / – | 296 | 0.55 / – | −10.2 / −11.3 / – |

- The learned octave is now within about 1 dB of the teacher's, either side. At a level this low, the 1 to 2 dB shortfall seen at 0.7 no longer shows.
- LSD, F0 and voicing are unchanged from f0s-v1.
- `f0s-v3-oct03` is the current student checkpoint. Listening files are in `work/student/f0s-v3-oct03/listen/`, with the teacher at 0.3.
- `f0s-v2-oct07` is superseded and can be deleted once 0.3 is confirmed. `f0s-v1` is the base the fine-tunes start from.

