# Voice Score

Edit phonemes, durations, pauses, and pitch in the browser. The robot renderer runs locally. **Generate score** sends text and a performance direction to the model server you configure. The model writes the complete score, and eSpeak provides an optional pronunciation comparison.

Score generation uses [measured phoneme durations](score-generator/phoneme-durations.mjs) as starting points for conversational speech. The reference covers all 40 phonemes and includes matched measurements from Piper Lessac, Microsoft David, and Microsoft Zira. The model can adjust durations for stress, phrase position, and the requested delivery.

## Run locally

With Node.js 22 or newer, copy `.env.example` to `.env.local` and set the model endpoint and ID. Local settings take precedence over inherited environment variables. Leave `OPENAI_API_KEY` blank when the endpoint has authentication disabled.

For LM Studio, start the API server on loopback and load Qwen3.6-35B-A3B Q4_K_M with the model ID from the example. The first command downloads the model if it is missing. The example sets `OPENAI_REASONING_EFFORT=none` so Qwen generates the score directly. Clear this setting for providers or models that do not support `reasoning_effort`.

```powershell
lms get 'https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-Q4_K_M.gguf' --gguf --yes
lms server start --bind 127.0.0.1 --port 1234
lms load Qwen3.6-35B-A3B --identifier qwen3.6-35b-a3b-q4 --context-length 8192
node score-generator/build.mjs
node score-generator/local.mjs
```

Open [Voice Score on localhost](http://127.0.0.1:8768/). Other providers must implement OpenAI-compatible Chat Completions with `response_format.type = json_schema` for the selected model. Set `OPENAI_BASE_URL` to the API prefix, such as `http://127.0.0.1:1234/v1`.

## Run from the command line

With Node.js 22 or newer and the same model configuration in `.env.local`, generate an editable score and play it through the default Windows audio device.

```powershell
node score-generator/cli.mjs generate --text "Hello, robot." --direction "Speak in a low, flat voice" --output hello.score
node score-generator/cli.mjs play hello.score
```

You can edit `hello.score` and play it again. Playback works offline, uses the bundled eSpeak-based robot voice, and keeps the audio in memory. For WAV export, run `node score-generator/cli.mjs render hello.score hello.wav`. Both commands accept a `.vs` file downloaded from the browser. Only `generate` needs the configured model server.

To hear a sample without a model, pass a short score on stdin.

```powershell
@'
score 1 robot
phone /h/ 75ms
phone /i/ 240ms 0%=145Hz 100%=120Hz
end
'@ | node score-generator/cli.mjs play -
```

## uncanny-valley-ai-voice

This local preset recreates the hybrid voice with speech timings drawn from the duration reference, a Piper carrier with the robot's timbre and a lower pitch, and an octave below selected bass-light phonemes at 0.3 of the lead's level (`octaveLevel`, about 10 dB down; it was equal-level until 2026-12-03, when it was turned down because it dominated on large speakers). The [reference audio](voice-presets/uncanny-valley-ai-voice/reference.wav) (re-rendered on Linux at the new level from the stored score; the originally approved equal-level clip is kept as [reference-octave1.0.wav](voice-presets/uncanny-valley-ai-voice/reference-octave1.0.wav)), [text](voice-presets/uncanny-valley-ai-voice/reference.txt), [editable score](voice-presets/uncanny-valley-ai-voice/reference.score), and [preset values](voice-presets/uncanny-valley-ai-voice/preset.json) are stored together.

```powershell
.\.voice-venv\Scripts\python.exe score-generator/hybrid.py --text "The lights are steady." --output hello.wav --score-output hello.score
```

The preset accepts English text or `--text-file` and renders up to 30 seconds per run. It needs Node.js 22+, Python 3.11+, NumPy, SciPy, Piper 1.8.0 with alignments, and FFmpeg with the Rubber Band filter. For a fresh checkout, create the environment below and place both Lessac Medium files from the pinned model folder in `.voice-models`. The CLI checks the ONNX model hash. [Pinned Piper Lessac model and card](https://huggingface.co/rhasspy/piper-voices/tree/b145f2ac26522d6a2ccde0164b7b0e48b1e3199c/en/en_US/lessac/medium)

```powershell
python -m venv .voice-venv
.\.voice-venv\Scripts\python.exe -m pip install "piper-tts[alignment]==1.8.0" numpy scipy
```
