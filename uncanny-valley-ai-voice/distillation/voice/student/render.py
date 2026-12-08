"""Render a v1 score with the explicit-F0 student and write a 24 kHz 16-bit mono WAV (2026-12-02).

Usage:
  python student/render.py --ckpt work/student/<run>/ckpt.pt --score in.score --output out.wav
      [--f0-edit INDEX:SEMITONES ...] [--octave learned|rule] [--threads 4]

--f0-edit shifts the predicted F0 over score line INDEX (0-based, counting phones and pauses) by SEMITONES.
--octave rule renders only the student lead, then applies the teacher's own octave rule (gate choice
from the lead, Rubber Band one octave down through FFmpeg), as in hybrid.add_selective_octave.
"""
import argparse
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import model as Mdl  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PRESET = json.loads((ROOT / "voice-presets/uncanny-valley-ai-voice/preset.json").read_text(encoding="utf-8"))
VOICED = set("m ɑ ə l oʊ ɹ i ɪ ɛ æ ʌ ɔ ʊ u eɪ aɪ aʊ ɔɪ ɝ n ŋ w j".split())   # hybrid.VOICED


def load(ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Mdl.Student(**state["cfg"])
    model.load_state_dict(state["model"])
    return model.eval()


def batch_from_score(events, platform="windows"):
    f = C.score_features(events)
    t = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt)[None]
    return {"tokens": t(f["tokens"]), "stress": t(f["stress"]), "ms": t(f["ms"]), "frame_tok": t(f["frame_tok"]),
            "frame_pos": t(f["frame_pos"], torch.float32), "active": t(f["active"], torch.float32),
            "platform": torch.tensor([C.PLATFORM[platform]]), "n_frames": torch.tensor([len(f["frame_tok"])])}, f


@torch.no_grad()
def render(model, score_text, platform="windows", f0_edits=(), octave="learned", lf0=None, voiced=None):
    events = C.parse_score(score_text)
    b, f = batch_from_score(events, platform)
    frames, fm = model.encode(b)
    pred = model.predict(frames, fm)
    if lf0 is None:
        lf0 = pred["lf0_norm"] * model.lf0_stats[1] + model.lf0_stats[0]
    else:
        lf0 = torch.as_tensor(lf0, dtype=torch.float32)[None]
    lf0 = lf0.clone()
    for index, semitones in f0_edits:
        lf0[0, torch.as_tensor(f["frame_tok"] == index)] += semitones * np.log(2) / 12
    if voiced is None:
        voiced = (torch.sigmoid(pred["voiced_logit"]) > .5).float()
    else:
        voiced = torch.as_tensor(voiced, dtype=torch.float32)[None]
    gate = torch.sigmoid(pred["gate_logit"])
    params = model.decode(frames, fm, lf0, voiced)
    lead, oct_ = model.synth(params, lf0, gate, b["active"], phase0=torch.zeros(1))
    n = f["n_samples"]
    lead, oct_ = lead[0, :n].numpy().astype(np.float64), oct_[0, :n].numpy().astype(np.float64)
    if octave == "rule":
        final, oct_, gate_s = octave_rule(lead, events)
    else:
        final = lead + oct_
        gate_s = np.repeat(gate[0].numpy(), C.HOP)[:n]
    scale = min(1, .94 / max(.01, np.max(np.abs(final))))
    return {"final": final * scale, "lead": lead * scale, "octave": oct_ * scale, "gate": gate_s,
            "lf0": lf0[0].numpy(), "voiced": voiced[0].numpy(), "events": events, "features": f}


def shift_pitch(pcm, ratio):
    """hybrid.shift_pitch: Rubber Band through FFmpeg."""
    data = np.clip(np.round(pcm * 32768), -32768, 32767).astype("<i2").tobytes()
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(C.RATE), "-ac", "1", "-i", "pipe:0",
                          "-af", f"rubberband=pitch={ratio}:formant=preserved:pitchq=quality", "-f", "s16le", "pipe:1"],
                         input=data, capture_output=True, check=True).stdout
    y = np.frombuffer(out, "<i2").astype(float) / 32768
    return np.pad(y, (0, max(0, len(pcm) - len(y))))[:len(pcm)]


def octave_rule(lead, events):
    """hybrid.add_selective_octave on the student lead; returns final, octave stem and gate."""
    low = signal.sosfiltfilt(signal.butter(3, PRESET["octaveMaxBassHz"], "lowpass", fs=C.RATE, output="sos"), lead)
    candidates, offset = [], 0
    for e in events:
        left, right = offset, offset + e["ms"] * 24
        offset = right
        if e["phone"] not in VOICED or e["ms"] < PRESET["octaveMinPhoneMs"]:
            continue
        edge = (right - left) // 5
        core = slice(left + edge, right - edge)
        power = np.mean(lead[core] ** 2)
        if power > PRESET["octaveMinLeadPower"]:
            candidates.append((np.mean(low[core] ** 2) / power, left, right))
    gate = np.zeros_like(lead)
    if not candidates:
        return lead, np.zeros_like(lead), gate
    for _, left, right in sorted(candidates)[:max(1, round(len(candidates) * PRESET["octaveEligibleFraction"]))]:
        gate[left:right] = 1
    active = gate > 0
    C.soften_edges(gate, active, 312)
    octave = shift_pitch(lead, PRESET["octavePitchRatio"]) * gate
    ratio = np.linalg.norm(lead[active]) / max(1e-9, np.linalg.norm(octave[active]))
    octave = PRESET["octaveLevel"] * ratio * octave
    return lead + octave, octave, gate


def write_wav(path, pcm, rate=C.RATE):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(np.clip(np.round(pcm * 32768), -32768, 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--score", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--f0-edit", action="append", default=[])
    ap.add_argument("--octave", choices=("learned", "rule"), default="learned")
    ap.add_argument("--platform", choices=tuple(C.PLATFORM), default="windows")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = load(args.ckpt)
    edits = [(int(a), float(b)) for a, b in (e.split(":") for e in args.f0_edit)]
    t = time.time()
    out = render(model, args.score.read_text(encoding="utf-8"), args.platform, edits, args.octave)
    seconds = time.time() - t
    write_wav(args.output, out["final"])
    print(f"Rendered {len(out['final']) / C.RATE:.2f} s in {seconds:.2f} s (real-time factor {seconds * C.RATE / len(out['final']):.3f}).")


if __name__ == "__main__":
    main()
