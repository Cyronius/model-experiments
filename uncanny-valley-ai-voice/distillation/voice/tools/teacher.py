"""Score-conditioned adapter for the uncanny-valley-ai-voice hybrid teacher (2026-12-01)."""
import hashlib
import json
import re
import sys
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "score-generator"))
import hybrid as H  # noqa: E402

MODEL = ROOT / ".voice-models/en_US-lessac-medium.onnx"
LINE = re.compile(r"^(?:phone /(?P<phone>[^/]+)/|(?P<pause>pause)) (?P<ms>\d+)ms(?P<rest>.*)$")
FINGERPRINT_FILES = [
    "voice-presets/uncanny-valley-ai-voice/preset.json", "score-generator/hybrid.py", "score-generator/hybrid-source.mjs",
    "score-generator/render.mjs", "score-generator/phoneme-durations.mjs", "dist/index.html",
]


def fingerprint():
    out = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FINGERPRINT_FILES}
    out["piperModelSha256"] = H.PRESET["piperModelSha256"]
    out["preset"] = H.PRESET
    return out


def parse_score(text):
    lines = [line.rstrip("\r") for line in text.strip().split("\n")]
    if not lines or lines[0] != "score 1 robot" or lines[-1] != "end":
        raise ValueError("Score must start with 'score 1 robot' and end with 'end'.")
    events = []
    for line in lines[1:-1]:
        match = LINE.match(line)
        if not match or int(match["ms"]) < 1:
            raise ValueError(f"Unsupported score line: {line!r}")
        events.append({"phone": match["phone"] or "", "ms": int(match["ms"])})
    if not events or sum(e["ms"] for e in events) > 30_000:
        raise ValueError("Score must hold between 1 ms and 30 s of speech.")
    return events


def octave_with_gate(lead, events):
    """Same steps as hybrid.add_selective_octave, with the gate and octave stem exposed."""
    P = H.PRESET
    low = signal.sosfiltfilt(signal.butter(3, P["octaveMaxBassHz"], "lowpass", fs=H.RATE, output="sos"), lead)
    candidates = []
    for event, left, right in H.timeline(events):
        if event.phone not in H.VOICED or event.ms < P["octaveMinPhoneMs"]:
            continue
        edge = (right - left) // 5
        core = slice(left + edge, right - edge)
        power = np.mean(lead[core] ** 2)
        if power > P["octaveMinLeadPower"]:
            candidates.append((np.mean(low[core] ** 2) / power, left, right))
    gate = np.zeros_like(lead)
    if not candidates:
        return lead, np.zeros_like(lead), gate, 1.0
    for _, left, right in sorted(candidates)[:max(1, round(len(candidates) * P["octaveEligibleFraction"]))]:
        gate[left:right] = 1
    active = gate > 0
    H.soften_mask_edges(gate, active, 312)
    octave = H.shift_pitch(lead, P["octavePitchRatio"]) * gate
    ratio = np.linalg.norm(lead[active]) / max(1e-9, np.linalg.norm(octave[active]))
    mix = lead + P["octaveLevel"] * ratio * octave
    scale = min(1, .94 / max(.01, np.max(np.abs(mix))))
    return mix * scale, P["octaveLevel"] * ratio * octave * scale, gate, scale


class Teacher:
    def __init__(self, model=MODEL, fresh=True):
        self.model, self.fresh = model, fresh
        if hashlib.sha256(Path(model).read_bytes()).hexdigest() != H.PRESET["piperModelSha256"]:
            raise ValueError("Piper model does not match the preset.")
        self.piper = H.load_piper(model)
        self.config = H.SynthesisConfig(noise_w_scale=0)
        self.measure_cache = {}

    def measure(self, text):
        if text not in self.measure_cache:
            guide_text = re.sub(r"\beSpeak\b", "ee speak", text)
            payload = json.dumps({"text": guide_text, "rate": H.PRESET["guideWordsPerMinute"]}).encode()
            self.measure_cache[text] = json.loads(H.node("measure", payload))
        return self.measure_cache[text]

    def carrier(self, text):
        if self.fresh:
            self.piper = H.load_piper(self.model)  # Piper's noise state advances per call; a fresh session repeats
        measured = self.measure(text)
        audio, spans, offset = [], [], 0
        for guide in measured["sentences"]:
            for chunk in self.piper.synthesize(guide["text"], syn_config=self.config, include_alignments=True):
                spans.extend(H.piper_spans(chunk, offset, measured["averages"]))
                audio.append(chunk.audio_float_array)
                offset += len(chunk.audio_float_array)
        return np.concatenate(audio), spans

    def teacher(self, text):
        """Run the unmodified teacher: returns (final pcm, generated score)."""
        return H.render_text(text, MODEL)

    def render(self, text, score):
        """Render the hybrid from text (carrier) and a v1 score (timing, pauses, pitch)."""
        events = parse_score(score)
        measured = self.measure(text)
        vowels = set(measured["vowels"])
        raw, spans = self.carrier(text)
        native = self.piper.config.sample_rate
        phone_ids = [i for i, e in enumerate(events) if e["phone"]]
        matched = H.align_labels([events[i]["phone"] for i in phone_ids], [s.phone for s in spans])
        plan, unaligned, phone_no = [], [], 0
        for i, e in enumerate(events):
            if not e["phone"]:
                plan.append((H.Event("", e["ms"]), None))
                continue
            span = spans[matched[phone_no]] if phone_no in matched else None
            if span is None:
                unaligned.append(i)
            plan.append((H.Event(e["phone"], e["ms"]), span))
            phone_no += 1
        evs = [event for event, _ in plan]
        length = sum(e.ms for e in evs) * 24
        carrier = H.retime_piper([(raw, plan + [(H.Event("", 0), None)])], native)
        active = np.zeros(length, bool)
        for event, left, right in H.timeline(evs):
            if event.phone:
                active[left:right] = True
        with wave.open(BytesIO(H.node("render", score.encode()))) as wav:
            if wav.getframerate() != H.RATE or wav.getnframes() != length:
                raise ValueError("Robot renderer returned unexpected audio.")
            robot = np.frombuffer(wav.readframes(length), "<i2").astype(float) / 32768
        shaped = H.shape_robot(robot, evs)
        morph = H.timbre_morph(carrier, shaped, active)
        lead = H.shift_pitch(morph, H.pitch_ratio(morph, evs, vowels))
        lead[~active] = 0
        H.soften_mask_edges(lead, active, 72)
        lead_pre = lead.copy()
        final, octave, gate, scale = octave_with_gate(lead, evs)
        if not np.isfinite(final).all() or not np.any(final):
            raise ValueError("Adapter produced invalid or silent audio.")
        edges = [(e.phone, left, right) for e, left, right in H.timeline(evs)]
        return {"final": final, "lead": lead * scale, "lead_pre": lead_pre, "events_obj": evs, "octave": octave, "gate": gate, "robot": shaped,
                "carrier": carrier, "piper_raw": raw, "piper_rate": native, "events": edges,
                "unaligned": unaligned, "spans": len(spans)}


def lead_f0(pcm, hop_ms=10):
    """Frame-wise F0 in Hz (0 when unvoiced) using the teacher's own pitch picker."""
    hop = H.RATE * hop_ms // 1000
    out = []
    for center in range(504, len(pcm) - 504, hop):
        value = H.peak_f0(pcm[center - 504:center + 504])
        out.append(value or 0.0)
    return np.array(out)


def write_wav(path, pcm, rate=H.RATE):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(H.pcm_bytes(pcm))
