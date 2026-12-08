"""Render the uncanny-valley-ai-voice preset locally from English text."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import wave

import numpy as np
import onnx
import onnxruntime as ort
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline
from piper import PiperVoice, SynthesisConfig
from piper.config import PiperConfig
from piper.patch_voice_with_alignment import add_alignment_output


RATE = 24000
HERE = Path(__file__).resolve().parent
PRESET = json.loads((HERE.parent / "voice-presets/uncanny-valley-ai-voice/preset.json").read_text(encoding="utf-8"))
PAIRS = {"aʊ", "aɪ", "eɪ", "oʊ", "ɔɪ", "tʃ", "dʒ", "ɜɹ", "ɜr"}
ALIASES = {
    "ɐ": "ə", "ɚ": "ɝ", "ɜ": "ɝ", "ɜɹ": "ɝ", "ɜr": "ɝ",
    "g": "ɡ", "ᵻ": "ɪ", "ɾ": "t", "ʔ": "t", "a": "ɑ", "e": "eɪ", "o": "oʊ",
}
VOICED = set("m ɑ ə l oʊ ɹ i ɪ ɛ æ ʌ ɔ ʊ u eɪ aɪ aʊ ɔɪ ɝ n ŋ w j".split())


@dataclass(frozen=True)
class Span:
    phone: str
    start: int
    end: int
    stressed: bool = False
    pause_before: int = 0


@dataclass(frozen=True)
class Event:
    phone: str
    ms: int
    stressed: bool = False


def run(args, data):
    result = subprocess.run(args, input=data, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip() or f"{args[0]} failed.")
    return result.stdout


def node(mode, data):
    return run(["node", str(HERE / "hybrid-source.mjs"), mode], data)


def load_piper(path):
    model = onnx.load(str(path))
    add_alignment_output(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    config = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    return PiperVoice(session=session, config=PiperConfig.from_dict(config))


def piper_spans(chunk, offset, inventory):
    spans = []
    cursor = offset
    stress_start = None
    pause_before = 0
    last_was_phone = False
    for alignment in chunk.phoneme_alignments:
        label = alignment.phoneme
        start, cursor = cursor, cursor + int(alignment.num_samples)
        if label in {"ˈ", "ˌ"}:
            stress_start = start
        elif label in {"ː", "ʲ"} and last_was_phone:
            prev = spans[-1]
            spans[-1] = Span(prev.phone, prev.start, cursor, prev.stressed, prev.pause_before)
        elif label in {" ", ".", ",", ";", ":", "?", "!", "^", "$"}:
            if label in {",", ";", ":"}:
                pause_before = cursor - start
            elif label == " " and pause_before:
                pause_before += cursor - start
            last_was_phone = False
        else:
            prev = spans[-1] if last_was_phone else None
            pair = prev.phone + label if prev else ""
            if pair in PAIRS or (prev and prev.phone == label == "ɹ" and prev.end == start):
                spans[-1] = Span(pair if pair in PAIRS else label, prev.start, cursor,
                                 prev.stressed or stress_start is not None, prev.pause_before)
            elif cursor > start:
                spans.append(Span(label, start if stress_start is None else stress_start,
                                  cursor, stress_start is not None, pause_before))
            last_was_phone = bool(spans) and spans[-1].end == cursor
            stress_start = None
            pause_before = 0
    if abs(cursor - offset - len(chunk.audio_float_array)) > 256:
        raise ValueError("Piper timing does not match the length of its audio.")
    result = []
    for span in spans:
        phone = ALIASES.get(span.phone, span.phone)
        end = min(span.end, offset + len(chunk.audio_float_array))
        if phone in inventory and span.start < end:
            result.append(Span(phone, span.start, end, span.stressed, span.pause_before))
    return result


def align_labels(left, right):
    lengths = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) - 1, -1, -1):
        for j in range(len(right) - 1, -1, -1):
            lengths[i][j] = (1 + lengths[i + 1][j + 1] if left[i] == right[j]
                             else max(lengths[i + 1][j], lengths[i][j + 1]))
    aligned = {}
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            aligned[i] = j
            i += 1
            j += 1
        elif lengths[i + 1][j] >= lengths[i][j + 1]:
            i += 1
        else:
            j += 1
    return aligned


def plan_sentence(guide, spans, native_rate, averages):
    guide_phones = [event for event in guide if event["kind"] == "phone"]
    alignment = align_labels([event["phone"] for event in guide_phones], [span.phone for span in spans])
    weight = PRESET["measuredTimingWeight"]

    def duration(phone, context_ms):
        return max(1, math.floor(weight * averages[phone] + (1 - weight) * context_ms + .5))

    plan = []
    if len(alignment) == len(guide_phones) and guide_phones:
        phone_index = 0
        for item in guide:
            if item["kind"] == "pause":
                plan.append((Event("", item["ms"]), None))
            else:
                phone = item["phone"]
                plan.append((Event(phone, duration(phone, item["ms"]), item["stressed"]),
                             spans[alignment[phone_index]]))
                phone_index += 1
    else:
        by_span = {right: guide_phones[left] for left, right in alignment.items()}
        for index, span in enumerate(spans):
            if span.pause_before:
                pause = round(span.pause_before * 1000 / native_rate)
                if pause >= 45 and plan:
                    plan.append((Event("", min(200, pause)), None))
            native_ms = (span.end - span.start) * 1000 / native_rate
            context = by_span.get(index, {"ms": native_ms, "stressed": span.stressed})
            plan.append((Event(span.phone, duration(span.phone, context["ms"]), context["stressed"]), span))
    if plan:
        plan.append((Event("", PRESET["sentencePauseMs"]), None))
    return plan


def stretch_phrase(audio, length, source_edges, target_edges, rate):
    """Stretch adjacent sounds together using waveform-matched overlapping windows."""
    hop = round(rate * .008)
    width = 2 * hop
    window = np.hanning(width + 1)[:width].astype(np.float32)
    output = np.zeros(length + width, np.float32)
    weights = np.zeros_like(output)
    padded = np.pad(audio, (hop, hop))
    scan = round(rate * .006)
    for start in range(-hop, length, hop):
        expected = round(np.interp(start + hop, target_edges, source_edges))
        anchor = expected
        first, last = max(0, -start), min(width, length - start)
        if 0 < start < length - width:
            region = output[start:start + hop] / np.maximum(weights[start:start + hop], .01)
            power = float(region @ region)
            if power > 1e-5:
                lower, upper = max(0, expected - scan), min(len(audio), expected + scan)
                trials = np.arange(lower, upper + 1, 2)
                observations = padded[trials[:, None] + np.arange(hop)]
                cross = np.einsum("ij,j->i", observations, region)
                observed_power = np.einsum("ij,ij->i", observations, observations)
                similarity = cross / np.sqrt(power * observed_power + 1e-10)
                anchor = int(trials[np.argmax(similarity - .001 * np.abs(trials - expected))])
        gain = window[first:last]
        output[start + first:start + last] += padded[anchor + first:anchor + last] * gain
        weights[start + first:start + last] += gain
    rendered = output[:length] / np.maximum(weights[:length], .01)
    fade = min(round(rate * .003), length // 2)
    if fade:
        ramp = np.sin(np.linspace(0, np.pi / 2, fade))**2
        rendered[:fade] *= ramp
        rendered[-fade:] *= ramp[::-1]
    return rendered


def retime_piper(sentences, native_rate):
    pieces = []
    clock_ms = 0
    clock_samples = 0
    for audio, plan in sentences:
        phrase = []
        for event, span in plan:
            clock_ms += event.ms
            stop = round(clock_ms * native_rate / 1000)
            count = stop - clock_samples
            clock_samples = stop
            if span:
                phrase.append((span, count))
                continue
            if phrase:
                first, last = phrase[0][0].start, phrase[-1][0].end
                source_edges = [0]
                source_edges.extend(round((left.end + right.start) / 2) - first
                                    for (left, _), (right, _) in zip(phrase, phrase[1:]))
                source_edges.append(last - first)
                target = np.cumsum([0, *(length for _, length in phrase)])
                pieces.append(stretch_phrase(audio[first:last], int(target[-1]), source_edges, target, native_rate))
                phrase.clear()
            pieces.append(np.zeros(count, np.float32))
    result = np.concatenate(pieces)
    result *= .85 / max(.01, np.max(np.abs(result)))
    divisor = math.gcd(native_rate, RATE)
    return resize(signal.resample_poly(result, RATE // divisor, native_rate // divisor), clock_ms * 24)


def resize(pcm, length):
    return np.pad(pcm, (0, max(0, length - len(pcm))))[:length]


def taper(length):
    return np.sin(np.linspace(0, np.pi / 2, length))**2


def timeline(events):
    offset = 0
    for event in events:
        end = offset + event.ms * 24
        yield event, offset, end
        offset = end


def shape_robot(robot, events):
    result = np.zeros_like(robot)
    start = 0
    for event, left, right in timeline(events):
        if event.phone:
            continue
        x = robot[start:left]
        if len(x) < 4:
            result[start:left] = x
        else:
            # Reconstruct each phrase with a cubic spline at half the knot rate.
            knots = signal.resample_poly(x, 1, 2)
            points = np.arange(len(knots)) * 2
            if points[-1] != len(x) - 1:
                points = np.append(points, len(x) - 1)
                knots = np.append(knots, x[-1])
            curve = CubicSpline(points, knots, bc_type="natural")(np.arange(len(x)))
            edge = np.abs(ndimage.convolve1d(curve, [1, -2, 1], mode="nearest"))
            local = ndimage.median_filter(edge, size=31, mode="nearest")
            threshold = np.maximum(.018, 3.2 * local)
            strength = np.clip((edge - threshold) / np.maximum(.014, threshold) * 1.45, 0, 1)
            mask = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(strength, size=9), 1.8)
            rounder = ndimage.convolve1d(curve, np.array([1, 6, 15, 20, 15, 6, 1]) / 64, mode="nearest")
            result[start:left] = curve + .98 * mask * (rounder - curve)
        start = right
    filters = {
        "s": signal.butter(2, 3700, "highpass", fs=RATE, output="sos"),
        "ʃ": signal.butter(2, 4450, "lowpass", fs=RATE, output="sos"),
    }
    for event, left, right in timeline(events):
        if event.phone not in filters or right - left < 32:
            continue
        samples = result[left:right]
        filtered = signal.sosfiltfilt(filters[event.phone], samples)
        edge = min(96, len(samples) // 2)
        mix = np.ones(len(samples))
        mix[:edge], mix[-edge:] = taper(edge), taper(edge)[::-1]
        samples += .55 * mix * (filtered - samples)
    return result


def timbre_morph(carrier, robot, active):
    frame, hop, fft = 768, 144, 1024
    options = dict(window="hann", nperseg=frame, noverlap=frame - hop, nfft=fft)
    # scipy's STFT uses the requested window even on very short test utterances.
    length = len(carrier)
    carrier = resize(carrier, max(frame, length))
    robot = resize(robot, max(frame, length))
    freq, _, base = signal.stft(carrier, RATE, **options)
    _, _, color = signal.stft(robot, RATE, **options)
    q = np.minimum(np.arange(fft), fft - np.arange(fft)) / RATE
    lifter = .5 - .5 * np.cos(np.pi * np.clip((.0034 - q) / .0014, 0, 1))

    def features(waveform):
        amplitude = np.abs(waveform)
        floor = np.maximum(amplitude.max(axis=0) * .025, 1e-7)
        cepstrum = np.fft.irfft(np.log(np.maximum(amplitude, floor)), n=fft, axis=0)
        return np.fft.rfft(cepstrum * lifter[:, None], axis=0).real, np.sum(amplitude**2, axis=0)

    base_env, base_power = features(base)
    color_env, color_power = features(color)
    balance = np.sqrt(color_power / np.maximum(1e-10, base_power))
    comparable = np.clip((balance - .14) / .60, 0, 1) * np.clip((4 - balance) / 2, 0, 1)
    weight = np.where(freq <= 5100, 1, np.clip((7600 - freq) / 2500, .15, 1))
    delta = color_env - base_env
    delta -= np.sum(delta * np.abs(base)**2, axis=0) / np.maximum(base_power, 1e-10)
    delta = PRESET["robotTimbreWeight"] * comparable * weight[:, None] * np.clip(delta, -1.48, 1.48)
    hybrid = base * np.exp(ndimage.gaussian_filter1d(delta, .87, axis=1, mode="nearest"))
    power = np.sum(np.abs(hybrid)**2, axis=0)
    hybrid *= np.clip(np.sqrt(base_power / np.maximum(power, 1e-10)), .75, 1.25)
    _, pcm = signal.istft(hybrid, RATE, **options)
    pcm = resize(pcm, length)
    pcm[~active] = 0
    gain = min(np.linalg.norm(robot[:length][active]) / max(1e-9, np.linalg.norm(pcm[active])),
               .86 / max(.01, np.max(np.abs(pcm))))
    return pcm * gain


def peak_f0(samples):
    samples = samples - np.mean(samples)
    corr = signal.correlate(samples, samples, mode="full", method="fft")[len(samples) - 1:]
    if corr[0] < .015:
        return None
    lo, hi = round(RATE / 350), min(len(corr) - 1, round(RATE / 105))
    corr = corr[:hi + 1] / corr[0]
    peaks = signal.find_peaks(corr[lo:hi + 1])[0] + lo
    if not len(peaks) or max(corr[peaks]) < .47:
        return None
    lag = next(lag for lag in peaks if corr[lag] >= .92 * max(corr[peaks]))
    curvature = corr[lag - 1] - 2 * corr[lag] + corr[lag + 1]
    fine = .5 * (corr[lag - 1] - corr[lag + 1]) / curvature if abs(curvature) > 1e-7 else 0
    return RATE / (lag + np.clip(fine, -.5, .5))


def pitch_ratio(voice, events, vowels):
    values = []
    for event, start, _ in timeline(events):
        if event.phone in vowels and event.ms >= 44:
            for ms in range(22, event.ms - 21, 20):
                center = start + ms * 24
                value = peak_f0(voice[center - 504:center + 504])
                if value:
                    values.append(value)
    median = np.median(values) if values else 200.5
    return float(np.clip(PRESET["pitchTargetHz"] / median, .56, 1.15))


def pcm_bytes(pcm):
    return np.clip(np.round(pcm * 32768), -32768, 32767).astype("<i2").tobytes()


def shift_pitch(pcm, ratio):
    data = run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
                "-af", f"rubberband=pitch={ratio}:formant=preserved:pitchq=quality",
                "-f", "s16le", "pipe:1"], pcm_bytes(pcm))
    return resize(np.frombuffer(data, dtype="<i2").astype(float) / 32768, len(pcm))


def soften_mask_edges(pcm, active, radius):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        size = min(radius, (b - a) // 3)
        if size:
            ramp = taper(size)
            pcm[a:a + size] *= ramp
            pcm[b - size:b] *= ramp[::-1]


def add_selective_octave(lead, events):
    lowpass = signal.butter(3, PRESET["octaveMaxBassHz"], "lowpass", fs=RATE, output="sos")
    low = signal.sosfiltfilt(lowpass, lead)
    candidates = []
    for event, left, right in timeline(events):
        if event.phone not in VOICED or event.ms < PRESET["octaveMinPhoneMs"]:
            continue
        edge = (right - left) // 5
        core = slice(left + edge, right - edge)
        power = np.mean(lead[core]**2)
        if power > PRESET["octaveMinLeadPower"]:
            candidates.append((np.mean(low[core]**2) / power, left, right))
    if not candidates:
        return lead
    count = max(1, round(len(candidates) * PRESET["octaveEligibleFraction"]))
    gate = np.zeros_like(lead)
    for _, left, right in sorted(candidates)[:count]:
        gate[left:right] = 1
    active = gate > 0
    soften_mask_edges(gate, active, 312)
    octave = shift_pitch(lead, PRESET["octavePitchRatio"]) * gate
    ratio = np.linalg.norm(lead[active]) / max(1e-9, np.linalg.norm(octave[active]))
    result = lead + PRESET["octaveLevel"] * ratio * octave
    return result * min(1, .94 / max(.01, np.max(np.abs(result))))


def render_text(text, model):
    guide_text = re.sub(r"\beSpeak\b", "ee speak", text)
    measured = json.loads(node("measure", json.dumps({"text": guide_text, "rate": PRESET["guideWordsPerMinute"]}).encode()))
    vowels = set(measured["vowels"])
    averages = measured["averages"]
    piper = load_piper(model)
    config = SynthesisConfig(noise_w_scale=0)
    sentences = []
    events = []
    for guide in measured["sentences"]:
        audio = []
        spans = []
        offset = 0
        for chunk in piper.synthesize(guide["text"], syn_config=config, include_alignments=True):
            if not chunk.phoneme_alignments:
                raise ValueError("Piper did not expose phoneme timings. Install piper-tts with its alignment extra.")
            spans.extend(piper_spans(chunk, offset, averages))
            audio.append(chunk.audio_float_array)
            offset += len(chunk.audio_float_array)
        if spans:
            plan = plan_sentence(guide["events"], spans, piper.config.sample_rate, averages)
            events.extend(event for event, _ in plan)
            sentences.append((np.concatenate(audio), plan))
    length = sum(event.ms for event in events) * 24
    if not length or length > 30_000 * 24:
        raise ValueError("Use English text that yields between 1 ms and 30 seconds of speech.")
    lines = ["score 1 robot"]
    active = np.zeros(length, bool)
    for event, left, right in timeline(events):
        if event.phone:
            active[left:right] = True
            suffix = ""
            if event.phone in vowels:
                key = "robotStressedPitchHz" if event.stressed else "robotPitchHz"
                suffix = f" 0%={PRESET[key]}Hz"
            lines.append(f"phone /{event.phone}/ {event.ms}ms{suffix}")
        else:
            lines.append(f"pause {event.ms}ms")
    score = "\n".join([*lines, "end", ""])
    with wave.open(BytesIO(node("render", score.encode()))) as wav:
        if wav.getframerate() != RATE or wav.getnchannels() != 1 or wav.getnframes() != length:
            raise ValueError("The robot renderer returned unexpected audio.")
        robot = np.frombuffer(wav.readframes(length), dtype="<i2").astype(float) / 32768
    lead = timbre_morph(retime_piper(sentences, piper.config.sample_rate), shape_robot(robot, events), active)
    lead = shift_pitch(lead, pitch_ratio(lead, events, vowels))
    lead[~active] = 0
    soften_mask_edges(lead, active, 72)
    result = add_selective_octave(lead, events)
    if not np.isfinite(result).all() or not np.any(result):
        raise ValueError("The voice preset produced invalid or silent audio.")
    return result, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    texts = parser.add_mutually_exclusive_group(required=True)
    texts.add_argument("--text")
    texts.add_argument("--text-file", type=Path)
    parser.add_argument("--piper-model", type=Path, default=HERE.parent / ".voice-models/en_US-lessac-medium.onnx",
                        help="Path to the preset's Piper Lessac ONNX file")
    parser.add_argument("--output", required=True, type=Path, help="Output WAV path")
    parser.add_argument("--score-output", type=Path, help="Optional editable phone score")
    args = parser.parse_args()
    try:
        with args.piper_model.open("rb") as source:
            fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        if fingerprint != PRESET["piperModelSha256"]:
            raise ValueError("Use the exact Lessac Medium model revision listed in the preset.")
        if args.score_output and args.output.resolve() == args.score_output.resolve():
            raise ValueError("Use different paths for the WAV and score.")
        text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
        text = text.strip()
        pcm, score = render_text(text, args.piper_model)
        with wave.open(str(args.output), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm_bytes(pcm))
        if args.score_output:
            args.score_output.write_text(score, encoding="utf-8")
        print(f"Rendered {len(pcm) / RATE:.2f} seconds with {PRESET['name']}.")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
