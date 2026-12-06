# Renders the guitar clips in clips/ through the Big Muff Pi netlist: dry, a gap, then the pedal. 2026-12-06
import glob
import os
import re
import subprocess
import time
import wave

import numpy as np

import cnet
import netlist

FS, OS, BLOCK = 48000, 8, 64
PEAK = 0.3      # volts; the clips are normalised, so the pickup level is a guess
SECONDS = 12.0  # longest stretch of a clip that is rendered
MUFF = os.path.join(cnet.HERE, "circuits", "big_muff_pi_nyc.cir")


def load_clip(path, seconds=SECONDS):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(FS), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)[:int(seconds * FS)]
    return PEAK * x / np.abs(x).max()


def render(nl, x, swap=None, **knobs):
    # a knob is a fixed position or a function of the sample index; moving knobs recompile every BLOCK samples
    at = lambda n: {k: (v(n) if callable(v) else v) for k, v in knobs.items()}
    moving = any(callable(v) for v in knobs.values())
    xu = cnet.upsample(x, OS)
    vc, v, ok = cnet.dc(nl.circuit(swap, **at(0)))
    assert ok
    yu = np.zeros_like(xu)
    stat = {"fails": 0, "walks": 0, "steps": 0}
    t0 = time.perf_counter()
    step = BLOCK if moving else len(x)
    for n in range(0, len(x), step):
        net = cnet.compile_net(nl.circuit(swap, **at(n)), FS * OS)
        seg = slice(n * OS, (n + step) * OS)
        yu[seg], info = cnet.run(net, xu[seg], vc, v)
        vc, v = info["vc"], info["v"]
        stat["fails"] += info["fails"]
        stat["walks"] += info["walks"]
        stat["steps"] += int(info["its"].sum())
    stat["realtime"] = len(x) / FS / (time.perf_counter() - t0)
    stat["steps"] /= len(xu)
    y = cnet.downsample(yu, OS)
    assert np.isfinite(y).all()
    return y, stat


def write_wav(path, y):
    assert np.abs(y).max() <= 1.0, "would clip"
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(FS)
        f.writeframes(np.int16(y * 32767).tobytes())


def level(y, rms=0.08):
    y = y * rms / np.sqrt((y ** 2).mean())
    y = y / max(1.0, np.abs(y).max() / 0.98)
    ramp = np.linspace(0, 1, 480)
    y[:480] *= ramp
    y[-480:] *= ramp[::-1]
    return y


def main():
    nl = netlist.Netlist(MUFF)
    out = os.path.join(cnet.HERE, "out")
    os.makedirs(out, exist_ok=True)
    gap = np.zeros(FS // 2)
    clips = sorted(glob.glob(os.path.join(cnet.HERE, "clips", "*.mp3")))
    for path in clips:
        name = re.sub(r"^[^-]*-|-\d+$", "", os.path.splitext(os.path.basename(path))[0])
        x = load_clip(path)
        y, st = render(nl, x, sustain=0.5, tone=0.5, volume=0.5)
        print(f"{name}: {len(x) / FS:.1f} s at {st['realtime']:.2f}x real time, {st['steps']:.2f} loop steps per solve, "
              f"never settled {st['fails']}, walked {st['walks']}; out peak {np.abs(y).max():.2f} V, RMS {np.sqrt((y ** 2).mean()):.3f} V")
        write_wav(os.path.join(out, f"{name}_before_after.wav"), np.concatenate([level(x.copy()), gap, level(y.copy())]))

    path = clips[0]
    name = re.sub(r"^[^-]*-|-\d+$", "", os.path.splitext(os.path.basename(path))[0])
    x = load_clip(path)
    sweep = lambda lo, hi: (lambda n: lo + (hi - lo) * n / len(x))
    for knob, lo, hi in (("sustain", 0.02, 1.0), ("tone", 0.0, 1.0)):
        y, st = render(nl, x, **{"sustain": 0.5, "tone": 0.5, "volume": 0.5, knob: sweep(lo, hi)})
        print(f"{name} {knob} sweep: {st['realtime']:.2f}x real time with {len(x) // BLOCK} recompiles, "
              f"never settled {st['fails']}, walked {st['walks']}")
        write_wav(os.path.join(out, f"{name}_{knob}_sweep.wav"), level(y.copy()))
    y, st = render(nl, x, swap={"d1n6263": "d1n4148"}, sustain=0.5, tone=0.5, volume=0.5)
    print(f"{name} with 1N4148 diodes: never settled {st['fails']}, walked {st['walks']}")
    write_wav(os.path.join(out, f"{name}_1n4148_diodes.wav"), level(y.copy()))


if __name__ == "__main__":
    main()
