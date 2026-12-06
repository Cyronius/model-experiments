# Checks the compiled Big Muff against ngspice: bias voltages, then one second of a real clip. 2026-12-06
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import cnet
import demo
import netlist

LOCAL = os.path.expanduser("~/.local/opt/ngspice/usr")
NGSPICE = shutil.which("ngspice") or os.path.join(LOCAL, "bin", "ngspice")
CELSIUS = cnet.VT / 8.617333262e-5 - 273.15  # the temperature at which ngspice uses our thermal voltage
REF = 32  # ngspice step limit and input grid, as a multiple of 48 kHz
PROBES = [t + q for q in "1234" for t in "cbe"]


def deck(nl, knobs, simple, swap=None):
    text = nl.text.lower()
    for k, v in knobs.items():
        text = re.sub(rf"^\.param {k}=.*$", f".param {k}={v!r}", text, flags=re.M)
    for old, new in (swap or {}).items():
        text = re.sub(rf"^(d\w+ \w+ \w+) {old}$", rf"\1 {new}", text, flags=re.M)
    if simple:  # keep only the model parameters the compiled network uses
        text = re.sub(r"^\.model.*\n(\+.*\n)*", "", text, flags=re.M)
        for name, (kind, p) in nl.models.items():
            keep = ("is", "bf", "br") if kind == "npn" else ("is", "n")
            text += f".model {name} {kind}(" + " ".join(f"{k}={p[k]!r}" for k in keep if k in p) + ")\n"
    text = re.sub(r"^\.end\s*$", "", text, flags=re.M)
    return text + f".options temp={CELSIUS:.4f} tnom={CELSIUS:.4f}\n"


def ngspice(text, work):
    with open(os.path.join(work, ".spiceinit"), "w") as f:
        if not shutil.which("ngspice"):
            f.write(f"codemodel {LOCAL}/lib/ngspice/analog.cm\n")
    with open(os.path.join(work, "deck.cir"), "w") as f:
        f.write(text)
    env = {**os.environ, "LD_LIBRARY_PATH": os.path.join(LOCAL, "lib")}
    r = subprocess.run([NGSPICE, "-b", "deck.cir"], cwd=work, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def bias(nl, knobs, simple, work):
    out = ngspice(deck(nl, knobs, simple) + ".control\nop\nprint " + " ".join(f"v({p})" for p in PROBES) + "\n.endc\n.end\n", work)
    return {p: float(re.search(rf"^v\({p}\) = (\S+)", out, re.M).group(1)) for p in PROBES}


def transient(nl, knobs, simple, x, work):
    h = 1.0 / (demo.FS * REF)
    xu = cnet.upsample(x, REF)
    np.savetxt(os.path.join(work, "in.txt"), np.c_[np.arange(len(xu)) * h, xu], fmt="%.12e")
    text = deck(nl, knobs, simple).replace("vin in 0 0", "a_in %v([in]) filesrc")
    text += ('.model filesrc filesource(file="in.txt" amploffset=[0] amplscale=[1] timeoffset=0 timescale=1 '
             "timerelative=false amplstep=false)\n"
             ".options interp reltol=1e-5 abstol=1e-13 vntol=1e-8\n"
             f".control\ntran {1.0 / (demo.FS * demo.OS)!r} {len(x) / demo.FS!r} 0 {h!r}\nwrdata out.txt v(out)\n.endc\n.end\n")
    ngspice(text, work)
    y = np.loadtxt(os.path.join(work, "out.txt"))[:, 1]
    return cnet.downsample(y[:len(x) * demo.OS], demo.OS)


def esr(y, ref):
    n = min(len(y), len(ref))
    return float(((y[:n] - ref[:n]) ** 2).sum() / (ref[:n] ** 2).sum())


def main():
    nl = netlist.Netlist(demo.MUFF)
    work = tempfile.mkdtemp(prefix="spice_check_")
    knobs = {"sustain": 0.5, "tone": 0.5, "volume": 0.5}

    c = nl.circuit(**knobs)
    ours = cnet.dc_nodes(c)
    same, full = bias(nl, knobs, True, work), bias(nl, knobs, False, work)
    print("bias volts        ours   ngspice same model   ngspice full model")
    for p in PROBES:
        print(f"  {p}           {ours[c['nodes'][p]]:7.4f}   {same[p]:7.4f}              {full[p]:7.4f}")
    print(f"  largest gap to the same model: {max(abs(ours[c['nodes'][p]] - same[p]) for p in PROBES) * 1e6:.2f} uV")

    clip = sorted(glob.glob(os.path.join(cnet.HERE, "clips", "*.mp3")))[0]
    x = demo.load_clip(clip)[int(0.9 * demo.FS):int(1.9 * demo.FS)].copy()
    x[:960] *= np.linspace(0, 1, 960) ** 2  # start from rest, as the operating point assumes
    x[:64] = 0.0
    for name, kn in (("knobs at noon", knobs), ("sustain full", {**knobs, "sustain": 1.0})):
        ref = transient(nl, kn, True, x, work)
        print(f"{name}: 1 s of {os.path.basename(clip)}, reference RMS {np.sqrt((ref ** 2).mean()):.3f} V")
        for os_ in (8, 16, 32):
            y, info = cnet.simulate(nl.circuit(**kn), x, demo.FS, os_)
            print(f"  ours at {os_:2d}x vs ngspice same model: error-to-signal {esr(y, ref):.2e}, worst sample "
                  f"{np.abs(y - ref[:len(y)]).max() * 1e3:.2f} mV, never settled {info['fails']}")
        fullref = transient(nl, kn, False, x, work)
        y, _ = cnet.simulate(nl.circuit(**kn), x, demo.FS, demo.OS)
        print(f"  ours at {demo.OS}x vs ngspice full model: error-to-signal {esr(y, fullref):.2e}")
        print(f"  ngspice same model vs full model:  error-to-signal {esr(ref, fullref):.2e}")
    shutil.rmtree(work)


if __name__ == "__main__":
    sys.exit(main())
