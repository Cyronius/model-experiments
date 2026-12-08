"""Export the voice student (Student2 checkpoint) to one ONNX graph, score features in, 24 kHz audio out (2026-12-06).

Usage: python student/export_onnx.py --ckpt CKPT --out voice.onnx [--check-scores DIR] [--int8 voice-int8.onnx]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import model as Mdl  # noqa: E402
import render as R  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline/voice2"))
import model2  # noqa: E402

INPUTS = ["tokens", "stress", "ms", "platform", "frame_tok", "frame_pos", "active", "pitch_shift", "bass_level", "noise_phase"]


def linear_interp_matrix(n_in, n_out):
    """Matrix M (n_in, n_out) with x @ M == F.interpolate(x, n_out, mode='linear', align_corners=True)."""
    eye = torch.eye(n_in)[None]
    return F.interpolate(eye, size=n_out, mode="linear", align_corners=True)[0]


class OnnxVoice(nn.Module):
    """Batch-1 inference graph. Same maths as Student2 + render(), rewritten for export and speed:
    harmonic amplitudes are blended per 5 ms block by MatMul instead of upsampled to every sample, lead and
    octave share one bank of sines, the 11.5 kHz harmonic cutoff is decided per block rather than per sample,
    the noise inverse FFT is a MatMul against a fixed basis, and overlap-add is shifted adds."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.S = m.sub
        self.hop_s = C.HOP // m.sub
        nf = m.noise_fft
        self.nf = nf
        bins = nf // 2 + 1
        self.register_buffer("band_interp", linear_interp_matrix(m.n_noise, bins))
        k = torch.arange(bins, dtype=torch.float64)[:, None]
        t = torch.arange(nf, dtype=torch.float64)[None]
        w = torch.full((bins, 1), 2.0, dtype=torch.float64)
        w[0] = w[-1] = 1
        win = torch.hann_window(nf, dtype=torch.float64)[None]
        ang = 2 * math.pi * k * t / nf
        self.register_buffer("basis_c", (w * torch.cos(ang) / nf * win).float())
        self.register_buffer("basis_s", (w * torch.sin(ang) / nf * win).float())
        K = max(2 * m.n_lead, m.n_oct)
        self.register_buffer("k_bank", torch.arange(1, K + 1, dtype=torch.float32))
        self.register_buffer("cols_lead", torch.arange(1, 2 * m.n_lead, 2))
        self.register_buffer("cols_oct", torch.arange(m.n_oct))

    def attention_layer(self, layer, x):
        a = layer.self_attn
        d, h = x.shape[-1], a.num_heads
        y = layer.norm1(x)
        qkv = F.linear(y, a.in_proj_weight, a.in_proj_bias)
        q, k, v = qkv.split(d, -1)
        sh = lambda z: z.reshape(z.shape[0], h, d // h).transpose(0, 1)  # (h, N, d/h)
        q, k, v = sh(q[0]), sh(k[0]), sh(v[0])
        att = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d // h), -1) @ v
        x = x + a.out_proj(att.transpose(0, 1).reshape(1, -1, d))
        y = layer.norm2(x)
        return x + layer.linear2(F.relu(layer.linear1(y)))

    def encode(self, tokens, stress, ms, platform, frame_tok, frame_pos):
        m = self.m
        x = m.tok(tokens) + m.stress(stress) + m.dur(torch.log1p(ms.float())[..., None] / 5)
        x = x + m.platform(platform)[:, None]
        h = x.transpose(1, 2)
        ones = torch.ones_like(h[:, :1])
        for blk in m.enc_conv:
            h = blk(h, ones)
        h = h.transpose(1, 2)
        for layer in m.enc_tf.layers:
            h = self.attention_layer(layer, h)
        frames = h[0][frame_tok[0]][None]
        T = frame_tok.shape[1]
        msf = ms[0].float()[frame_tok[0]][None]
        rel = torch.arange(T, dtype=torch.float32)[None] / T
        return frames + m.frame_in(torch.stack([frame_pos, torch.log1p(msf) / 5, rel], -1))

    def harmonics(self, f0_s, cum, lead_amp, oct_amp, g):
        """Lead (harmonics of F0) and octave (harmonics of F0/2) from one bank of sines of the half phase:
        lead harmonic j is octave-bank harmonic 2j, so 160 sines per sample cover both instead of 200.
        f0_s (n,) Hz, cum (n,) float64 lead phase, amps (2T, K) per 5 ms frame, g (n,) octave gate."""
        n, hs = f0_s.shape[0], self.hop_s
        nl, no = lead_amp.shape[-1], oct_amp.shape[-1]
        K = max(2 * nl, no)
        psi = torch.remainder(cum / 2, 2 * math.pi).float()
        # Samples -hs/2 .. n+hs/2 split into blocks that each blend two neighbouring parameter frames.
        pad = hs // 2
        psi = F.pad(psi, (pad, pad))
        s = torch.sin(psi[:, None] * self.k_bank).reshape(-1, hs, K)                 # (2T + 1, hs, K)
        # Harmonics above 11.5 kHz are silenced for any block where F0 crosses that line.
        f0b = F.pad(f0_s, (pad, pad), value=1.0).reshape(-1, hs).amax(1)[:, None]    # (2T + 1, 1)
        alias = (f0b * self.k_bank / 2 < 11500).float()
        def bank(amp, cols, scale):
            a = torch.cat([amp[:1], amp, amp[-1:]], 0)                               # (2T + 2, Ka)
            a0, d = a[:-1], a[1:] - a[:-1]
            w = torch.stack([a0, d], -1) * scale
            full = torch.zeros(a0.shape[0], K, 2).index_copy(1, cols, w)
            return full * alias[..., None]
        wl = bank(lead_amp, self.cols_lead, 4 / nl)
        wo = bank(oct_amp, self.cols_oct, 4 / no)
        y = s @ torch.cat([wl, wo], -1)                                              # (2T + 1, hs, 4)
        t = (torch.arange(hs, dtype=torch.float32) + 0.5) / hs
        y = (y[..., 0::2] + t[:, None] * y[..., 1::2]).reshape(-1, 2)[pad:pad + n]
        return y[:, 0], y[:, 1] * g

    def noise(self, mags, phase, n):
        """mags (2T, bands), phase (2T, bins) -> filtered noise (n,), as Mdl.filtered_noise."""
        hs, nf = self.hop_s, self.nf
        mg = mags @ self.band_interp
        frames = (mg * torch.cos(phase)) @ self.basis_c - (mg * torch.sin(phase)) @ self.basis_s   # (T5, nf)
        T5 = frames.shape[0]
        r = -(-nf // hs)
        fr = F.pad(frames, (0, r * hs - nf)).reshape(T5, r, hs)
        y = 0
        for i in range(r):
            y = y + F.pad(fr[:, i], (0, 0, i, r - 1 - i))
        y = y.reshape(-1)
        start = nf // 2 - hs // 2
        return y[start:start + n] * (hs / nf) * 8

    def forward(self, tokens, stress, ms, platform, frame_tok, frame_pos, active, pitch_shift, bass_level, noise_phase):
        m = self.m
        frames = self.encode(tokens, stress, ms, platform, frame_tok, frame_pos)
        fm = torch.ones_like(frame_pos)
        pred = m.predict(frames, fm)
        lf0 = pred["lf0_norm"] * m.lf0_stats[1] + m.lf0_stats[0] + pitch_shift * (math.log(2) / 12)
        voiced = (pred["voiced_logit"] > 0).float()
        gate = torch.sigmoid(pred["gate_logit"])
        p = m.decode(frames, fm, lf0, voiced)
        n = active.shape[1]
        f0_s = Mdl.upsample(torch.exp(lf0), C.HOP, n)[0]
        g = Mdl.upsample(gate, C.HOP, n)[0]
        cum = torch.cumsum(f0_s.double() * (2 * math.pi / C.RATE), 0)
        lead, octave = self.harmonics(f0_s, cum, p["lead_amp"][0], p["oct_amp"][0], g)
        lead = lead + self.noise(p["noise"][0], noise_phase[0], n)
        lead, octave = lead * active[0], octave * active[0] * bass_level
        final = lead + octave
        scale = torch.clamp(0.94 / torch.clamp(final.abs().max(), min=0.01), max=1.0)
        return (final * scale)[None], (lead * scale)[None], (octave * scale)[None]


def example_inputs(score_text, seed=0, platform="linux"):
    b, f = R.batch_from_score(C.parse_score(score_text), platform)
    T = b["frame_tok"].shape[1]
    g = torch.Generator().manual_seed(seed)
    return {"tokens": b["tokens"], "stress": b["stress"], "ms": b["ms"], "platform": b["platform"],
            "frame_tok": b["frame_tok"], "frame_pos": b["frame_pos"], "active": b["active"],
            "pitch_shift": torch.zeros(1, T), "bass_level": torch.ones(1),
            "noise_phase": torch.rand(1, 2 * T, 257, generator=g) * 2 * math.pi}, f


def reference(model, score_text, phase):
    """Torch render() with the noise phases forced to `phase`."""
    orig = torch.rand
    torch.rand = lambda *a, **k: phase / (2 * math.pi)
    try:
        return R.render(model, score_text, "linux", (), "learned")
    finally:
        torch.rand = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check-scores", type=Path)
    ap.add_argument("--n-check", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = model2.load(args.ckpt)
    assert model.noise_fft // 2 + 1 == 257 and model.resid_fft == 0
    wrap = OnnxVoice(model).eval()
    scores = sorted(args.check_scores.glob("h??.score"))[:args.n_check] if args.check_scores else []

    with torch.no_grad():
        for path in scores[:5]:
            text = path.read_text()
            x, f = example_inputs(text)
            ref = reference(model, text, x["noise_phase"])
            out = wrap(**x)[0][0, :f["n_samples"]].numpy()
            print(f"wrapper vs torch {path.name}: max abs diff {np.abs(out - ref['final']).max():.2e}")

    x, _ = example_inputs((scores[0] if scores else None).read_text())
    T, N = torch.export.Dim("T", min=4, max=3000), torch.export.Dim("N", min=1, max=2000)
    dyn = {"tokens": {1: N}, "stress": {1: N}, "ms": {1: N}, "platform": None, "frame_tok": {1: T}, "frame_pos": {1: T},
           "active": {1: 240 * T}, "pitch_shift": {1: T}, "bass_level": None, "noise_phase": {1: 2 * T}}
    prog = torch.onnx.export(wrap, (), kwargs=x, dynamo=True, dynamic_shapes=dyn, opset_version=18,
                             input_names=INPUTS, output_names=["audio", "lead", "octave"])
    prog.optimize()
    prog.save(str(args.out))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.out), so, providers=["CPUExecutionProvider"])
    tt = tw = audio = 0
    worst = 0
    for path in scores:
        x, f = example_inputs(path.read_text())
        feed = {k: v.numpy() for k, v in x.items()}
        t0 = time.time()
        y = sess.run(["audio"], feed)[0][0, :f["n_samples"]]
        tt += time.time() - t0
        with torch.no_grad():
            t0 = time.time()
            ref = reference(model, path.read_text(), x["noise_phase"])["final"]
            tw += time.time() - t0
        worst = max(worst, float(np.abs(y - ref).max()))
        audio += f["n_samples"] / C.RATE
    if scores:
        print(f"ORT vs torch on {len(scores)} scores: worst max abs diff {worst:.2e}; "
              f"ORT {1000 * tt / audio:.1f} ms per audio s, torch {1000 * tw / audio:.1f} ms per audio s")


if __name__ == "__main__":
    main()
