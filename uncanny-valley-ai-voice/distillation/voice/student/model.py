"""Explicit-F0 student: score encoder, F0/voicing/gate predictor, and a harmonic-plus-noise synth (2026-12-02).

The decoder is driven by an F0 track. In training it gets the teacher's lead F0 (teacher forcing). At
inference it gets the F0 predictor's output, or an edited track. The lead is rendered as harmonics of F0
plus filtered noise. The octave-down layer is rendered as harmonics of F0/2, multiplied by a gate. Lead and
octave are supervised separately against the teacher stems, and their sum against the final mix.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C


class ConvBlock(nn.Module):
    def __init__(self, d, k=5, dilation=1, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, 2 * d, k, padding=dilation * (k - 1) // 2, dilation=dilation)
        self.norm = nn.GroupNorm(1, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # x (B, d, T), mask (B, 1, T)
        h = F.glu(self.conv(self.norm(x) * mask), dim=1)
        return (x + self.drop(h)) * mask


def exp_sigmoid(x, exponent=10.0, max_value=2.0):
    return max_value * torch.sigmoid(x) ** math.log(exponent) + 1e-7


class Student(nn.Module):
    def __init__(self, d=192, d_f0=128, n_lead=80, n_oct=120, n_noise=64, lf0_mean=5.1, lf0_std=0.25):
        super().__init__()
        self.cfg = dict(d=d, d_f0=d_f0, n_lead=n_lead, n_oct=n_oct, n_noise=n_noise, lf0_mean=lf0_mean, lf0_std=lf0_std)
        self.n_lead, self.n_oct, self.n_noise = n_lead, n_oct, n_noise
        self.register_buffer("lf0_stats", torch.tensor([lf0_mean, lf0_std]))
        # phone encoder
        self.tok = nn.Embedding(C.N_TOKENS, d, padding_idx=0)
        self.stress = nn.Embedding(2, d)
        self.platform = nn.Embedding(len(C.PLATFORM), d)
        self.dur = nn.Linear(1, d)
        self.enc_conv = nn.ModuleList([ConvBlock(d) for _ in range(3)])
        layer = nn.TransformerEncoderLayer(d, 2, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.enc_tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        # frame features: position in phone, log phone duration, relative position in utterance
        self.frame_in = nn.Linear(3, d)
        # F0 / voicing / octave-gate predictor (frame level)
        self.f0_in = nn.Conv1d(d, d_f0, 1)
        self.f0_conv = nn.ModuleList([ConvBlock(d_f0, dilation=r) for r in (1, 2, 4, 1)])
        self.f0_out = nn.Conv1d(d_f0, 3, 1)   # normalized log F0, voiced logit, gate logit
        # synth-parameter decoder, driven by F0
        self.cond_f0 = nn.Linear(2, d)
        self.dec_conv = nn.ModuleList([ConvBlock(d, dilation=r) for r in (1, 2, 4, 8, 1)])
        self.up = nn.ConvTranspose1d(d, d, C.SUB * 2, stride=C.SUB, padding=C.SUB // 2)
        self.dec_post = nn.ModuleList([ConvBlock(d, k=3) for _ in range(2)])
        self.out = nn.Conv1d(d, n_lead + n_oct + n_noise + 1, 1)

    # ---- encoder and predictor -------------------------------------------------------------
    def encode(self, b):
        """b: tokens (B,N), stress (B,N), ms (B,N), platform (B,), frame_tok (B,T), frame_pos (B,T), n_frames (B,)."""
        tok_mask = (b["tokens"] > 0).float()
        x = self.tok(b["tokens"]) + self.stress(b["stress"]) + self.dur(torch.log1p(b["ms"].float())[..., None] / 5)
        x = x + self.platform(b["platform"])[:, None]
        m = tok_mask[:, None]
        h = x.transpose(1, 2)
        for blk in self.enc_conv:
            h = blk(h, m)
        h = self.enc_tf(h.transpose(1, 2), src_key_padding_mask=tok_mask == 0)
        frames = torch.gather(h, 1, b["frame_tok"][..., None].expand(-1, -1, h.shape[-1]))
        T = frames.shape[1]
        frame_mask = (torch.arange(T, device=frames.device)[None] < b["n_frames"][:, None]).float()
        ms = torch.gather(b["ms"].float(), 1, b["frame_tok"])
        rel = torch.arange(T, device=frames.device)[None].float() / b["n_frames"][:, None].float().clamp(min=1)
        frames = frames + self.frame_in(torch.stack([b["frame_pos"], torch.log1p(ms) / 5, rel], -1))
        return frames * frame_mask[..., None], frame_mask

    def predict(self, frames, frame_mask):
        m = frame_mask[:, None]
        h = self.f0_in(frames.transpose(1, 2)) * m
        for blk in self.f0_conv:
            h = blk(h, m)
        o = self.f0_out(h)
        return {"lf0_norm": o[:, 0], "voiced_logit": o[:, 1], "gate_logit": o[:, 2]}

    # ---- decoder and synth ----------------------------------------------------------------
    def decode(self, frames, frame_mask, lf0, voiced):
        """lf0: log F0 in Hz (B,T), continuous through unvoiced frames; voiced in [0,1]."""
        m = frame_mask[:, None]
        lf0_n = (lf0 - self.lf0_stats[0]) / self.lf0_stats[1]
        h = (frames + self.cond_f0(torch.stack([lf0_n, voiced], -1))).transpose(1, 2) * m
        for blk in self.dec_conv:
            h = blk(h, m)
        h = self.up(h)
        m2 = m.repeat_interleave(C.SUB, 2)
        for blk in self.dec_post:
            h = blk(h, m2)
        o = self.out(h).transpose(1, 2)            # (B, T*SUB, P)
        lead_amp = exp_sigmoid(o[..., :self.n_lead] - 4)
        oct_amp = exp_sigmoid(o[..., self.n_lead:self.n_lead + self.n_oct] - 4)
        noise = exp_sigmoid(o[..., self.n_lead + self.n_oct:-1] - 4)
        return {"lead_amp": lead_amp, "oct_amp": oct_amp, "noise": noise}

    def synth(self, params, lf0, gate, active, start_frame=0, n_frames=None, phase0=None):
        """Render samples for frames [start_frame, start_frame + n_frames). lf0, gate at 10 ms; params at 5 ms.

        active: (B, n_frames*HOP) sample mask from the score. Returns lead, octave (B, samples)."""
        T = lf0.shape[1] if n_frames is None else n_frames
        s0 = start_frame
        f0 = torch.exp(lf0[:, s0:s0 + T])
        p = {k: v[:, s0 * C.SUB:(s0 + T) * C.SUB] for k, v in params.items()}
        n = T * C.HOP
        f0_s = upsample(f0, C.HOP, n)                                      # (B, n)
        lead = harmonics(f0_s, upsample(p["lead_amp"], C.HOP // C.SUB, n), phase0)
        lead = lead + filtered_noise(p["noise"], n)
        g = upsample(gate[:, s0:s0 + T], C.HOP, n)
        octave = harmonics(f0_s / 2, upsample(p["oct_amp"], C.HOP // C.SUB, n), phase0) * g
        return lead * active, octave * active

    def forward_infer(self, b, lf0=None, voiced=None):
        frames, fm = self.encode(b)
        pred = self.predict(frames, fm)
        if lf0 is None:
            lf0 = pred["lf0_norm"] * self.lf0_stats[1] + self.lf0_stats[0]
        if voiced is None:
            voiced = (torch.sigmoid(pred["voiced_logit"]) > .5).float()
        params = self.decode(frames, fm, lf0, voiced)
        gate = torch.sigmoid(pred["gate_logit"])
        lead, octave = self.synth(params, lf0, gate, b["active"])
        return lead, octave, {"lf0": lf0, "voiced": voiced, "gate": gate}


def upsample(x, factor, n):
    """(B, T) or (B, T, K) frame values -> (B, n) or (B, n, K) samples, linear between frame centers."""
    squeeze = x.dim() == 2
    if squeeze:
        x = x[..., None]
    y = F.interpolate(x.transpose(1, 2), size=x.shape[1] * factor, mode="linear", align_corners=False)
    y = y[..., :n].transpose(1, 2)
    return y[..., 0] if squeeze else y


def harmonics(f0, amp, phase0=None):
    """f0 (B, n) Hz, amp (B, n, K). Harmonics above 11.5 kHz are silenced."""
    K = amp.shape[-1]
    k = torch.arange(1, K + 1, device=f0.device, dtype=f0.dtype)
    with torch.no_grad():  # F0 is an input, never learned through the synth; float64 keeps long phases exact
        phase = torch.cumsum(2 * math.pi * f0.double() / C.RATE, dim=1)
        if phase0 is not None:
            phase = phase + phase0[:, None].double()
        phase = torch.remainder(phase, 2 * math.pi).to(f0.dtype)
    alias = (f0[..., None] * k < 11500).to(amp.dtype)
    return torch.sum(torch.sin(phase[..., None] * k) * amp * alias, -1) / K * 4


def filtered_noise(mags, n, n_fft=512, hop=C.HOP // C.SUB):
    """mags (B, T5, bands) linear magnitudes on a linear 0..12 kHz grid, every 5 ms -> filtered noise (B, n).

    Random-phase spectra shaped by the magnitudes, inverse FFT, Hann window, overlap-add."""
    B, T5, _ = mags.shape
    bins = n_fft // 2 + 1
    m = F.interpolate(mags, size=bins, mode="linear", align_corners=True)                  # (B, T5, bins)
    phase = torch.rand(B, T5, bins, device=mags.device) * 2 * math.pi
    frames = torch.fft.irfft(m * torch.exp(1j * phase), n=n_fft) * torch.hann_window(n_fft, device=mags.device)
    total = hop * (T5 - 1) + n_fft
    y = F.fold(frames.transpose(1, 2), (1, total), (1, n_fft), stride=(1, hop))[:, 0, 0]  # overlap-add
    y = y[:, n_fft // 2 - hop // 2:][:, :n]                    # frame j centre -> sample j*hop + hop/2
    return F.pad(y, (0, n - y.shape[1])) * (hop / n_fft) * 8


# ---- losses -----------------------------------------------------------------------------------
def mrstft(pred, target, ffts=(2048, 1024, 512, 256, 128)):
    loss = 0
    for n in ffts:
        w = torch.hann_window(n, device=pred.device)
        P = torch.stft(pred, n, n // 4, window=w, return_complex=True).abs()
        Tg = torch.stft(target, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + F.l1_loss(P, Tg) + F.l1_loss(torch.log(P + 1e-5), torch.log(Tg + 1e-5))
    return loss / len(ffts)


def param_count(model):
    return sum(p.numel() for p in model.parameters())
