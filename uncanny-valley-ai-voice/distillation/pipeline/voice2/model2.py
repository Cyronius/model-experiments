"""Voice student v4 (2026-12-04): the explicit-F0 student with finer synth frames and an adversarial critic.

STT on the chain showed most small-voice errors on stops, fricatives and affricates (kettle→pedal, smoke→more),
where per-phone spectral distance to the teacher is also worst. Two changes, both aimed at consonant detail:
- synth parameters every 2.5 ms (sub=4, was 5 ms) and a 256-point noise FFT (10.7 ms, was 21 ms), so bursts
  and frication onsets are not smeared;
- a multi-resolution spectrogram discriminator (train2.py) on top of the multi-resolution STFT loss.
Everything else (encoder, F0 predictor, decoder, harmonic synth) is the f0s student, so weights load by shape."""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "voice/student"))
import common as C  # noqa: E402
import model as Mdl  # noqa: E402


class Student2(Mdl.Student):
    def __init__(self, sub=4, noise_fft=256, resid_fft=0, **kw):
        super().__init__(**kw)
        self.sub, self.noise_fft, self.resid_fft = sub, noise_fft, resid_fft
        self.cfg.update(sub=sub, noise_fft=noise_fft, resid_fft=resid_fft, variant="v4")
        d = self.cfg["d"]
        if sub != 2:
            self.up = nn.ConvTranspose1d(d, d, sub * 2, stride=sub, padding=sub // 2)
        if resid_fft:
            # v5 (2026-12-04): learned-phase residual. Random-phase noise cannot make the impulsive bursts of
            # stops; an inverse STFT with predicted magnitude and phase can. Starts silent (log-mag bias -9).
            bins = resid_fft // 2 + 1
            self.resid = nn.Conv1d(d, 3 * bins, 1)
            nn.init.zeros_(self.resid.weight)
            with torch.no_grad():
                self.resid.bias.zero_(); self.resid.bias[:bins] = -9.0

    def decode(self, frames, frame_mask, lf0, voiced):
        m = frame_mask[:, None]
        lf0_n = (lf0 - self.lf0_stats[0]) / self.lf0_stats[1]
        h = (frames + self.cond_f0(torch.stack([lf0_n, voiced], -1))).transpose(1, 2) * m
        for blk in self.dec_conv:
            h = blk(h, m)
        h = self.up(h)
        m2 = m.repeat_interleave(self.sub, 2)
        for blk in self.dec_post:
            h = blk(h, m2)
        o = self.out(h).transpose(1, 2)
        extra = {}
        if self.resid_fft:
            r = self.resid(h).transpose(1, 2)                      # (B, T*SUB, 3*bins)
            bins = self.resid_fft // 2 + 1
            extra["resid_mag"] = torch.exp(r[..., :bins].clamp(max=4))
            extra["resid_phase"] = torch.atan2(r[..., 2 * bins:], r[..., bins:2 * bins] + 1e-6)
        return {**extra, "lead_amp": Mdl.exp_sigmoid(o[..., :self.n_lead] - 4),
                "oct_amp": Mdl.exp_sigmoid(o[..., self.n_lead:self.n_lead + self.n_oct] - 4),
                "noise": Mdl.exp_sigmoid(o[..., self.n_lead + self.n_oct:-1] - 4)}

    def synth(self, params, lf0, gate, active, start_frame=0, n_frames=None, phase0=None):
        T = lf0.shape[1] if n_frames is None else n_frames
        s0, S = start_frame, self.sub
        f0 = torch.exp(lf0[:, s0:s0 + T])
        p = {k: v[:, s0 * S:(s0 + T) * S] for k, v in params.items()}
        n = T * C.HOP
        f0_s = Mdl.upsample(f0, C.HOP, n)
        lead = Mdl.harmonics(f0_s, Mdl.upsample(p["lead_amp"], C.HOP // S, n), phase0)
        lead = lead + Mdl.filtered_noise(p["noise"], n, n_fft=self.noise_fft, hop=C.HOP // S)
        if self.resid_fft:
            lead = lead + resid_istft(p["resid_mag"], p["resid_phase"], n, self.resid_fft, C.HOP // S)
        g = Mdl.upsample(gate[:, s0:s0 + T], C.HOP, n)
        octave = Mdl.harmonics(f0_s / 2, Mdl.upsample(p["oct_amp"], C.HOP // S, n), phase0) * g
        return lead * active, octave * active


def resid_istft(mag, phase, n, n_fft, hop):
    """mag, phase (B, frames, bins), one frame per hop -> (B, n); frame j is centred on sample j*hop + hop/2."""
    spec = torch.polar(mag, phase).transpose(1, 2)            # (B, bins, frames)
    w = torch.hann_window(n_fft, device=mag.device)
    y = torch.istft(spec, n_fft, hop, window=w, center=True, length=hop * spec.shape[-1])
    y = F.pad(y, (hop // 2, 0))[:, :n]
    return F.pad(y, (0, n - y.shape[1]))


class PeriodD(nn.Module):
    """HiFi-GAN period discriminator: the waveform folded by period p, 2-D convs over (time/p, p)."""
    def __init__(self, period, ch=(32, 64, 128, 128)):
        super().__init__()
        self.p = period
        layers, c_in = [], 1
        for c in ch:
            layers.append(nn.Conv2d(c_in, c, (5, 1), (3, 1), padding=(2, 0))); c_in = c
        self.convs = nn.ModuleList(layers + [nn.Conv2d(c_in, c_in, (5, 1), 1, padding=(2, 0))])
        self.post = nn.Conv2d(c_in, 1, (3, 1), 1, padding=(1, 0))

    def forward(self, x):
        b, t = x.shape
        if t % self.p:
            x = F.pad(x, (0, self.p - t % self.p), mode="reflect"); t = x.shape[1]
        h = x.view(b, 1, t // self.p, self.p)
        feats = []
        for c in self.convs:
            h = F.leaky_relu(c(h), .1); feats.append(h)
        return self.post(h), feats


class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.ds = nn.ModuleList([PeriodD(p) for p in periods])

    def forward(self, x):
        return [d(x) for d in self.ds]


class SpecD(nn.Module):
    """One resolution of a UnivNet-style multi-resolution discriminator, on log-magnitude spectrograms."""
    def __init__(self, n_fft, ch=32):
        super().__init__()
        self.n_fft = n_fft
        self.convs = nn.ModuleList([
            nn.Conv2d(1, ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))])
        self.post = nn.Conv2d(ch, 1, (3, 3), padding=(1, 1))

    def forward(self, x):
        w = torch.hann_window(self.n_fft, device=x.device)
        s = torch.stft(x, self.n_fft, self.n_fft // 4, window=w, return_complex=True).abs()
        h = torch.log(s + 1e-5)[:, None].transpose(2, 3)      # (B, 1, frames, bins)
        feats = []
        for c in self.convs:
            h = F.leaky_relu(c(h), .1)
            feats.append(h)
        return self.post(h), feats


class MRD(nn.Module):
    def __init__(self, ffts=(256, 512, 1024)):
        super().__init__()
        self.ds = nn.ModuleList([SpecD(n) for n in ffts])

    def forward(self, x):
        return [d(x) for d in self.ds]


class Critic(nn.Module):
    """MRD alone (v4) or MRD + MPD (v5); returns one list of (logits, features)."""
    def __init__(self, mpd=False):
        super().__init__()
        self.mrd = MRD()
        self.mpd = MPD() if mpd else None

    def forward(self, x):
        return self.mrd(x) + (self.mpd(x) if self.mpd is not None else [])


def load(ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(state["cfg"])
    if cfg.pop("variant", None) == "v4":
        model = Student2(**cfg)
    else:
        model = Mdl.Student(**cfg)
    model.load_state_dict(state["model"])
    return model.eval()
