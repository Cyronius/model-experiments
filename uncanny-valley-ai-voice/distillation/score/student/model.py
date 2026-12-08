# Phoneme transformer student with a hashed-word direction encoder. 2026-12-01
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    "full": dict(d=256, layers=6, heads=4, ff=1024, buckets=1024, dir_dim=64),
    "small": dict(d=128, layers=3, heads=4, ff=384, buckets=1024, dir_dim=32),
}
N_PHONES, N_STRESS, N_PUNCT, N_FLAGS, N_OUT = 40, 3, 6, 5, 5


def sinusoid(length, d):
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Block(nn.Module):
    def __init__(self, d, heads, ff, dir_dim):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff1, self.ff2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.film = nn.Linear(dir_dim, 2 * d)

    def forward(self, x, direction, pad):
        gamma, beta = self.film(direction).unsqueeze(1).chunk(2, dim=-1)
        b, n, d = x.shape
        h = self.ln1(x) * (1 + gamma) + beta
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        mask = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        h = self.ln2(x) * (1 + gamma) + beta
        return x + self.ff2(F.gelu(self.ff1(h), approximate="tanh"))


class Student(nn.Module):
    def __init__(self, d, layers, heads, ff, buckets, dir_dim):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ff=ff, buckets=buckets, dir_dim=dir_dim)
        self.phone, self.stress, self.punct = nn.Embedding(N_PHONES, d), nn.Embedding(N_STRESS, d), nn.Embedding(N_PUNCT, d)
        self.flags = nn.Linear(N_FLAGS, d)
        self.word_emb = nn.Embedding(buckets, dir_dim)
        self.dir_mlp = nn.Linear(dir_dim, dir_dim)
        self.blocks = nn.ModuleList(Block(d, heads, ff, dir_dim) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_OUT)

    def encode_direction(self, tokens, token_mask):
        e = self.word_emb(tokens) * token_mask.unsqueeze(-1)
        mean = e.sum(1) / token_mask.sum(1, keepdim=True).clamp(min=1)
        return F.gelu(self.dir_mlp(mean), approximate="tanh")

    def forward(self, phone, stress, punct, flags, pad, tokens, token_mask):
        x = self.phone(phone) + self.stress(stress) + self.punct(punct) + self.flags(flags)
        x = x + sinusoid(phone.shape[1], x.shape[-1]).to(x.device)
        direction = self.encode_direction(tokens, token_mask)
        for block in self.blocks:
            x = block(x, direction, pad)
        return self.head(self.ln_out(x))


def build(name):
    return Student(**CONFIGS[name])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
