"""A recurrent masked denoiser with a block-wide expert budget."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


ROUTING_MODES = ("scheduled", "fixed", "unrestricted")


def block_attention_mask(length, block_size, device):
    positions = torch.arange(length, device=device)
    blocks = (positions - (length - block_size)) // block_size
    return blocks[:, None] >= blocks[None, :]


@dataclass(frozen=True)
class Config:
    vocab_size: int = 257
    mask_id: int = 256
    block_size: int = 32
    dim: int = 128
    heads: int = 4
    kv_heads: int = 4
    head_dim: int = 32
    hidden: int = 256
    expert_hidden: int = 128
    experts: int = 8
    shortlist: int = 2
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6

    def __post_init__(self):
        if not 1 <= self.shortlist <= self.experts or self.experts % self.shortlist:
            raise ValueError("The expert count must be divisible by the shortlist size.")
        if self.block_size < self.phases:
            raise ValueError("Each phase needs at least one mask count.")
        if not 1 <= self.kv_heads <= self.heads or self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("Attention requires divisible head counts and even head width.")

    @property
    def phases(self):
        return self.experts // self.shortlist

    def phase(self, remaining):
        if not 1 <= remaining <= self.block_size:
            raise ValueError("Mask count must be between one and the block size.")
        return (remaining * self.phases - 1) // self.block_size


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.dim, config.heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.heads * config.head_dim, config.dim, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.norm_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.norm_eps)
        frequencies = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        self.register_buffer("inv_freq", config.rope_theta ** (-frequencies / config.head_dim),
                             persistent=False)

    def forward(self, x, visible):
        batch, length, _ = x.shape
        width = self.config.head_dim
        q = self.q_norm(self.q_proj(x).view(batch, length, self.config.heads, width))
        k = self.k_norm(self.k_proj(x).view(batch, length, self.config.kv_heads, width))
        v = self.v_proj(x).view(batch, length, self.config.kv_heads, width)
        angles = torch.outer(torch.arange(length, device=x.device).float(), self.inv_freq.float())
        angles = torch.cat((angles, angles), dim=-1)[:, None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotate(tensor):
            left, right = tensor.chunk(2, dim=-1)
            return tensor * cos + torch.cat((-right, left), dim=-1) * sin

        repeat = self.config.heads // self.config.kv_heads
        q = rotate(q).transpose(1, 2)
        k = rotate(k).transpose(1, 2).repeat_interleave(repeat, dim=1)
        v = v.transpose(1, 2).repeat_interleave(repeat, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, -1))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Denoiser(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.time = nn.Embedding(config.block_size + 1, config.dim)
        self.attn = Attention(config)
        self.attn_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.mlp_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.shared = MLP(config.dim, config.hidden)
        self.experts = nn.ModuleList(MLP(config.dim, config.expert_hidden)
                                     for _ in range(config.experts))
        self.router = nn.Linear(config.dim, config.experts, bias=False)
        self.final_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.zeros_(self.time.weight)
        for expert in self.experts:
            nn.init.normal_(expert.down_proj.weight, std=0.001)

    def eligible(self, remaining, routing, phase_shift=0):
        phase = self.config.phase(remaining)
        if routing == "unrestricted":
            return tuple(range(self.config.experts))
        if routing not in ROUTING_MODES:
            raise ValueError(f"Unknown routing mode {routing!r}.")
        group = (phase + phase_shift) % self.config.phases if routing == "scheduled" else 0
        start = group * self.config.shortlist
        return tuple(range(start, start + self.config.shortlist))

    def expert_bytes(self, expert_ids):
        return sum(parameter.numel() * parameter.element_size()
                   for expert_id in expert_ids
                   for parameter in self.experts[expert_id].parameters())

    def forward(self, tokens, remaining, routing="scheduled", passes=1, phase_shift=0):
        """Return hidden states for the active block and routing information."""
        block_size = self.config.block_size
        if tokens.ndim != 2 or tokens.size(1) < block_size or passes < 1:
            raise ValueError("Provide a batch of complete blocks and at least one core pass.")
        if phase_shift and routing != "scheduled":
            raise ValueError("Phase shuffling is only defined for scheduled routing.")
        eligible = self.eligible(remaining, routing, phase_shift)
        prefix_len = tokens.size(1) - block_size
        visible = block_attention_mask(tokens.size(1), block_size, tokens.device)
        time = self.time.weight[remaining].expand(tokens.size(0), block_size, -1)
        base = self.embed(tokens)
        base = torch.cat((base[:, :prefix_len], base[:, prefix_len:] + time), dim=1)
        state = torch.zeros_like(base)
        loads, balance = {}, []
        for _ in range(passes):
            x = state + base
            x = x + self.attn(self.attn_norm(x), visible)
            mlp_input = self.mlp_norm(x)
            active = mlp_input[:, prefix_len:].reshape(-1, self.config.dim)
            # Slice the router before scoring and dispatch before evaluating any expert MLP.
            probabilities = F.linear(active, self.router.weight[list(eligible)]).float().softmax(-1)
            confidence, choices = probabilities.max(-1)
            gate = 1 + (confidence - confidence.detach())
            update = torch.zeros_like(active)
            counts = []
            for local_id, expert_id in enumerate(eligible):
                selected = (choices == local_id).nonzero(as_tuple=True)[0]
                counts.append(selected.numel())
                if selected.numel():
                    values = self.experts[expert_id](active.index_select(0, selected))
                    values = values * gate.index_select(0, selected).to(values.dtype).unsqueeze(-1)
                    update.index_copy_(0, selected, values.to(update.dtype))
                    loads[expert_id] = loads.get(expert_id, 0) + selected.numel()
            fraction = probabilities.new_tensor(counts) / active.size(0)
            balance.append(len(eligible) * (fraction * probabilities.mean(0)).sum())
            prefix, block = (x + self.shared(mlp_input)).split((prefix_len, block_size), dim=1)
            state = torch.cat((prefix, block + update.view_as(block)), dim=1)
        return self.final_norm(state[:, prefix_len:]), {
            "eligible": eligible,
            "loads": loads,
            "balance": torch.stack(balance).mean(),
        }

    def logits(self, hidden):
        return F.linear(hidden, self.embed.weight).float()
