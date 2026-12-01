"""Initialize one recurrent core from a local Qwen3-format safetensors checkpoint."""

from collections import defaultdict
import json

import torch
from torch import nn

from model import Config, block_attention_mask


def read_qwen(path):
    from tokenizers import Tokenizer

    source = json.loads((path / "config.json").read_text())
    if source.get("attention_bias") or source.get("hidden_act") != "silu":
        raise ValueError("This pilot expects the bias-free Qwen3 attention and SwiGLU layout.")
    if source.get("rope_scaling") is not None:
        raise ValueError("This pilot expects Qwen3 RoPE without scaling.")
    if not source.get("tie_word_embeddings"):
        raise ValueError("Use a Qwen3 checkpoint with tied input and output embeddings.")
    vocab = source["vocab_size"]
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if tokenizer.get_vocab_size() > vocab:
        raise ValueError("The tokenizer has more entries than the checkpoint embedding.")
    mask_id = None
    for file in ("special_tokens_map.json", "tokenizer_config.json"):
        metadata = path / file
        if not metadata.is_file():
            continue
        mask_token = json.loads(metadata.read_text()).get("mask_token")
        if isinstance(mask_token, dict):
            mask_token = mask_token.get("content")
        if isinstance(mask_token, str):
            mask_id = tokenizer.token_to_id(mask_token)
            if mask_id is not None:
                break
    config = Config(
        vocab_size=vocab + 1 if mask_id is None else vocab,
        mask_id=vocab if mask_id is None else mask_id,
        dim=source["hidden_size"],
        heads=source["num_attention_heads"],
        kv_heads=source["num_key_value_heads"],
        head_dim=source["head_dim"],
        hidden=source["intermediate_size"],
        expert_hidden=256,
        rope_theta=source["rope_theta"],
        norm_eps=source["rms_norm_eps"],
    )
    return source, config, tokenizer


def load_qwen(path, layer):
    from safetensors import safe_open

    source, config, tokenizer = read_qwen(path)
    if not 0 <= layer < source["num_hidden_layers"]:
        raise ValueError("Requested layer is outside the checkpoint.")
    vocab = source["vocab_size"]
    root = f"model.layers.{layer}"
    mapping = {
        "model.embed_tokens.weight": "embed.weight",
        "model.norm.weight": "final_norm.weight",
        f"{root}.input_layernorm.weight": "attn_norm.weight",
        f"{root}.post_attention_layernorm.weight": "mlp_norm.weight",
    }
    for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
        mapping[f"{root}.self_attn.{name}.weight"] = f"attn.{name}.weight"
    for name in ("gate_proj", "up_proj", "down_proj"):
        mapping[f"{root}.mlp.{name}.weight"] = f"shared.{name}.weight"

    shards = defaultdict(list)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        for name in mapping:
            shards[weight_map[name]].append(name)
    else:
        shards["model.safetensors"] = list(mapping)
    weights = {}
    for file, names in shards.items():
        with safe_open(str(path / file), framework="pt", device="cpu") as store:
            for name in names:
                weights[mapping[name]] = store.get_tensor(name)
    embedding = weights["embed.weight"]
    if embedding.shape != (vocab, config.dim):
        raise ValueError("Qwen embedding shape disagrees with the checkpoint config.")
    if config.mask_id == vocab:
        mask_embedding = embedding.float().mean(0, keepdim=True).to(embedding.dtype)
        weights["embed.weight"] = torch.cat((embedding, mask_embedding))
    return config, weights, tokenizer


class DenseReference(nn.Module):
    """Run the original Qwen layers under the same block mask as the student."""

    def __init__(self, path, device, dtype):
        super().__init__()
        from transformers import Qwen3Config, Qwen3ForCausalLM

        source, self.config, _ = read_qwen(path)
        if self.config.mask_id == source["vocab_size"]:
            raise ValueError("The reference requires the original diffusion mask token.")
        self.model = Qwen3ForCausalLM.from_pretrained(
            path, config=Qwen3Config.from_dict(source), attn_implementation="sdpa", dtype=dtype,
            local_files_only=True,
        ).to(device)

    def forward(self, tokens, remaining, routing, passes, phase_shift=0):
        size = self.config.block_size
        visible = block_attention_mask(tokens.size(1), size, tokens.device)[None, None]
        hidden = self.model.model(input_ids=tokens, attention_mask={"full_attention": visible},
                                  use_cache=False).last_hidden_state
        return hidden[:, -size:], {"eligible": (), "loads": {}}

    def logits(self, hidden):
        return self.model.lm_head(hidden).float()

    def expert_bytes(self, expert_ids):
        return 0
