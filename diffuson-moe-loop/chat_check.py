"""Eval-only check: does the dense checkpoint write sensible text on its native chat format
under the model card's sampler (blocks aligned from position 0, one greedy token per step)?
Compares dense Qwen with the WikiText-trained middle-bank experts. CPU, no training."""

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_init import DenseReference, read_qwen  # noqa: E402
from train_bank import ChunkBank  # noqa: E402

CKPT = REPO / "target/diffuson-moe-loop/qwen06-bd3lm"
RUN = REPO / "diffuson-moe-loop/runs/qwen-middle-bank-2k"
OUT = Path(sys.argv[1])
BLOCK = 32
MAX_NEW = 96
LOOKUP = (3, 3, 4, 4, 5, 6, 5, 5)

torch.set_num_threads(8)
_, config, tokenizer = read_qwen(CKPT)
model = ChunkBank(DenseReference(CKPT, "cpu", torch.float32), "middle").eval()
for index, layers in enumerate(model.experts):
    layers.load_state_dict(torch.load(RUN / f"expert-{index}.pt", map_location="cpu", weights_only=True))
qwen = model.reference.model.model
eos = tokenizer.token_to_id("<|im_end|>")


def chat(question):
    return ("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


NERO = (" enemy who was to be executed , he committed suicide on 9 June 68 ( the first Roman emperor"
        " to do so ) . His death ended the Julio")
PROMPTS = {
    "chat: Lily running (model card example)": chat(
        "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. "
        "How many kilometers can she run in 10 hours?"),
    "chat: sky is blue": chat("Explain why the sky is blue in two sentences."),
    "chat: Austerlitz paragraph": chat("Write a short paragraph about the Battle of Austerlitz."),
    "raw WikiText prefix (Nero)": NERO,
    "chat-wrapped WikiText prefix (Nero)": chat("Continue this passage:\n\n" + NERO.strip()),
}


def layers_for(route, remaining):
    if route == "dense":
        return qwen.layers
    expert = route if isinstance(route, int) else route[config.phase(remaining)]
    return (*qwen.layers[:model.start], *model.experts[expert], *qwen.layers[model.stop:])


@torch.no_grad()
def logits_for(tokens, route, remaining):
    length = tokens.size(1)
    blocks = torch.arange(length) // BLOCK
    mask = (blocks[None, :] <= blocks[:, None])[None, None]
    positions = torch.arange(length)[None, :]
    hidden = qwen.embed_tokens(tokens)
    rotary = qwen.rotary_emb(hidden, positions)
    for layer in layers_for(route, remaining):
        hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary,
                       position_ids=positions, past_key_values=None, use_cache=False)
    return model.reference.model.lm_head(qwen.norm(hidden))[0].float()


def generate(ids, route):
    x = torch.tensor(ids)[None]
    start = x.size(1)
    while x.size(1) - start < MAX_NEW:
        offset = x.size(1) % BLOCK
        size = min(BLOCK - offset, MAX_NEW - (x.size(1) - start))
        x = torch.cat((x, torch.full((1, size), config.mask_id)), dim=1)
        for remaining in range(size, 0, -1):
            masked = x[0] == config.mask_id
            logits = logits_for(x, route, remaining)
            logits[:, config.mask_id] = -torch.inf
            confidence, guess = logits.softmax(-1).max(-1)
            confidence[~masked] = -torch.inf
            position = confidence.argmax()
            x[0, position] = guess[position]
        if (x[0, -size:] == eos).any():
            break
    return x[0, start:].tolist()


def repeated_trigrams(text):
    words = text.split()
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(grams)) / max(1, len(grams))


results = []
for name, prompt in PROMPTS.items():
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    for label, route in (("dense", "dense"), ("trained expert 5", 5), ("trained lookup", LOOKUP)):
        out = generate(ids, route)
        ended = eos in out
        text = tokenizer.decode(out[:out.index(eos)] if ended else out, skip_special_tokens=False)
        results.append({"prompt": name, "prompt_tokens": len(ids), "route": label, "text": text,
                        "ended_with_eos": ended, "repeated_trigram_share": repeated_trigrams(text)})
        print(f"\n[{name} | {label} | EOS {ended} | repeated trigrams {results[-1]['repeated_trigram_share']:.2f}]"
              f"\n{text!r}", flush=True)
        OUT.write_text(json.dumps(results, indent=2) + "\n")
print("DONE", flush=True)
