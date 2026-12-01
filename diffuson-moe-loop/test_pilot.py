from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from model import Config, Denoiser
from pilot import corrupt, generate_block


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(13)
        self.config = Config(vocab_size=33, mask_id=32, dim=16, heads=2, kv_heads=1,
                             head_dim=8, hidden=32, expert_hidden=16)
        self.model = Denoiser(self.config)
        self.clean = torch.randint(self.config.mask_id, (3, 64))

    def test_only_eligible_experts_run_and_receive_gradients(self):
        invoked = set()

        def record(expert_id, *_):
            invoked.add(expert_id)

        for index, expert in enumerate(self.model.experts):
            expert.register_forward_hook(partial(record, index))
        x, _ = corrupt(self.clean, self.config.block_size, 16, self.config.mask_id,
                       torch.Generator().manual_seed(2))
        hidden, stats = self.model(x, remaining=16, routing="scheduled", passes=3)
        (hidden.square().mean() + stats["balance"]).backward()
        self.assertEqual(stats["eligible"], (2, 3))
        self.assertEqual(invoked, set(stats["loads"]))
        self.assertTrue(invoked <= {2, 3})
        self.assertEqual(sum(stats["loads"].values()), 3 * 3 * self.config.block_size)
        for index, expert in enumerate(self.model.experts):
            self.assertEqual(expert.down_proj.weight.grad is not None, index in invoked)

    def test_sampler_finishes_and_preserves_the_budget(self):
        for routing, limit in (("scheduled", 2), ("fixed", 2), ("unrestricted", 8)):
            with self.subTest(routing=routing):
                block, trace = generate_block(self.model, self.clean[:, :32], routing,
                                              passes=2, steps=5, output_vocab=32)
                self.assertEqual(block.shape, (3, 32))
                self.assertTrue((block < self.config.mask_id).all())
                self.assertEqual([step["remaining"] for step in trace], [32, 25, 19, 12, 6])
                for step in trace:
                    self.assertLessEqual(len(step["dispatched"]), limit)
                    self.assertTrue(set(step["dispatched"]) <= set(step["eligible"]))
        self.assertEqual(self.model.eligible(32, "scheduled", phase_shift=1), (0, 1))

    def test_warm_start_loads_one_layer_and_preserves_the_mask_embedding(self):
        try:
            from safetensors.torch import save_file
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("The optional checkpoint dependencies are unavailable.")
        from qwen_init import load_qwen

        c = self.config
        params = self.model.state_dict()
        weights = {
            "model.embed_tokens.weight": params["embed.weight"],
            "model.norm.weight": params["final_norm.weight"],
            "model.layers.0.input_layernorm.weight": params["attn_norm.weight"],
            "model.layers.0.post_attention_layernorm.weight": params["mlp_norm.weight"],
        }
        for key, tensor in params.items():
            if key.startswith("attn."):
                weights["model.layers.0.self_attn." + key.removeprefix("attn.")] = tensor
            if key.startswith("shared."):
                weights["model.layers.0.mlp." + key.removeprefix("shared.")] = tensor
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps({
                "num_hidden_layers": 1, "hidden_act": "silu", "tie_word_embeddings": True,
                "vocab_size": c.vocab_size, "hidden_size": c.dim, "num_attention_heads": c.heads,
                "num_key_value_heads": c.kv_heads, "head_dim": c.head_dim,
                "intermediate_size": c.hidden, "rope_theta": c.rope_theta,
                "rms_norm_eps": c.norm_eps,
            }))
            vocab = {str(index): index for index in range(c.mask_id)}
            vocab["[MASK]"] = c.mask_id
            Tokenizer(WordLevel(vocab)).save(str(path / "tokenizer.json"))
            (path / "tokenizer_config.json").write_text('{"mask_token": "[MASK]"}')
            save_file(weights, path / "layer.safetensors")
            weight_map = dict.fromkeys(weights, "layer.safetensors")
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
            config, state, _ = load_qwen(path, 0)
        self.assertEqual(config.mask_id, c.mask_id)
        self.assertEqual(state.keys(), {key for key in params if key.startswith(
                         ("embed.", "attn.", "attn_norm.", "mlp_norm.", "shared.", "final_norm."))})
        for key, tensor in state.items():
            torch.testing.assert_close(tensor, params[key])
        restored = Denoiser(config)
        incompatible = restored.load_state_dict(state, strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTrue(all(key.startswith(("experts.", "time.", "router."))
                            for key in incompatible.missing_keys))
        hidden, _ = restored(self.clean, remaining=32)
        self.assertEqual(restored.logits(hidden).shape, (3, 32, c.vocab_size))


if __name__ == "__main__":
    unittest.main()
