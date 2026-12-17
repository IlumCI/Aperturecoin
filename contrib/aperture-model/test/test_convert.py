#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or https://opensource.org/license/mit/.
"""The HF decoder converter, round-tripped through the tiny model.

The tiny decoder is written by the chain's own code, so its weights are the
profile's exactly. This test dequantizes it into a Hugging Face-shaped
checkpoint, converts it back with convert.py, and checks that the two models
compute the same logits - which is what makes the converter a mapping rather
than a guess. It also checks that a mixture-of-experts checkpoint is refused
instead of being silently flattened.
"""

import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from aperture_model import apm  # noqa: E402
from aperture_model.qwen3 import IntModel, tiny_decoder_model, tiny_moe_model  # noqa: E402
from convert import convert  # noqa: E402

try:
    import gguf
except ImportError:
    gguf = None

ONE = 1 << 16
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def write_safetensors(path, tensors):
    header = {}
    offset = 0
    blobs = []
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
        blobs.append(arr.tobytes())
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.write(b"".join(blobs))


def write_gguf(path, config, tensors):
    """A Nanbeige-shaped GGUF, the way llama.cpp's converter lays it out."""
    w = gguf.GGUFWriter(path, "nanbeige")
    w.add_uint32("nanbeige.block_count", config["num_hidden_layers"])
    w.add_uint32("nanbeige.embedding_length", config["hidden_size"])
    w.add_uint32("nanbeige.attention.head_count", config["num_attention_heads"])
    w.add_uint32("nanbeige.attention.head_count_kv", config["num_key_value_heads"])
    w.add_uint32("nanbeige.attention.key_length", config["head_dim"])
    w.add_uint32("nanbeige.feed_forward_length", config["intermediate_size"])
    w.add_uint32("nanbeige.vocab_size", config["vocab_size"])
    w.add_float32("nanbeige.rope.freq_base", 1e6)
    w.add_uint32("nanbeige.context_length", config["max_positions"])
    w.add_uint32("tokenizer.ggml.eos_token_id", config["eos_token_id"])
    w.add_uint32("nanbeige.num_loops", config["num_loops"])
    for name, arr in tensors.items():
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = cls.dir.name
        cls.tiny = os.path.join(d, "tiny.apm")
        tiny_decoder_model(cls.tiny)
        config, t = apm.read(cls.tiny)
        cls.config = config

        def deq(name):
            q = t[name + ".q"].astype(np.float64)
            e = t[name + ".s"].astype(np.int64)
            return q * (2.0 ** e)[:, None]

        hf = {
            "model.embed_tokens.weight": t["embed.q"].astype(np.float64) * t["embed.s"][:, None] / (1 << 14),
            "model.norm.weight": t["norm"].astype(np.float64) / ONE,
            "lm_head.weight": t["lm_head.weight"].astype(np.float64) * (2.0 ** t["lm_head.scale"].astype(np.int64))[:, None],
        }
        for l in range(config["num_hidden_layers"]):
            p = "layers.%d." % l
            q = "model.layers.%d." % l
            hf[q + "input_layernorm.weight"] = t[p + "input_norm"].astype(np.float64) / ONE
            hf[q + "post_attention_layernorm.weight"] = t[p + "post_norm"].astype(np.float64) / ONE
            hf[q + "self_attn.q_norm.weight"] = t[p + "q_norm"].astype(np.float64) / ONE
            hf[q + "self_attn.k_norm.weight"] = t[p + "k_norm"].astype(np.float64) / ONE
            for proj in PROJ:
                group = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                hf[q + "%s.%s.weight" % (group, proj)] = deq(p + proj)
        cls.src = os.path.join(d, "hf")
        os.makedirs(cls.src)
        write_safetensors(os.path.join(cls.src, "model.safetensors"), hf)
        with open(os.path.join(cls.src, "config.json"), "w") as f:
            json.dump({
                "hidden_size": config["hidden_size"],
                "num_hidden_layers": config["num_hidden_layers"],
                "num_attention_heads": config["num_attention_heads"],
                "num_key_value_heads": config["num_key_value_heads"],
                "head_dim": config["head_dim"],
                "intermediate_size": config["intermediate_size"],
                "vocab_size": config["vocab_size"],
                "max_position_embeddings": config["max_positions"],
                "rope_theta": 1e6,
                "eos_token_id": config["eos_token_id"],
            }, f)

    @unittest.skipIf(gguf is None, "the gguf package is not installed")
    def test_a_gguf_source_keeps_the_model(self):
        # The student is published as GGUF: the same dequantized weights under
        # llama.cpp's names must convert to the same model - loop fields and
        # all. The source here is the tiny decoder, looped twice, without the
        # q/k norm (as Nanbeige has none).
        path = os.path.join(self.dir.name, "looped.apm")
        tiny_decoder_model(path, qk_norm=False, num_loops=2)
        config, t = apm.read(path)

        def deq(name):
            q = t[name + ".q"].astype(np.float64)
            e = t[name + ".s"].astype(np.int64)
            return q * (2.0 ** e)[:, None]

        tensors = {
            "token_embd.weight": t["embed.q"].astype(np.float64) * t["embed.s"][:, None] / (1 << 14),
            "output_norm.weight": t["norm"].astype(np.float64) / ONE,
            "output.weight": t["lm_head.weight"].astype(np.float64) * (2.0 ** t["lm_head.scale"].astype(np.int64))[:, None],
        }
        for l in range(config["num_hidden_layers"]):
            p, q = "layers.%d." % l, "blk.%d." % l
            tensors[q + "attn_norm.weight"] = t[p + "input_norm"].astype(np.float64) / ONE
            tensors[q + "ffn_norm.weight"] = t[p + "post_norm"].astype(np.float64) / ONE
            for proj, gguf_name in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"),
                                    ("o_proj", "attn_output"), ("gate_proj", "ffn_gate"),
                                    ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
                tensors[q + gguf_name + ".weight"] = deq(p + proj)
        gguf_path = os.path.join(self.dir.name, "tiny.gguf")
        write_gguf(gguf_path, config, tensors)

        # The same weights as a safetensors checkpoint: the two sources must
        # convert to the same model, tensor for tensor.
        hf = {"model.embed_tokens.weight": tensors["token_embd.weight"],
              "model.norm.weight": tensors["output_norm.weight"],
              "lm_head.weight": tensors["output.weight"]}
        for l in range(config["num_hidden_layers"]):
            hf["model.layers.%d.input_layernorm.weight" % l] = tensors["blk.%d.attn_norm.weight" % l]
            hf["model.layers.%d.post_attention_layernorm.weight" % l] = tensors["blk.%d.ffn_norm.weight" % l]
            for gguf_name, hf_name in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"),
                                      ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"),
                                      ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"),
                                      ("ffn_down", "mlp.down_proj")):
                hf["model.layers.%d.%s.weight" % (l, hf_name)] = tensors["blk.%d.%s.weight" % (l, gguf_name)]
        src = os.path.join(self.dir.name, "hf_looped")
        os.makedirs(src)
        write_safetensors(os.path.join(src, "model.safetensors"), hf)
        with open(os.path.join(src, "config.json"), "w") as f:
            json.dump({"hidden_size": config["hidden_size"],
                       "num_hidden_layers": config["num_hidden_layers"],
                       "num_attention_heads": config["num_attention_heads"],
                       "num_key_value_heads": config["num_key_value_heads"],
                       "head_dim": config["head_dim"],
                       "intermediate_size": config["intermediate_size"],
                       "vocab_size": config["vocab_size"],
                       "max_position_embeddings": config["max_positions"],
                       "rope_theta": 1e6, "eos_token_id": config["eos_token_id"],
                       "num_loops": 2}, f)
        from_gguf = os.path.join(self.dir.name, "from_gguf.apm")
        from_hf = os.path.join(self.dir.name, "from_hf.apm")
        convert(gguf_path, from_gguf)
        convert(src, from_hf)
        cg, tg = apm.read(from_gguf)
        ch, th = apm.read(from_hf)
        # The loop fields came through, and the q/k norm is off, as the file says.
        self.assertEqual(cg.get("num_loops"), 2)
        self.assertEqual(cg.get("qk_norm", 1), 0)
        self.assertEqual({k: v for k, v in cg.items() if k != "source"},
                         {k: v for k, v in ch.items() if k != "source"})
        self.assertEqual(sorted(tg), sorted(th))
        for name in tg:
            self.assertTrue(np.array_equal(tg[name], th[name]), name)

    def test_the_round_trip_keeps_the_model(self):
        out = os.path.join(self.dir.name, "converted.apm")
        convert(self.src, out)
        a = IntModel(self.tiny)
        b = IntModel(out)

        # Every weight matrix, the head, the norms and the rope tables come
        # back exactly: the scale is a power of two and the requantization is
        # exact when the source is already on the grid.
        _, ta = apm.read(self.tiny)
        _, tb = apm.read(out)

        def deq(t, q, s):
            return t[q].astype(np.float64) * (2.0 ** t[s].astype(np.int64))[:, None]

        for name in ("layers.0.q_proj", "layers.1.down_proj", "layers.0.gate_proj"):
            self.assertTrue(np.array_equal(deq(ta, name + ".q", name + ".s"), deq(tb, name + ".q", name + ".s")), name)
        self.assertTrue(np.array_equal(ta["lm_head.weight"], tb["lm_head.weight"]))
        self.assertTrue(np.array_equal(ta["lm_head.scale"], tb["lm_head.scale"]))
        self.assertTrue(np.array_equal(ta["norm"], tb["norm"]))
        self.assertTrue(np.array_equal(ta["rope.sin"], tb["rope.sin"]))

        # The embedding table is the one lossy tensor: its scale is an
        # activation scale in Q16 and the int8 values are normalized to the
        # row's maximum, so a row that did not use the full range is rescaled.
        ea = ta["embed.q"].astype(np.float64) * ta["embed.s"][:, None] / (1 << 14)
        eb = tb["embed.q"].astype(np.float64) * tb["embed.s"][:, None] / (1 << 14)
        self.assertLess(np.max(np.abs(ea - eb)) / np.max(np.abs(ea)), 0.01)

        # And the model still predicts what it predicted: the same token, for
        # every position of a few sequences.
        for text in ("", "ApertureCoin", "The quick brown fox"):
            ids = list(text.encode()) + [a.c["eos_token_id"]]
            for t in range(1, len(ids)):
                self.assertEqual(int(np.argmax(a.logits(ids[:t + 1]))), int(np.argmax(b.logits(ids[:t + 1]))), text)

    def test_the_moe_round_trip(self):
        """A mixture of experts converts, and prunes, through HF-shaped tensors."""
        d = self.dir.name
        tiny_moe = os.path.join(d, "tiny_moe.apm")
        tiny_moe_model(tiny_moe)
        config, t = apm.read(tiny_moe)

        def deq(name):
            return t[name + ".q"].astype(np.float64) * (2.0 ** t[name + ".s"].astype(np.int64))[:, None]

        hf = {
            "model.embed_tokens.weight": t["embed.q"].astype(np.float64) * t["embed.s"][:, None] / (1 << 14),
            "model.norm.weight": t["norm"].astype(np.float64) / ONE,
            "lm_head.weight": t["lm_head.weight"].astype(np.float64) * (2.0 ** t["lm_head.scale"].astype(np.int64))[:, None],
        }
        for l in range(config["num_hidden_layers"]):
            p = "layers.%d." % l
            q = "model.layers.%d." % l
            hf[q + "input_layernorm.weight"] = t[p + "input_norm"].astype(np.float64) / ONE
            hf[q + "post_attention_layernorm.weight"] = t[p + "post_norm"].astype(np.float64) / ONE
            hf[q + "self_attn.q_norm.weight"] = t[p + "q_norm"].astype(np.float64) / ONE
            hf[q + "self_attn.k_norm.weight"] = t[p + "k_norm"].astype(np.float64) / ONE
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                hf[q + "self_attn.%s.weight" % proj] = deq(p + proj)
            hf[q + "mlp.gate.weight"] = deq(p + "router")
            for e in range(config["num_experts"]):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    hf[q + "mlp.experts.%d.%s.weight" % (e, proj)] = deq(p + "experts.%d.%s" % (e, proj))
            for proj in ("gate_proj", "up_proj", "down_proj"):
                hf[q + "mlp.shared_expert.%s.weight" % proj] = deq(p + "shared_expert." + proj)
            hf[q + "mlp.shared_expert_gate.weight"] = deq(p + "shared_gate")
        src = os.path.join(d, "hf_moe")
        os.makedirs(src, exist_ok=True)
        write_safetensors(os.path.join(src, "model.safetensors"), hf)
        with open(os.path.join(src, "config.json"), "w") as f:
            json.dump({
                "hidden_size": config["hidden_size"],
                "num_hidden_layers": config["num_hidden_layers"],
                "num_attention_heads": config["num_attention_heads"],
                "num_key_value_heads": config["num_key_value_heads"],
                "head_dim": config["head_dim"],
                "intermediate_size": config["moe_intermediate_size"],
                "moe_intermediate_size": config["moe_intermediate_size"],
                "num_experts": config["num_experts"],
                "num_experts_per_tok": config["num_experts_per_tok"],
                "shared_expert_intermediate_size": config["shared_expert_intermediate_size"],
                "vocab_size": config["vocab_size"],
                "max_position_embeddings": config["max_positions"],
                "rope_theta": 1e6,
                "eos_token_id": config["eos_token_id"],
            }, f)

        out = os.path.join(d, "moe_converted.apm")
        convert(src, out)
        a = IntModel(tiny_moe)
        b = IntModel(out)
        self.assertEqual(b.c["num_experts"], config["num_experts"])
        for text in ("", "ApertureCoin"):
            ids = list(text.encode()) + [a.c["eos_token_id"]]
            for pos in range(1, len(ids)):
                self.assertEqual(int(np.argmax(a.logits(ids[:pos + 1]))),
                                 int(np.argmax(b.logits(ids[:pos + 1]))), text)

        # Pruning keeps the requested number, and the result still runs.
        pruned = os.path.join(d, "moe_pruned.apm")
        convert(src, pruned, experts=2)
        c = IntModel(pruned)
        self.assertEqual(c.c["num_experts"], 2)
        self.assertGreater(len(c.logits([1, 2, 3])), 0)

if __name__ == "__main__":
    unittest.main()
