#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Golden vectors for the integer decoder profile (tiny model, byte tokenizer).

Any implementation of the profile (C++ node, GPU miners) must reproduce these.
Run: python3 test/test_intprofile.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_model import apm, intops as I  # noqa: E402
from aperture_model.qwen3 import (  # noqa: E402
    IntModel,
    hash_gradient,
    tiny_decoder_model,
    tiny_moe_model,
)

TEXTS = ["", "ApertureCoin", "The quick brown fox jumps over the lazy dog."]

# The v1 decoder profile (doc/protocol-model-v3.md): the decoder head's logits
# and the greedy decode, over the tiny decoder model.
DECODER_GOLDEN = {
    "weights_root": "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6",
    "model_id": "162ccb3943b0234c1714f16879837c90bf291ef961c5470a5039f0567d6ce445",
    "logits": {
        "": "0c9e3322ae3e616b31cee8b6ee6ab6f89b342c899ef5f2a66da867dbf89aa98c",
        "ApertureCoin": "d209a3420fb99f18a57bdb9bbd4f235c6d7f7057fcbea0f3cf77518a96f19613",
        "The quick brown fox jumps over the lazy dog.": "91ca1b6711d21f760a175a93ee632d2de3a96ffe92851fac39be0678285667dc",
    },
    "decoded": {
        "": 177,
        "ApertureCoin": 177,
        "The quick brown fox jumps over the lazy dog.": 110,
    },
}

# The mixture of experts (four experts, two per token), from tiny_moe_model(1):
# the same values the C++ fixture pins (src/test/modelprofile_tests.cpp).
MOE_GOLDEN = {
    "weights_root": "4d0f2507f2abe9fa632d27684833e94a91cf2c61531bf8225b3b8c2287fdeb14",
    "model_id": "5f96d5c47e15df5d77fe773df71aaf94d2c64ee98de80ae3cdef1efdf194895c",
    "logits": {
        "": "7cbee31677d4a1eb46b0e43019273317736295a2adf53cf020b9f1908c756fe2",
        "ApertureCoin": "959f98ef140405215167f3a506174c2bd87168d084e17a24e0a4b382949e2dc1",
        "The quick brown fox": "266b70a144c653d9cd8e366061e23bc22c6402a55ff2b2b7685be8ef5e01bfe9",
    },
}

# The backward pass (doc/protocol-model-v3.md): the gradients of the
# next-token cross-entropy, over the tiny decoder model. These are what make
# a round reproducible: two nodes that re-execute a round have to reach the
# same weights, and the gradients are where they could differ.
BACKWARD_GOLDEN = {
    "embed": "aa481a9bd7c4d3136635fa161511268d543df635c4183240f6a9487c6f52299b",
    "layers.0.down_proj": "90dc3a22b318b0e2548bceee68c70544e79ac26cc1ccc6cb4fc037e13f41224a",
    "layers.0.gate_proj": "74972ab89b5646246610749cbcf2a8a9e08ec62832534c83410bdea4012ccaee",
    "layers.0.k_proj": "7261328d561255f5799adc7da2e015be082fc3140ac4f4ab7d2ffd2f73443a49",
    "layers.0.o_proj": "f6e565bf91545c5b37fe5595e6c5f9beefb16c622dff28e5bedb0056b781d9d9",
    "layers.0.q_proj": "805c0e6309477e755d60011411de5626e2099615e2a19a24ab57d15ce27a0eba",
    "layers.0.up_proj": "5551ff3c5b273cb2543fd9729b37c906a99d08ccb539f8f5d2e4ad9662f84bc8",
    "layers.0.v_proj": "277f61bf526ed7418c9fcf762f91737bf9ca947c2f9f5289eea4f4874d515e5f",
    "layers.1.down_proj": "fe8316b498575dd298ef0d541eb573bc329bac2b3c19585074928ccdfabb7c96",
    "layers.1.gate_proj": "8729186391475bc4c297b9140279c52d3910650bbdf8706fb020eca190686c31",
    "layers.1.k_proj": "6e217bcd4d7f133ab31c44883eecb07bffed3622c7d67c0cac317bb3d55eb171",
    "layers.1.o_proj": "3dd7c504157e2069b425308f000e2fd3abd07081f6c90d36529783b39752844c",
    "layers.1.q_proj": "91aca4a18f884e0a2c65afc1e0e81a2185d68cc64c8c83d70fdc840b20db6ba6",
    "layers.1.up_proj": "90642fddffcd67c5ba6793f85743a9f66a88c231f663919734ad7cd20aacb407",
    "layers.1.v_proj": "860f1725f5c7eb9631a7cce0807ad0995662cb0c7d3fd78b935acca24babf8bb",
    "lm_head": "ce9f56839232dcf14962b0c9dfdb3c3b61c25aa367bb26c1d41c4266fbcfc9bf",
}


def ids_of(text):
    return list(text.encode()) + [256]


class IntProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny.apm")
        cls.root, cls.mid = tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)

    def test_ops(self):
        self.assertEqual(I.rdiv(5, 2).item(), 3)
        self.assertEqual(I.rdiv(-5, 2).item(), -2)
        self.assertEqual(I.rdiv(-7, 2).item(), -3)
        n = np.array([0, 1, 2, 3, 4, 15, 16, (1 << 62) - 1], dtype=np.int64)
        r = I.isqrt(n)
        self.assertTrue(np.all(r * r <= n) and np.all((r + 1) * (r + 1) > n))
        z = np.arange(-20 * I.ONE, 1, 997, dtype=np.int64)
        err = np.abs(I.iexp_neg(z) / I.ONE - np.exp(z / I.ONE))
        self.assertLess(err.max(), 0.01)

    def test_decoder_golden(self):
        """The v1 decoder profile: the head's logits and the greedy decode."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_decoder.apm")
            root, mid = tiny_decoder_model(path)
            self.assertEqual(root, DECODER_GOLDEN["weights_root"])
            self.assertEqual(mid, DECODER_GOLDEN["model_id"])
            model = IntModel(path)
            for t in TEXTS:
                ids = ids_of(t)
                lg = model.logits(ids)
                self.assertEqual(apm.blake3_hex(lg.astype(np.int64).tobytes()), DECODER_GOLDEN["logits"][t], t)
                self.assertEqual(model.decode(ids), DECODER_GOLDEN["decoded"][t], t)

    def test_moe_golden(self):
        """The mixture of experts: the router's choice, the grouped experts, the weights."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_moe.apm")
            root, mid = tiny_moe_model(path)
            self.assertEqual(root, MOE_GOLDEN["weights_root"])
            self.assertEqual(mid, MOE_GOLDEN["model_id"])
            model = IntModel(path)
            self.assertEqual(model.c["num_experts"], 4)
            for text, golden in MOE_GOLDEN["logits"].items():
                lg = model.logits(ids_of(text))
                self.assertEqual(apm.blake3_hex(lg.astype(np.int64).tobytes()), golden, text)

    def test_deterministic(self):
        a = self.model.logits(ids_of("repeat"))
        b = IntModel(self.path).logits(ids_of("repeat"))
        self.assertTrue(np.array_equal(a, b))

    def test_backward_golden(self):
        """The v1 decoder profile's backward pass: the gradients."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_decoder.apm")
            tiny_decoder_model(path)
            model = IntModel(path)
            ids = ids_of("ApertureCoin")
            # The target of each position is the token that follows it; the
            # last position has no target.
            targets = ids[1:] + [0]
            grads = model.backward(ids, targets)
            self.assertEqual(sorted(grads), sorted(BACKWARD_GOLDEN))
            for name, want in BACKWARD_GOLDEN.items():
                q, exps = grads[name]
                got = hash_gradient(name, q.shape[0], q.shape[1], q, exps)
                self.assertEqual(got, want, name)


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "d.apm")
            root, mid = tiny_decoder_model(path)
            m = IntModel(path)
            print(repr({"weights_root": root, "model_id": mid,
                        "logits": {t: apm.blake3_hex(m.logits(ids_of(t)).astype(np.int64).tobytes()) for t in TEXTS},
                        "decoded": {t: m.decode(ids_of(t)) for t in TEXTS}}))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "d.apm")
            tiny_decoder_model(path)
            m = IntModel(path)
            ids = ids_of("ApertureCoin")
            g = m.backward(ids, ids[1:] + [0])
            print(repr({name: hash_gradient(name, q.shape[0], q.shape[1], q, exps)
                       for name, (q, exps) in sorted(g.items())}))
        sys.exit(0)
    unittest.main()
