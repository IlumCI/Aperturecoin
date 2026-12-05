#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Golden vectors for the integer profile (tiny model, byte tokenizer).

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
from aperture_model.qwen3 import IntModel, tiny_decoder_model, tiny_model  # noqa: E402

GOLDEN = {
    "weights_root": "75ed16ed07b559919dd343b24d72c06a6ae582bb55278a81264012a151e46c17",
    "model_id": "f4cb7bf674eedb6bec59de9f06510ecd42599ab4a903366c4c22b56e6c2bc31d",
    "embeddings": {
        "": "974e6dd48a44d827fee01618ad45baaacc55bbe712dc9efbaa102d6d5615695d",
        "ApertureCoin": "20857c80a0bb06d05653a933ae14062649a95c57017ed190c227791bd34111ed",
        "The quick brown fox jumps over the lazy dog.": "de035429b91db700b5161e63431a8406b6d443b20d0ff4bfddf13e34dcea9eae",
    },
}
TEXTS = ["", "ApertureCoin", "The quick brown fox jumps over the lazy dog."]

# The v1 decoder profile (doc/protocol-model-v3.md): the decoder head's logits
# and the greedy decode, over the tiny decoder model.
DECODER_GOLDEN = {
    "weights_root": "d534c2256966b416e9864a0c7551976868aa88605132084312cea75232a617d8",
    "model_id": "c6ea5a35384d1d5be0cf0dbaabd256120d68cc35574cd13659101b298d2f9d33",
    "logits": {
        "": "dffa3048818478c4f5272476aac6482fed59a722fe4f3ecb1aca60392c147907",
        "ApertureCoin": "1e9fadb108746b8eee561a275e1ab9efd1e73a4c4927f670b5e82e99f55ff976",
        "The quick brown fox jumps over the lazy dog.": "4ccca8e3890d317c69ac2b97a525ae9d8964a20ae0079e6ca3342cd2106bbdeb",
    },
    "decoded": {
        "": 31,
        "ApertureCoin": 45,
        "The quick brown fox jumps over the lazy dog.": 213,
    },
}


def ids_of(text):
    return list(text.encode()) + [256]


class IntProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny.apm")
        cls.root, cls.mid = tiny_model(cls.path)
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

    def test_golden(self):
        self.assertEqual(self.root, GOLDEN["weights_root"])
        self.assertEqual(self.mid, GOLDEN["model_id"])
        for t in TEXTS:
            e = self.model.embed_ids(ids_of(t))
            self.assertEqual(apm.blake3_hex(e.tobytes()), GOLDEN["embeddings"][t], t)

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

    def test_deterministic(self):
        a = self.model.embed_ids(ids_of("repeat"))
        b = IntModel(self.path).embed_ids(ids_of("repeat"))
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            root, mid = tiny_model(os.path.join(d, "t.apm"))
            m = IntModel(os.path.join(d, "t.apm"))
            print(repr({"weights_root": root, "model_id": mid,
                        "embeddings": {t: apm.blake3_hex(m.embed_ids(ids_of(t)).tobytes()) for t in TEXTS}}))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "d.apm")
            root, mid = tiny_decoder_model(path)
            m = IntModel(path)
            print(repr({"weights_root": root, "model_id": mid,
                        "logits": {t: apm.blake3_hex(m.logits(ids_of(t)).astype(np.int64).tobytes()) for t in TEXTS},
                        "decoded": {t: m.decode(ids_of(t)) for t in TEXTS}}))
        sys.exit(0)
    unittest.main()
