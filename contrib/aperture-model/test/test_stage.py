#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Pipeline stages: the split, the boundary roots, and shard-local verification.

The values here are the same ones src/test/modelprofile_tests.cpp pins, so the
C++ stage runner and this reference cannot drift apart.

Run: python3 test/test_stage.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_model import stage  # noqa: E402
from aperture_model.qwen3 import IntModel, tiny_decoder_model  # noqa: E402

TEXT = "ApertureCoin"
IDS = list(TEXT.encode()) + [256]

# The tiny decoder model (seed 1), stages over "ApertureCoin": the boundary
# commitments both implementations have to reproduce.
STAGE_GOLDEN = {
    "final": "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600",
    # The two-stage plan's boundaries: the embedding, the layer-0 output, the
    # final hidden state.
    "two_stage": [
        "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
        "0117d239ac0d41c403cd2a25c3e18e24992a5a1ae1d549e02c48757c5b279638",
        "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600",
    ],
    # A three-stage plan over a two-layer model: the empty stage in the middle
    # is a no-op, and its input and output are the boundary it was handed.
    "three_stage": [
        "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
        "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
        "0117d239ac0d41c403cd2a25c3e18e24992a5a1ae1d549e02c48757c5b279638",
        "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600",
    ],
}


class StageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_decoder.apm")
        tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)
        cls.layers = cls.model.c["num_hidden_layers"]

    def test_split_is_contiguous_and_balanced(self):
        for layers in (1, 2, 7):
            for n in (1, 2, 3, 7, 9):
                plan = stage.split_stages(layers, n)
                self.assertEqual(len(plan), n)
                self.assertEqual(plan[0][0], 0)
                self.assertEqual(plan[-1][1], layers)
                for (f, l), (nf, _nl) in zip(plan, plan[1:] + [plan[-1]]):
                    self.assertLessEqual(f, l)
                    if (f, l) != plan[-1]:
                        self.assertEqual(l, nf, "a gap or an overlap")
                sizes = [l - f for f, l in plan]
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_stages_reproduce_the_full_forward(self):
        """A plan's run is bit for bit the whole stack's run, for any split."""
        x0 = self.model.tokens(IDS)
        whole = x0
        for i in range(self.layers):
            whole, _ = self.model._layer_fwd(whole, i)
        for n in (1, 2, 3, self.layers):
            got, results = stage.run_stages(self.model, stage.split_stages(self.layers, n), x0)
            self.assertTrue(np.array_equal(got, whole), f"{n} stages")
            self.assertEqual(len(results), n)
            # Each stage's result is the one its signature says it is: its
            # input root is the carry it was handed, and its output root is
            # what running it from that carry produces.
            carry = x0
            for st, inp, op in results:
                self.assertEqual(inp, stage.hash_boundary(carry))
                after, _i, _o = stage.run_stage(self.model, st, np.array(carry, copy=True))
                self.assertEqual(op, stage.hash_boundary(after))
                carry = after

    def test_boundary_roots_are_golden(self):
        x0 = self.model.tokens(IDS)
        got, results = stage.run_stages(self.model, stage.split_stages(self.layers, 2), x0)
        self.assertEqual(stage.hash_boundary(got).hex(), STAGE_GOLDEN["final"])
        roots = [r[1].hex() for r in results] + [results[-1][2].hex()]
        self.assertEqual(roots, STAGE_GOLDEN["two_stage"])
        _got, results = stage.run_stages(self.model, stage.split_stages(self.layers, 3), x0)
        roots = [r[1].hex() for r in results] + [results[-1][2].hex()]
        self.assertEqual(roots, STAGE_GOLDEN["three_stage"])

    def test_root_binds_its_content_and_its_shape(self):
        x0 = self.model.tokens(IDS)
        base = stage.hash_boundary(x0)
        self.assertEqual(base, stage.hash_boundary(np.array(x0, copy=True)))
        bumped = np.array(x0, copy=True)
        bumped[0, 0] += 1
        self.assertNotEqual(base, stage.hash_boundary(bumped), "the values are not in the hash")
        last = np.array(x0, copy=True)
        last[-1, -1] -= 1
        self.assertNotEqual(base, stage.hash_boundary(last), "the last value is not in the hash")
        self.assertNotEqual(stage.hash_boundary(x0.reshape(-1, x0.shape[1] // 2)), base,
                            "the shape is not in the hash")

    def test_verify_stage_rejects_fabrication(self):
        x0 = self.model.tokens(IDS)
        st = (0, 1)
        _x, inp, op = stage.run_stage(self.model, st, x0)
        self.assertTrue(stage.verify_stage(self.model, st, x0, inp, op))
        self.assertFalse(stage.verify_stage(self.model, st, x0, bytes(32), op), "a made-up input root")
        self.assertFalse(stage.verify_stage(self.model, st, x0, inp, bytes(32)), "a made-up output root")
        # The weights are what a verifier is checking: the same activations
        # and the same claims, but the stage held from a different model.
        with tempfile.TemporaryDirectory() as d:
            other_path = os.path.join(d, "other.apm")
            tiny_decoder_model(other_path, seed=2)
            other = IntModel(other_path)
        self.assertEqual(other.c["num_hidden_layers"], self.model.c["num_hidden_layers"])
        self.assertFalse(np.array_equal(other.t["layers.0.q_proj.q"], self.model.t["layers.0.q_proj.q"]),
                         "the two fixtures have the same weights")
        self.assertFalse(stage.verify_stage(other, st, x0, inp, op),
                         "a stage from another model passed verification")


if __name__ == "__main__":
    unittest.main()
