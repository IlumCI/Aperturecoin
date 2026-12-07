#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The proof of work's spec and batch (doc/pouw-v3.md).

The spec and the batch are on-chain formats, so the node and the SDK have to
agree on them byte for byte: each is one canonical encoding, and each has
exactly one reading. The golden values come from the node's implementation
(src/test/protocolmodel_tests.cpp), and the inputs are written out rather
than generated, so the two implementations cannot disagree about them.

Run: python3 test/test_powv3.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_sdk.powv3 import (PoWSpec, PoWBatch, PoWBatchEntry,  # noqa: E402
                                batch_window)
from aperture_sdk.round import Corpus  # noqa: E402
from aperture_model import apm  # noqa: E402
from aperture_model.powv3 import batch_trace, panel, panel_matches  # noqa: E402
from aperture_model.qwen3 import IntModel, tiny_decoder_model  # noqa: E402

# The golden values, from the node's implementation
# (src/test/protocolmodel_tests.cpp).
CORPUS_ROOT = bytes(range(32))
WEIGHTS_ROOT = bytes(range(32, 64))
SEED = bytes(range(64, 96))
CORPUS_LEN = 8
BATCH_SIZE = 2
LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
GOLDEN_SPEC_COMMITMENT = "a14aa75e96fd6220cbb01cfe61daf608f85ca5a67843870a7f57df739521836f"

# The corpus the batch's sequences are in: four sequences of five tokens.
SEQUENCES = [
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
]
GOLDEN_CORPUS_ROOT = "427068c0391f0f9b3683262669c9a031d162d819ae6654a32c65fd082cfb7a17"
GOLDEN_BATCH_COMMITMENT = "949ac878455b38dc2185702246f8e9934510cc77efac88265dc5e18e791402e3"

# The panel of a fixed tile of the tiny decoder model's forward pass over the
# batch's two sequences, from the node's implementation
# (src/test/protocolmodel_tests.cpp). The two implementations have to reach
# the same bytes, or a node and a miner disagree about what the panel is.
GOLDEN_PANEL = "754d9f0083809e8bf0f7e4ef0d5ebbe34805903a7782a457b4d86da6ef786f42"


def spec():
    return PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                   LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)


def corpus():
    return Corpus(SEQUENCES)


def batch(base=0):
    """The batch of the window at `base`: the corpus's sequences and their proofs."""
    c = corpus()
    entries = []
    for index in batch_window(base, BATCH_SIZE, len(SEQUENCES)):
        entries.append(PoWBatchEntry(index, SEQUENCES[index], c.proof(index)))
    return PoWBatch(entries)


class PoWSpecTest(unittest.TestCase):
    def test_commitment(self):
        s = spec()
        self.assertTrue(s.valid())
        self.assertEqual(s.commitment().hex(), GOLDEN_SPEC_COMMITMENT)

    def test_encoding_is_one_reading(self):
        # Every field is fixed width, so the encoding's length follows from
        # the fields and nothing else can be read into it.
        s = spec()
        self.assertEqual(len(s.encode()), len(b"AperturePoWSpec/v1") + 32 * 3 + 8 + 4 + 8 * 4)

    def test_valid(self):
        self.assertFalse(PoWSpec(b"", WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                                 LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16).valid())
        bad = PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, 0, BATCH_SIZE,
                      LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        self.assertFalse(bad.valid())
        bad = PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                      0, BETA1_Q16, BETA2_Q16, EPS_Q16)
        self.assertFalse(bad.valid())

    def test_commitment_covers_every_field(self):
        s = spec()
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN + 1,
                                                     BATCH_SIZE, LR_Q16, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN,
                                                     BATCH_SIZE + 1, LR_Q16, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN,
                                                     BATCH_SIZE, LR_Q16 + 1, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())


class PoWBatchTest(unittest.TestCase):
    def test_commitment(self):
        b = batch()
        self.assertEqual(b.commitment().hex(), GOLDEN_BATCH_COMMITMENT)

    def test_membership(self):
        c = corpus()
        self.assertEqual(c.commitment().hex(), GOLDEN_CORPUS_ROOT)
        b = batch()
        self.assertTrue(b.verify_membership(c.commitment()))
        # A sequence that is not in the corpus does not verify, even with the
        # proof of a sequence that is.
        forged = PoWBatchEntry(0, [1, 2, 3, 4, 99], b.entries[0].proof)
        self.assertFalse(PoWBatch([forged]).verify_membership(c.commitment()))

    def test_valid(self):
        b = batch()
        self.assertTrue(b.valid(257, len(SEQUENCES)))
        # An id past the vocabulary is refused.
        bad = PoWBatch([PoWBatchEntry(0, [1, 2, 3, 4, 999], b.entries[0].proof)])
        self.assertFalse(bad.valid(257, len(SEQUENCES)))
        # An index past the corpus is refused.
        bad = PoWBatch([PoWBatchEntry(99, [1, 2, 3, 4, 5], b.entries[0].proof)])
        self.assertFalse(bad.valid(257, len(SEQUENCES)))
        # The same sequence twice is refused.
        twice = PoWBatch([b.entries[0], b.entries[0]])
        self.assertFalse(twice.valid(257, len(SEQUENCES)))
        # A sequence too short to train on is refused.
        short = PoWBatch([PoWBatchEntry(0, [1], b.entries[0].proof)])
        self.assertFalse(short.valid(257, len(SEQUENCES)))

    def test_window(self):
        # The window is derived from the height, so the miner does not choose
        # the data. It wraps at the corpus's end.
        self.assertEqual(batch_window(0, 2, 4), [0, 1])
        self.assertEqual(batch_window(3, 2, 4), [3, 0])
        b = batch(0)
        self.assertTrue(b.matches_window(0, 2, len(SEQUENCES)))
        # A different window does not match.
        self.assertFalse(b.matches_window(1, 2, len(SEQUENCES)))
        # Nor does a different count.
        self.assertFalse(b.matches_window(0, 3, len(SEQUENCES)))


class PoWPanelTest(unittest.TestCase):
    """The panel, recomputed from the model's forward pass over the batch.

    The golden values come from the node's implementation
    (src/test/protocolmodel_tests.cpp), over the tiny decoder model and the
    same two corpus sequences. The two implementations have to agree byte for
    byte, or a node and a miner disagree about what the panel is.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_decoder.apm")
        tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)
        # The batch: the two corpus sequences, as the node's test has them.
        cls.entries = [[5, 6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19, 20]]

    def test_panel_golden(self):
        trace = batch_trace(self.model, self.entries)
        # The op, the row tile and the K-block of the node's test.
        p = panel(trace, 0, 0, 0, 8)
        self.assertIsNotNone(p)
        self.assertEqual(apm.blake3_hex(p.tobytes()), GOLDEN_PANEL)
        # A different op is a different panel: the o projection consumes the
        # attention output, not the layer's input.
        other = panel(trace, 3, 0, 0, 8)
        self.assertIsNotNone(other)
        self.assertNotEqual(apm.blake3_hex(other.tobytes()), GOLDEN_PANEL)

    def test_panel_is_the_activation(self):
        # The panel is the model's activation: it is the trace's own bytes,
        # cut out of the op's activation.
        trace = batch_trace(self.model, self.entries)
        op, rows, d_in, q = trace[0]
        p = panel(trace, 0, 0, 0, 8)
        for x in range(8):
            self.assertTrue(np.array_equal(p[x, :], q[x, 0:8]))

    def test_panel_matches(self):
        trace = batch_trace(self.model, self.entries)
        p = panel(trace, 0, 0, 0, 8)
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, p.reshape(-1).tolist())
        self.assertTrue(ok, why)
        # A panel that is not the model's is refused, and the reason says so.
        fabricated = p.copy()
        # The bytes are wrapped, so the value stays an int8.
        raw = fabricated.view(np.uint8).reshape(-1)
        raw[0] = (int(raw[0]) + 1) % 256
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, fabricated.reshape(-1).tolist())
        self.assertFalse(ok)
        self.assertTrue(why)
        # And a panel of the wrong size is refused.
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, p.reshape(-1).tolist()[:-1])
        self.assertFalse(ok)

    def test_tile_outside_the_activation(self):
        # The kernel pads the rows up to a multiple of the rank, so its last
        # tile reaches into the padding. A panel of zeroes is a panel a miner
        # can produce without running the forward pass at all, so such a tile
        # is refused rather than recomputed.
        trace = batch_trace(self.model, self.entries)
        rows = trace[0][1]
        self.assertIsNone(panel(trace, 0, rows // 8, 0, 8))


if __name__ == "__main__":
    unittest.main()
