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
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk.powv3 import (PoWSpec, PoWBatch, PoWBatchEntry,  # noqa: E402
                                batch_window)
from aperture_sdk.round import Corpus  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
