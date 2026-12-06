#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A research round's inputs: the golden values (doc/research-market.md).

The round's commitment is what goes on chain, so the node and the SDK have to
agree on it byte for byte: the commitment is a hash of one canonical
encoding, and the encoding has exactly one reading.

Run: python3 test/test_round.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk.round import RoundInputs  # noqa: E402

# The golden commitment, from the node's implementation
# (src/test/protocolmodel_tests.cpp). The inputs are written out rather than
# generated, so that the two implementations cannot disagree about them.
CORPUS_ROOT = bytes(range(32))
SEED = bytes(range(32, 64))
INCUMBENT_ROOT = bytes(range(64, 96))
LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
REPETITIONS = 200
MARGIN_Q16 = 65536
GOLDEN_COMMITMENT = "5a0881e069f18b91b7836ab4bffbc3723b060a070574bc81fec4d984b9626c30"


def inputs():
    return RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, LR_Q16, BETA1_Q16, BETA2_Q16,
                       EPS_Q16, REPETITIONS, MARGIN_Q16)


class RoundInputsTest(unittest.TestCase):
    def test_commitment(self):
        self.assertEqual(inputs().commitment().hex(), GOLDEN_COMMITMENT)

    def test_encoding_is_one_reading(self):
        """Every field is fixed width, so the encoding's length is fixed."""
        self.assertEqual(len(inputs().encode()), 16 + 32 * 3 + 8 * 4 + 4 + 8)

    def test_rejects_malformed(self):
        with self.assertRaises(ValueError):
            RoundInputs(b"\x00" * 31, SEED, INCUMBENT_ROOT, LR_Q16, BETA1_Q16, BETA2_Q16,
                        EPS_Q16, REPETITIONS, MARGIN_Q16).encode()
        with self.assertRaises(ValueError):
            RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, LR_Q16, BETA1_Q16, BETA2_Q16,
                        EPS_Q16, 0, MARGIN_Q16).encode()

    def test_different_inputs_different_commitment(self):
        other = RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, LR_Q16 + 1, BETA1_Q16, BETA2_Q16,
                            EPS_Q16, REPETITIONS, MARGIN_Q16)
        self.assertNotEqual(inputs().commitment(), other.commitment())


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        print(repr({"commitment": inputs().commitment().hex()}))
    else:
        unittest.main()
