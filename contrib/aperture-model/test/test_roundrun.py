#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A round's re-execution (doc/research-market.md).

The round's loop is written twice: in C++ (`src/model/round.cpp`) and here.
The two have to reach the same weights from the same incumbent and the same
corpus - that is the whole point of the committee re-executing the round
rather than trusting the submitter's numbers.

The golden hash below is the C++'s, so the test fails if the two
implementations ever drift apart.

Run: python3 test/test_roundrun.py
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))

from aperture_model import qwen3  # noqa: E402
from aperture_model.round import matrices, run_round  # noqa: E402
from aperture_sdk.round import hash_round_weights  # noqa: E402

# The corpus: a few token sequences, in a fixed order. The order is pinned
# by the corpus's commitment, so it is written out here.
SEQUENCES = [
    [5, 6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15, 16],
    [17, 18, 19, 20, 21, 22],
]

LR_Q16 = 1024
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
REPETITIONS = 2

# The C++'s hash of the same round (src/test/protocolmodel_tests.cpp).
GOLDEN_ROOT = "750c6c8981e779a5b254cc92c9a9ed0ddbb1df362ee0565b61a0c30b914cf48c"


def build():
    """The tiny decoder model, the same one the C++ uses."""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "tiny.apm")
    qwen3.tiny_decoder_model(path, seed=1)
    return qwen3.IntModel(path)


class RoundRunTest(unittest.TestCase):
    def test_matches_the_cpp(self):
        """The two implementations reach the same weights."""
        model = build()
        after = run_round(model, SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        root = hash_round_weights(model.c["profile"], after).hex()
        self.assertEqual(root, GOLDEN_ROOT)

    def test_deterministic(self):
        """Two runs of the same round reach the same weights."""
        a = run_round(build(), SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        b = run_round(build(), SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        self.assertEqual([m[0] for m in a], [m[0] for m in b])
        for (an, ar, ac, ae, aq), (bn, br, bc, be, bq) in zip(a, b):
            self.assertEqual(an, bn)
            self.assertEqual(list(ae), list(be))
            self.assertEqual(list(aq), list(bq))

    def test_the_weights_move(self):
        """The round trains something."""
        model = build()
        before = matrices(model)
        after = run_round(model, SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        moved = False
        for (_, _, _, _, bq), (_, _, _, _, aq) in zip(before, after):
            if list(bq) != list(aq):
                moved = True
        self.assertTrue(moved, "the round did not move any weight")


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        model = build()
        after = run_round(model, SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        print("GOLDEN_ROOT = \"%s\"" % hash_round_weights(model.c["profile"], after).hex())
    else:
        unittest.main()
