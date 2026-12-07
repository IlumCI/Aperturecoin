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
from aperture_model.round import matrices, run_round, tiny_corpus  # noqa: E402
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


def margin(model, sequences):
    """The mean gap between the best logit and the target's, over the corpus.

    The logits are Q16, so the gap is in Q16 too. It is a proxy for the
    loss - the smaller it is, the better the model predicts the corpus.
    """
    import numpy as np
    from aperture_model import intops as I
    c = model.c
    total = 0.0
    count = 0
    for seq in sequences:
        ids = [int(t) for t in seq]
        T = len(ids)
        P = T - 1
        ids_f = np.asarray(ids[:P])
        eq = model.t["embed.q"][ids_f].astype(np.int64)
        es = np.asarray(model.t["embed.s"][ids_f], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))
        for i in range(c["num_hidden_layers"]):
            x, _ = model._layer_fwd(x, i)
        hn, _ = I.rmsnorm_fwd(x, model.t["norm"])
        q, m = I.quantize_groups(hn, per_tensor=model.exponent_scales)
        wq, ws = model.head_weights()
        logits = I.weight_matmul(q, m, wq, ws)
        for t in range(P):
            row = logits[t]
            total += float(np.max(row)) - float(row[ids[t + 1]])
            count += 1
    return total / max(count, 1)

class ReplayedRoundTest(unittest.TestCase):
    """The round the node replays (the `replayround` RPC).

    The committee re-executes a round rather than trusting the submitter's
    numbers, and the node does the same re-execution: the round's inputs are
    given as bytes, and the node runs the round and reports the result. The
    two implementations have to reach the same result, byte for byte.
    """

    def test_the_replayed_round_matches(self):
        from aperture_sdk.round import Corpus, RoundInputs, result_commitment

        # The corpus: the built-in one, which the node's regtest epoch
        # pins (src/model/round.cpp).
        corpus = Corpus(tiny_corpus())
        incumbent = bytes.fromhex("7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6")
        inputs = RoundInputs(corpus.commitment(), bytes(32), incumbent, bytes(32),
                             4096, 58982, 58982, 1, 1, 1)

        model = build()
        after = run_round(model, corpus.sequences, 4096, 58982, 58982, 1, 1)
        root = hash_round_weights(model.c["profile"], after)
        commitment = result_commitment(inputs.commitment(), root)

        # The node's own values (src/test/protocolmodel_tests.cpp).
        self.assertEqual(inputs.commitment().hex(),
                         "63bea9988e59ffe2f47f84d2ee25bf2b5feb7b158f40399bbe7790cd4ce566b1")
        self.assertEqual(root.hex(),
                         "f92e488b556936c3c199458b66a8eae6281fb9ca12ec8d9f40c5fa14b065ab31")
        self.assertEqual(commitment.hex(),
                         "1e7ea8eb52c4a5da739d6f1f0e2b1a20521692873b8e1826f3fc4b51f3607ee5")

    def test_the_inputs_encode_once(self):
        from aperture_sdk.round import RoundInputs

        corpus_root = bytes(range(32))
        seed = bytes(range(32, 64))
        incumbent = bytes(range(64, 96))
        result = bytes(range(96, 128))
        inputs = RoundInputs(corpus_root, seed, incumbent, result, 1024, 58982, 58982, 1, 2, 3)
        encoded = inputs.encode()
        # The tag, the four roots, the four constants, the repetitions and the
        # margin: every field is fixed width, so the encoding has one length.
        self.assertEqual(len(encoded), len(b"ApertureRound/v1") + 32 * 4 + 8 * 4 + 4 + 8)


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

    def test_the_loss_goes_down(self):
        """The round has to make the model better, not just different.

        The margin is the gap between the best logit and the target's, over
        the corpus's positions: the smaller it is, the better the model
        predicts the corpus. The round's whole point is that it improves
        the model, and this is the check that it does.
        """
        model = build()
        before = margin(model, SEQUENCES)
        run_round(model, SEQUENCES, LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS)
        after = margin(model, SEQUENCES)
        self.assertLess(after, before, "the round did not improve the model")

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
