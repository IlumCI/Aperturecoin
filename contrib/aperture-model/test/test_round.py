#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A research round's inputs, commit and result (doc/research-market.md).

The round's commitment is what goes on chain, so the node and the SDK have
to agree on it byte for byte: the commitment is a hash of one canonical
encoding, and the encoding has exactly one reading.

Run: python3 test/test_round.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk.round import (RoundInputs, RoundCommit, Corpus, result_commitment,  # noqa: E402
                                hash_round_weights, find_commits)

# The golden values, from the node's implementation
# (src/test/modelprofile_tests.cpp). The inputs are written out rather than
# generated, so that the two implementations cannot disagree about them.
CORPUS_ROOT = bytes(range(32))
SEED = bytes(range(32, 64))
INCUMBENT_ROOT = bytes(range(64, 96))
# The incumbent's provenance: the result commitment of the round that
# produced the incumbent.
INCUMBENT_RESULT = bytes(range(96, 128))
LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
REPETITIONS = 200
MARGIN_Q16 = 65536
GOLDEN_COMMITMENT = "2016d6b915a0bd932aff0ed125c02a9fdc94dee2484ac3f7afe4033b77aee902"

# The commit's marker: OP_RETURN || push("APSC") || push(round id) ||
# push(family) || push(commitment).
GOLDEN_MARKER = (
    "6a04"
    "41505343"
    "08"
    "0700000000000000"
    "04"
    "00000000"
    "20"
    "2016d6b915a0bd932aff0ed125c02a9fdc94dee2484ac3f7afe4033b77aee902"
)

# The result's commitment: the weights' root, bound to the round's inputs.
GOLDEN_RESULT_ROOT = bytes(range(200, 232))
GOLDEN_RESULT_COMMITMENT = "aba5e2950b573900fa465bd51f283a186f3f839d0e15a6c59794dcf0048cb75c"


def inputs():
    return RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, INCUMBENT_RESULT, LR_Q16, BETA1_Q16, BETA2_Q16,
                       EPS_Q16, REPETITIONS, MARGIN_Q16)


class RoundInputsTest(unittest.TestCase):
    def test_commitment(self):
        self.assertEqual(inputs().commitment().hex(), GOLDEN_COMMITMENT)

    def test_encoding_is_one_reading(self):
        """Every field is fixed width, so the encoding's length is fixed."""
        self.assertEqual(len(inputs().encode()), 16 + 32 * 4 + 8 * 4 + 4 + 8)

    def test_rejects_malformed(self):
        with self.assertRaises(ValueError):
            RoundInputs(b"\x00" * 31, SEED, INCUMBENT_ROOT, INCUMBENT_RESULT, LR_Q16, BETA1_Q16, BETA2_Q16,
                        EPS_Q16, REPETITIONS, MARGIN_Q16).encode()
        with self.assertRaises(ValueError):
            RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, INCUMBENT_RESULT, LR_Q16, BETA1_Q16, BETA2_Q16,
                        EPS_Q16, 0, MARGIN_Q16).encode()

    def test_different_inputs_different_commitment(self):
        other = RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, INCUMBENT_RESULT, LR_Q16 + 1, BETA1_Q16, BETA2_Q16,
                            EPS_Q16, REPETITIONS, MARGIN_Q16)
        self.assertNotEqual(inputs().commitment(), other.commitment())


ROUND_MATRICES = [
    ("layers.0.q", 2, 3, [1, 2], [1, -2, 3, -4, 5, -6]),
    ("lm_head", 1, 2, [-3], [7, -8]),
]
GOLDEN_ROUND_WEIGHTS = "9a21e481e050f3cabb8aee0de412ba2b5723a3b298501369f1bae0c37a216cd6"


class RoundResultTest(unittest.TestCase):
    def test_round_weights_hash(self):
        got = hash_round_weights("aperture-int-v1", ROUND_MATRICES).hex()
        self.assertEqual(got, GOLDEN_ROUND_WEIGHTS)

    def test_order_matters(self):
        """The names are in the hash, so a reordering changes it."""
        swapped = [ROUND_MATRICES[1], ROUND_MATRICES[0]]
        self.assertNotEqual(hash_round_weights("aperture-int-v1", swapped),
                            hash_round_weights("aperture-int-v1", ROUND_MATRICES))

    def test_profile_matters(self):
        self.assertNotEqual(hash_round_weights("aperture-int-v9", ROUND_MATRICES),
                            hash_round_weights("aperture-int-v1", ROUND_MATRICES))


# The corpus: three sequences of token ids.
CORPUS_SEQUENCES = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
GOLDEN_CORPUS_COMMITMENT = "127bbbec1b572e3efe6b30ea35a364617b576705beb5d80e7b2a7a127ce3236f"


class CorpusTest(unittest.TestCase):
    def test_commitment(self):
        self.assertEqual(Corpus(CORPUS_SEQUENCES).commitment().hex(), GOLDEN_CORPUS_COMMITMENT)

    def test_encoding_is_one_reading(self):
        """Every field is fixed width, so the encoding's length is fixed."""
        enc = Corpus(CORPUS_SEQUENCES).encode()
        self.assertEqual(len(enc), 17 + 4 + sum(4 + 4 * len(s) for s in CORPUS_SEQUENCES))

    def test_membership_proofs(self):
        """A sequence is in the corpus, and the proof says so.

        The block has to carry the batch it trains on, so a node has to be
        able to check that the batch is in the corpus without downloading
        the corpus. That is what the Merkle root is for.
        """
        c = Corpus(CORPUS_SEQUENCES)
        root = c.commitment()
        for i, seq in enumerate(CORPUS_SEQUENCES):
            proof = c.proof(i)
            self.assertTrue(Corpus.verify(root, i, seq, proof), "sequence %d" % i)
            # A different sequence at the same index does not verify.
            other = list(seq)
            other[0] = other[0] + 1
            self.assertFalse(Corpus.verify(root, i, other, proof))
            # And the proof of one index does not verify another.
            if i + 1 < len(CORPUS_SEQUENCES):
                self.assertFalse(Corpus.verify(root, i + 1, seq, proof))

    def test_different_corpus_different_commitment(self):
        other = Corpus([[1, 2, 3], [4, 6], [6, 7, 8, 9]])
        self.assertNotEqual(Corpus(CORPUS_SEQUENCES).commitment(), other.commitment())


class RoundCommitTest(unittest.TestCase):
    def test_marker(self):
        commit = RoundCommit(7, inputs().commitment())
        self.assertEqual(commit.marker_script().hex(), GOLDEN_MARKER)

    def test_marker_is_unspendable(self):
        """Everything after the OP_RETURN is a push, so the output cannot be spent."""
        script = RoundCommit(7, inputs().commitment()).marker_script()
        self.assertEqual(script[0], 0x6A)
        # The pushes: four bytes of tag, eight of round id, four of family,
        # thirty-two of commitment. Every one of them is a direct push.
        self.assertEqual(script[1], 4)
        self.assertEqual(script[6], 8)
        self.assertEqual(script[15], 4)
        self.assertEqual(script[20], 32)

    def test_result_commitment(self):
        got = result_commitment(inputs().commitment(), GOLDEN_RESULT_ROOT).hex()
        self.assertEqual(got, GOLDEN_RESULT_COMMITMENT)

    def test_find_commits(self):
        """The commits in a transaction, in the order the outputs appear."""
        commit = RoundCommit(7, inputs().commitment())
        other = RoundCommit(9, inputs().commitment())
        found = find_commits([b"\x00" * 10, commit.marker_script(), b"\x51", other.marker_script()])
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0].round_id, 7)
        self.assertEqual(found[1].round_id, 9)
        self.assertEqual(found[0].inputs_commitment, commit.inputs_commitment)

    def test_find_commits_ignores_other_outputs(self):
        self.assertEqual(find_commits([b"\x6a\x04APXM", b"\x00" * 40]), [])

    def test_result_is_bound_to_the_inputs(self):
        """A result from another round is a different commitment."""
        other = RoundInputs(CORPUS_ROOT, SEED, INCUMBENT_ROOT, INCUMBENT_RESULT, LR_Q16 + 1, BETA1_Q16, BETA2_Q16,
                            EPS_Q16, REPETITIONS, MARGIN_Q16).commitment()
        self.assertNotEqual(result_commitment(inputs().commitment(), GOLDEN_RESULT_ROOT),
                            result_commitment(other, GOLDEN_RESULT_ROOT))


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        print(repr({"commitment": inputs().commitment().hex(),
                    "marker": RoundCommit(7, inputs().commitment()).marker_script().hex(),
                    "result": result_commitment(inputs().commitment(), GOLDEN_RESULT_ROOT).hex(),
                    "round_weights": hash_round_weights("aperture-int-v1", ROUND_MATRICES).hex(),
                    "corpus": Corpus(CORPUS_SEQUENCES).commitment().hex()}))
    else:
        unittest.main()
