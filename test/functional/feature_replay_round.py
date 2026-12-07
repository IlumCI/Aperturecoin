#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The research round's re-execution, done by the node (doc/research-market.md).

The committee does not trust a submitter's numbers: it re-executes the round
and compares the weights it gets with the ones the submitter claims. The
re-execution is exact because the round is integer-only arithmetic, and
because the inputs pin the corpus, the incumbent, the knobs, the seed and the
number of repetitions - so the comparison is a byte comparison.

`replayround` is that re-execution, done by the node: the round's inputs are
given as bytes, and the node runs the round and reports the result. The test
checks that the node's result is the one the Python reference produces, and
that a round naming a different incumbent is refused rather than run against
the wrong weights.

The node needs the round's model and the epoch's corpus, so the test runs it
with -powv3height=1, which is what makes the node load them.
"""

from test_framework import aperture_matmulpow_v3 as v3
from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal, assert_raises_rpc_error

# The epoch's corpus (src/model/round.cpp) and the round model (the tiny
# decoder, seed=1).
SEQUENCES = [list(range(1 + 9 * s, 10 + 9 * s)) for s in range(8)]
INCUMBENT = bytes.fromhex("7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6")

LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
REPETITIONS = 1
MARGIN_Q16 = 1

# The node's own values (src/test/protocolmodel_tests.cpp).
GOLDEN_INPUTS_COMMITMENT = "63bea9988e59ffe2f47f84d2ee25bf2b5feb7b158f40399bbe7790cd4ce566b1"
GOLDEN_RESULT_ROOT = "f92e488b556936c3c199458b66a8eae6281fb9ca12ec8d9f40c5fa14b065ab31"
GOLDEN_RESULT_COMMITMENT = "1e7ea8eb52c4a5da739d6f1f0e2b1a20521692873b8e1826f3fc4b51f3607ee5"


def round_inputs(corpus_root, incumbent=INCUMBENT):
    """The round's inputs, in their canonical encoding."""
    return v3.round_inputs_encode(corpus_root, bytes(32), incumbent, bytes(32),
                                  LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, REPETITIONS, MARGIN_Q16)


class ReplayRoundTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-powv3height=1"]]

    def run_test(self):
        node = self.nodes[0]
        corpus_root = v3.corpus_commitment(SEQUENCES)
        corpus = v3.corpus_encoding(SEQUENCES)

        self.log.info("The node re-executes the round and reports its result")
        out = node.replayround(round_inputs(corpus_root).hex(), corpus.hex())
        assert_equal(out["inputs_commitment"], GOLDEN_INPUTS_COMMITMENT)
        assert_equal(out["result_root"], GOLDEN_RESULT_ROOT)
        assert_equal(out["result_commitment"], GOLDEN_RESULT_COMMITMENT)
        assert_equal(out["steps"], len(SEQUENCES) * REPETITIONS)

        self.log.info("The same round, replayed twice, gives the same result")
        again = node.replayround(round_inputs(corpus_root).hex(), corpus.hex())
        assert_equal(again["result_commitment"], out["result_commitment"])

        self.log.info("A round that names a different incumbent is refused")
        assert_raises_rpc_error(-25, "the round's incumbent is not the model this node holds",
                                 node.replayround, round_inputs(corpus_root, bytes(32)).hex(), corpus.hex())

        self.log.info("A round whose corpus is not the one the inputs name is refused")
        assert_raises_rpc_error(-25, "the corpus is not the one the round's inputs name",
                                 node.replayround, round_inputs(bytes(32)).hex(), corpus.hex())

        self.log.info("The inputs have to be a canonical encoding")
        assert_raises_rpc_error(-8, "the round's inputs are not a canonical encoding",
                                 node.replayround, "00" * 20)
        # A trailing byte is a second reading of the same inputs, so it is
        # refused too.
        trailing = round_inputs(corpus_root).hex() + "00"
        assert_raises_rpc_error(-8, "the round's inputs are not a canonical encoding",
                                 node.replayround, trailing)


if __name__ == '__main__':
    ReplayRoundTest().main()
