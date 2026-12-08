#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The research pool's share of the subsidy (doc/research-market.md).

The share accrues to the pool rather than the miner, so a block's coinbase
pays less by exactly the share. The regtest share is set by -researchbps, and
the miner and the validator have to agree on it: if they did not, a mined
block would be rejected.

The pool is off on mainnet until the payout rule can spend it - a share that
nothing can spend would be a burn of the issuance, not a pool.
"""

import os
import sys

from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal

COIN = 100000000


class ResearchPoolTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-researchbps=1000"]]

    def run_test(self):
        node = self.nodes[0]
        node.generatetoaddress(1, node.getnewaddress())
        block = node.getblock(node.getbestblockhash())
        coinbase = node.getrawtransaction(block["tx"][0], True, block["hash"])
        paid = sum(int(o["value"] * COIN) for o in coinbase["vout"])
        # The regtest dev fund is off by default, so the only deduction from
        # the 50 SCIENCE subsidy is the pool's 10%.
        assert_equal(paid, 45 * COIN)
        # And the template says the same before the block is mined.
        template = node.getblocktemplate({"rules": ["segwit"]})
        assert_equal(template["coinbasevalue"], 45 * COIN)


if __name__ == '__main__':
    ResearchPoolTest().main()
