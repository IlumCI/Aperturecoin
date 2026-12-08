#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The market's command line, against a node (contrib/aperture-sdk/aperture_market.py).

The interface is only an interface if it runs: this drives the CLI the way a
participant would - an evaluator registering a bond, a proposer committing a
round - and reads the result back through the registry's RPC.
"""

import json
import os
import subprocess
import sys

from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal, get_auth_cookie, rpc_port

CLI = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk", "aperture_market.py")
BOND = 1 * 100000000


class MarketCLITest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-powv3vesting=2", "-powv3committee=1", "-powv3threshold=1"]]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def cli(self, *argv):
        node = self.nodes[0]
        user, password = get_auth_cookie(node.datadir, "regtest")
        out = subprocess.run([sys.executable, CLI, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                              "--user", user, "--password", password] + list(argv),
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("the market CLI failed (%s):\n%s\n%s" % (" ".join(argv), out.stdout, out.stderr))
        return out.stdout

    def run_test(self):
        node = self.nodes[0]
        addr = node.getnewaddress()
        node.generatetoaddress(110, addr)

        self.log.info("An evaluator registers through the CLI")
        key = bytes(range(32))
        out = self.cli("register", "--key", key.hex(), "--classes", "5", "--bond", str(BOND), "--owner", addr)
        assert "registered in" in out, out
        node.generatetoaddress(1, addr)
        evaluators = node.getresearchstate()["evaluators"]
        assert_equal(len(evaluators), 1)
        assert_equal(evaluators[0]["key"], key.hex())
        assert_equal(evaluators[0]["value"], BOND)

        self.log.info("A proposer commits a round through the CLI")
        commitment = bytes(range(32))
        self.cli("commit", "--round", "7", "--inputs", commitment.hex())
        node.generatetoaddress(1, addr)
        record = next(r for r in node.getresearchstate()["rounds"] if r["round"] == 7)
        assert_equal(record["inputs_commitment"], commitment[::-1].hex())

        self.log.info("Anyone reads the state through the CLI")
        state = json.loads(self.cli("state"))
        assert_equal(len(state["evaluators"]), 1)
        assert_equal(len(state["rounds"]), 1)


if __name__ == '__main__':
    MarketCLITest().main()
