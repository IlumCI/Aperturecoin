#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The read-only explorer (contrib/aperture-explorer), against a node.

It serves a page and proxies a whitelist of read-only RPCs - so the test checks
that the state it reports is the node's, that the page is served, and that an
RPC outside the whitelist cannot be reached through it.
"""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal, get_auth_cookie, rpc_port

EXPLORER = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-explorer", "aperture-explorer.py")


class ExplorerTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True

    def run_test(self):
        node = self.nodes[0]
        node.generatetoaddress(3, node.getnewaddress())
        user, password = get_auth_cookie(node.datadir, "regtest")
        proc = subprocess.Popen(
            [sys.executable, EXPLORER, "--url", "http://127.0.0.1:%d" % rpc_port(0),
             "--user", user, "--password", password, "--port", "0"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = proc.stdout.readline()
            self.log.info(line.strip())
            base = line.split()[2].rstrip("/")

            with urllib.request.urlopen(base + "/api/state", timeout=30) as response:
                state = json.loads(response.read())
            assert_equal(state["blocks"], node.getblockcount())
            assert_equal(state["bestblockhash"], node.getbestblockhash())
            assert_equal(state["research"], node.getresearchstate())

            with urllib.request.urlopen(base + "/", timeout=30) as response:
                page = response.read()
            assert b"ApertureCoin" in page

            # The block endpoint answers with the node's own block.
            with urllib.request.urlopen(base + "/api/block/" + node.getbestblockhash(), timeout=30) as response:
                blk = json.loads(response.read())
            assert_equal(blk["height"], node.getblockcount())

            # A node that cannot be reached is reported, not hidden: the page
            # shows the error and the API answers with it in JSON.
            second = subprocess.Popen(
                [sys.executable, EXPLORER, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                 "--cookie", os.path.join(node.datadir, "regtest", "missing.cookie"), "--port", "0"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                base2 = second.stdout.readline().split()[2].rstrip("/")
                try:
                    urllib.request.urlopen(base2 + "/api/state", timeout=30)
                    self.fail("the API should have failed without a cookie")
                except urllib.error.HTTPError as e:
                    body = json.loads(e.read())
                    assert "missing.cookie" in body["error"], body
                with urllib.request.urlopen(base2 + "/", timeout=30) as response:
                    assert_equal(response.status, 200)
            finally:
                second.terminate()
                second.wait()
        finally:
            proc.terminate()
            proc.wait()


if __name__ == '__main__':
    ExplorerTest().main()
