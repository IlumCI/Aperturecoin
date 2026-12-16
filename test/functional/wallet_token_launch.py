#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Launching a token end to end: genesis, mint, distribute (aperture_sdk.token).

The wallet's token RPCs create a category and move what exists; the SDK adds
the two steps they lack - minting new supply from the minting NFT, and batch
distribution - plus the prefix codec. This test runs the whole launch against
a node: the codec must agree with the node's own parser, the minted supply
must appear in the wallet with the minting NFT kept, and the distribution must
pay exactly the requested amounts - to a second wallet, so the balances prove
it - through the SDK and through the CLI.
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk import token as TK  # noqa: E402

from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal, get_auth_cookie, rpc_port  # noqa: E402

CLI = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk", "aperture_token.py")


class TokenLaunchTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 2
        self.setup_clean_chain = True
        self.extra_args = [["-fallbackfee=0.0001"], []]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def balances(self, node, category):
        return node.listtokens()["balances"].get(category, {"amount": "0", "nfts": 0})

    def token_outputs_of(self, txid):
        """The token-carrying outputs of a transaction, by address."""
        tx = self.nodes[0].getrawtransaction(txid, True)
        return {vout["scriptPubKey"]["addresses"][0]: vout["tokenData"]
                for vout in tx["vout"] if "tokenData" in vout}

    def cli(self, *argv):
        node = self.nodes[0]
        user, password = get_auth_cookie(node.datadir, "regtest")
        out = subprocess.run([sys.executable, CLI, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                              "--user", user, "--password", password] + list(argv),
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("the token CLI failed (%s):\n%s\n%s" % (" ".join(argv), out.stdout, out.stderr))
        return out.stdout

    def assert_fails(self, exc, regex, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except exc as e:
            if regex not in str(e):
                raise AssertionError("%r does not contain %r" % (str(e), regex))
            return
        raise AssertionError("%s was not raised" % exc.__name__)

    def run_test(self):
        node, other = self.nodes
        rpc = lambda method, *params: getattr(node, method)(*params)  # noqa: E731
        node.generatetoaddress(120, node.getnewaddress())
        self.sync_all()
        miner = node.getnewaddress()
        alice = node.getnewaddress()
        # The recipients are the other wallet's, so the balances move.
        bob, carol, nft_holder = other.getnewaddress(), other.getnewaddress(), other.getnewaddress()

        self.log.info("Genesis: a category with a minting NFT")
        category = TK.genesis(rpc, alice, 0, TK.NFT("minting", b"\x00"))["category"]
        node.generatetoaddress(1, miner)
        self.sync_all()
        assert_equal(self.balances(node, category), {"amount": "0", "nfts": 1})

        self.log.info("The SDK's codec agrees with the node's parser")
        coin = node.listtokens()["outputs"][0]
        script_pub_key = node.gettxout(coin["txid"], coin["vout"])["scriptPubKey"]["hex"]
        parsed, locking = TK.parse_prefix(bytes.fromhex(script_pub_key))
        assert_equal(parsed.to_json(), coin["tokenData"])
        assert_equal(TK.encode(parsed, locking).hex(), script_pub_key)

        self.log.info("Minting supply from the minting NFT, which returns to the wallet")
        TK.mint(rpc, category, alice, 1_000_000)
        node.generatetoaddress(1, miner)
        assert_equal(self.balances(node, category), {"amount": "1000000", "nfts": 1})
        TK.mint(rpc, category, bob, 500_000)
        node.generatetoaddress(1, miner)
        self.sync_all()
        assert_equal(self.balances(node, category), {"amount": "1000000", "nfts": 1})
        assert_equal(self.balances(other, category), {"amount": "500000", "nfts": 0})

        self.log.info("Minting an NFT, then distributing fungibles and the NFT")
        TK.mint(rpc, category, alice, 0, TK.NFT("none", b"\xc0\xff\xee"))
        node.generatetoaddress(1, miner)
        txid = TK.distribute(rpc, category, [(bob, 700_000), (carol, 200_000), (nft_holder, 0, "c0ffee")])[0]
        paid = self.token_outputs_of(txid)
        node.generatetoaddress(1, miner)
        self.sync_all()
        assert_equal(paid[bob]["amount"], "700000")
        assert_equal(paid[carol]["amount"], "200000")
        assert_equal(paid[nft_holder]["nft"], {"capability": "none", "commitment": "c0ffee"})
        assert_equal(self.balances(node, category), {"amount": "100000", "nfts": 1})
        assert_equal(self.balances(other, category), {"amount": "1400000", "nfts": 1})

        self.log.info("A distribution larger than one batch is several transactions")
        dave, erin, frank = other.getnewaddress(), other.getnewaddress(), other.getnewaddress()
        txids = TK.distribute(rpc, category, [(dave, 60_000), (erin, 30_000), (frank, 10_000)], batch_size=2)
        assert_equal(len(txids), 2)
        assert_equal(self.token_outputs_of(txids[0])[dave]["amount"], "60000")
        assert_equal(self.token_outputs_of(txids[1])[frank]["amount"], "10000")
        node.generatetoaddress(1, miner)
        self.sync_all()
        assert_equal(self.balances(node, category), {"amount": "0", "nfts": 1})
        assert_equal(self.balances(other, category), {"amount": "1500000", "nfts": 1})

        self.log.info("Refusals: more than the balance, a missing NFT, no minting NFT")
        self.assert_fails(RuntimeError, "insufficient", TK.distribute, rpc, category, [(alice, 1)])
        self.assert_fails(RuntimeError, "no NFT", TK.distribute, rpc, category, [(alice, 0, "deadbeef")])
        node.sendtoken(other.getnewaddress(), category, 0, "00")
        node.generatetoaddress(1, miner)
        self.assert_fails(RuntimeError, "no minting NFT", TK.mint, rpc, category, alice, 1)

        self.log.info("The CLI runs the same launch")
        out = self.cli("genesis", "--address", alice, "--nft-capability", "minting", "--nft-commitment", "01")
        category2 = json.loads(out)["category"]
        node.generatetoaddress(1, miner)
        self.cli("mint", "--category", category2, "--address", alice, "--amount", "12345")
        node.generatetoaddress(1, miner)
        txid2 = self.cli("distribute", "--category", category2, "--to", "%s:1000" % carol,
                         "--to", "%s:2000" % erin).strip().split()[-1]
        paid = self.token_outputs_of(txid2)
        node.generatetoaddress(1, miner)
        self.sync_all()
        assert_equal(paid[carol]["amount"], "1000")
        assert_equal(paid[erin]["amount"], "2000")
        info = json.loads(self.cli("info", "--category", category2))
        assert_equal(info["balances"][category2], {"amount": "9345", "nfts": 1})
        assert_equal({o["tokenData"]["category"] for o in info["outputs"]}, {category2})
        assert_equal(self.balances(other, category2), {"amount": "3000", "nfts": 0})


if __name__ == '__main__':
    TokenLaunchTest().main()
