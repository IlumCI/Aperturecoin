#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The swap command line, against a node (contrib/aperture-sdk/aperture_swap.py).

A swap is two HTLCs bound to one secret. This drives the ApertureCoin half the
way a participant would - the initiator writes the offer, the other side
accepts it, the initiator adopts it - then locks the HTLC and takes it by each
of its two paths:

- the token side claims with the secret, before the timeout;
- the SCIENCE side refunds after it, and the CLI refuses before.

The offer's margin rule (the side that locks second has the shorter timeout)
is checked on both sides, and a bad offer is refused.
"""

import json
import os
import subprocess
import sys
from decimal import Decimal

from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal, get_auth_cookie, rpc_port

CLI = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk", "aperture_swap.py")


class SwapCLITest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-fallbackfee=0.0001"]]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def cli(self, *argv):
        node = self.nodes[0]
        user, password = get_auth_cookie(node.datadir, "regtest")
        out = subprocess.run([sys.executable, CLI, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                              "--user", user, "--password", password] + list(argv),
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("the swap CLI failed (%s):\n%s\n%s" % (" ".join(argv), out.stdout, out.stderr))
        return out.stdout

    def cli_fails(self, *argv, match=None):
        node = self.nodes[0]
        user, password = get_auth_cookie(node.datadir, "regtest")
        out = subprocess.run([sys.executable, CLI, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                              "--user", user, "--password", password] + list(argv),
                             capture_output=True, text=True)
        if out.returncode == 0:
            raise AssertionError("the swap CLI succeeded (%s):\n%s" % (" ".join(argv), out.stdout))
        if match is not None and match not in out.stderr:
            raise AssertionError("%r is not in the failure of %s:\n%s" % (match, " ".join(argv), out.stderr))

    def path(self, name):
        return os.path.join(self.options.tmpdir, name)

    def write_offer(self, name, offer):
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(offer, f)
        return self.path(name)

    def run_test(self):
        node = self.nodes[0]
        address = node.getnewaddress()
        node.generatetoaddress(110, address)
        alice, bob = self.path("alice.json"), self.path("bob.json")

        self.log.info("The initiator writes the offer, the other side accepts it, the initiator adopts it")
        draft = json.loads(self.cli(
            "init", "--role", "science", "--file", alice, "--amount", "1",
            "--token", "11" * 20, "--evm-address", "aa" * 20, "--receiver", "dd" * 20,
            "--token-amount", "1000",
            "--science-timeout-blocks", "720", "--evm-timeout-secs", "21600"))
        assert_equal(draft["offer"]["science_key"] is not None, True)
        assert_equal(draft["offer"]["claim_key"], None)
        assert_equal(draft["offer"]["science_is_initiator"], True)
        assert_equal(draft["signatures"], {})
        offer_path = self.write_offer("draft.json", draft)
        accepted = json.loads(self.cli("accept", "--role", "token", "--offer", offer_path, "--file", bob))
        assert_equal(accepted["offer"]["claim_key"] is not None, True)
        assert_equal(accepted["offer"]["science_key"], draft["offer"]["science_key"])
        assert_equal(len(accepted["signatures"]), 1)
        # One signature is not a swap: the lock and the spends need both.
        self.cli_fails("claim", "--file", bob, "--to", node.getnewaddress(), "--secret", "00" * 32,
                       match="not signed by both sides")
        accepted_path = self.write_offer("accepted.json", accepted)

        self.log.info("A tampered offer is refused")
        tampered = {"offer": dict(accepted["offer"]), "signatures": accepted["signatures"]}
        tampered["offer"]["science_amount"] += 1
        self.cli_fails("adopt", "--offer", self.write_offer("tampered.json", tampered), "--file", alice,
                       match="changed science_amount")
        bad_sig = {"offer": accepted["offer"], "signatures": {k: "00" * 64 for k in accepted["signatures"]}}
        self.cli_fails("adopt", "--offer", self.write_offer("bad-sig.json", bad_sig), "--file", alice,
                       match="does not verify")

        final = json.loads(self.cli("adopt", "--offer", accepted_path, "--file", alice))
        assert_equal(len(final["signatures"]), 2)
        final_path = self.write_offer("final.json", final)
        self.cli("finalize", "--offer", final_path, "--file", bob)
        assert_equal(json.load(open(alice))["offer"], accepted["offer"])

        self.log.info("The SCIENCE side locks the HTLC, and the token side claims it with the secret")
        self.cli("lock", "--file", alice)
        node.generatetoaddress(1, address)
        status = json.loads(self.cli("status", "--file", alice))
        assert_equal(status["htlc"]["funded"], True)
        assert_equal(status["htlc"]["refundable"], False)
        assert_equal(status["margin"], None)
        alice_file = json.load(open(alice))
        secret = alice_file["secret"]
        outpoint = "%s:%d" % (alice_file["htlc"]["txid"], alice_file["htlc"]["vout"])
        destination = node.getnewaddress()
        self.cli_fails("claim", "--file", alice, "--to", destination, match="only the token side")
        self.cli_fails("claim", "--file", bob, "--to", destination, "--secret", "00" * 32,
                       match="does not match the offer")
        self.cli("claim", "--file", bob, "--to", destination, "--secret", secret, "--outpoint", outpoint)
        node.generatetoaddress(1, address)
        assert_equal(node.getreceivedbyaddress(destination), Decimal("0.999"))

        self.log.info("A second swap: the SCIENCE side refunds after the timeout")
        alice2, bob2 = self.path("alice2.json"), self.path("bob2.json")
        draft = json.loads(self.cli(
            "init", "--role", "token", "--file", bob2, "--amount", "1",
            "--token", "22" * 20, "--evm-address", "bb" * 20, "--receiver", "ee" * 20,
            "--token-amount", "500",
            "--science-timeout-blocks", "10", "--evm-timeout-secs", "24000"))
        assert_equal(draft["offer"]["science_is_initiator"], False)
        offer_path = self.write_offer("draft2.json", draft)
        accepted = json.loads(self.cli("accept", "--role", "science", "--offer", offer_path, "--file", alice2))
        accepted_path = self.write_offer("accepted2.json", accepted)
        final = json.loads(self.cli("adopt", "--offer", accepted_path, "--file", bob2))
        self.cli("finalize", "--offer", self.write_offer("final2.json", final), "--file", alice2)
        self.cli("lock", "--file", alice2)
        node.generatetoaddress(1, address)
        destination2 = node.getnewaddress()
        self.cli_fails("refund", "--file", alice2, "--to", destination2, match="the timeout is at height")
        node.generatetoaddress(10, address)
        self.cli("refund", "--file", alice2, "--to", destination2)
        node.generatetoaddress(1, address)
        assert_equal(node.getreceivedbyaddress(destination2), Decimal("0.999"))

        self.log.info("The swap file can be encrypted with a passphrase")
        passphrase = self.path("passphrase.txt")
        with open(passphrase, "w", encoding="utf-8") as f:
            f.write("correct horse battery staple\n")
        wrong = self.path("wrong.txt")
        with open(wrong, "w", encoding="utf-8") as f:
            f.write("not it\n")
        self.cli("encrypt", "--file", alice, "--passphrase-file", passphrase)
        assert_equal("keystore" in json.load(open(alice)), True)
        assert_equal("key" in json.load(open(alice)), False)
        self.cli_fails("status", "--file", alice, match="is encrypted")
        self.cli_fails("status", "--file", alice, "--passphrase-file", wrong, match="passphrase is wrong")
        status = json.loads(self.cli("status", "--file", alice, "--passphrase-file", passphrase))
        assert_equal(status["role"], "science")
        self.cli("decrypt", "--file", alice, "--passphrase-file", passphrase)
        assert_equal("keystore" in json.load(open(alice)), False)

        self.log.info("An offer whose timeouts break the margin rule is refused")
        draft = json.loads(self.cli(
            "init", "--role", "science", "--file", self.path("bad.json"),
            "--amount", "1", "--token", "33" * 20, "--evm-address", "cc" * 20, "--receiver", "ff" * 20,
            "--token-amount", "1",
            "--science-timeout-blocks", "10", "--evm-timeout-secs", "21600"))
        offer_path = self.write_offer("bad-draft.json", draft)
        self.cli_fails("accept", "--role", "token", "--offer", offer_path, "--file", self.path("bad2.json"),
                       match="not safe to lock against")


if __name__ == '__main__':
    SwapCLITest().main()
