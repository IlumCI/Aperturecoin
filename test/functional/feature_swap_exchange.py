#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A complete GLaDOS <-> SCIENCE exchange (doc/swap.md).

Both halves run for real: anvil is a local EVM node carrying a GLaDOS ERC-20
and the swap contract, and the regtest node holds the SCIENCE HTLC. One
secret moves both locks.

The SCIENCE side is the initiator here - it locks first and holds S:

1. init/accept/adopt: the two sides agree the offer;
2. lock: the wallet funds the SCIENCE HTLC;
3. the token side deploys SwapERC20 with the SCIENCE side's EVM address as
   the receiver, approves it, and deposits;
4. the SCIENCE side claims the GLaDOS with S (cast), revealing it;
5. the token side claims the SCIENCE HTLC with the revealed S.

The two assets move opposite ways in the same swap, so this is GLaDOS for
SCIENCE and SCIENCE for GLaDOS at once; each side's balance is checked.

Needs Foundry (anvil, cast, forge) on PATH or in ~/.foundry/bin; skips
without it.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk import swap  # noqa: E402

from test_framework.test_framework import BitcoinTestFramework, SkipTest  # noqa: E402
from test_framework.util import assert_equal, get_auth_cookie, rpc_port  # noqa: E402

FOUNDRY_BIN = os.path.expanduser("~/.foundry/bin")
EVM_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "evm")
CLI = os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk", "aperture_swap.py")
FEE = Decimal("0.001")


def tool(name):
    """A Foundry executable: on PATH, or where foundryup installs it."""
    path = shutil.which(name) or os.path.join(FOUNDRY_BIN, name)
    return path if os.path.exists(path) else None


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class SwapExchangeTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-fallbackfee=0.0001"]]
        self.anvil = None

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()
        if not all(tool(t) for t in ("anvil", "cast", "forge")):
            raise SkipTest("Foundry (anvil, cast, forge) is not installed")

    # --- the EVM side ---

    def cast(self, *argv):
        out = subprocess.run([tool("cast")] + list(argv), capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("cast %s failed:\n%s" % (" ".join(argv), out.stderr))
        return out.stdout

    def send(self, *argv):
        """An EVM transaction from anvil's unlocked first account; returns the receipt."""
        receipt = json.loads(self.cast("send", "--unlocked", "--from", self.evm_account,
                                       "--rpc-url", self.evm_url, "--json", *argv))
        assert_equal(int(receipt["status"], 16), 1)
        return receipt

    def call(self, *argv):
        return int(self.cast("call", "--rpc-url", self.evm_url, *argv).split()[0])

    def deploy(self, bytecode, args=b""):
        return self.send("--create", bytecode + args.hex())["contractAddress"]

    def start_anvil(self):
        port = free_port()
        self.evm_url = "http://127.0.0.1:%d" % port
        self.anvil = subprocess.Popen(
            [tool("anvil"), "--port", str(port), "--silent"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            if self.anvil.poll() is not None:
                raise AssertionError("anvil exited during startup")
            try:
                return json.loads(self.cast("rpc", "eth_accounts", "--rpc-url", self.evm_url))
            except AssertionError:
                time.sleep(0.1)
        raise AssertionError("anvil did not answer")

    def stop_anvil(self):
        if self.anvil is not None:
            self.anvil.terminate()
            self.anvil.wait()
            self.anvil = None

    def artifacts(self):
        out = subprocess.run([tool("forge"), "build", "GLaDOS.sol", "SwapERC20.sol"], cwd=EVM_DIR,
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("forge build failed:\n%s\n%s" % (out.stdout, out.stderr))

        def bytecode(name):
            with open(os.path.join(EVM_DIR, "out", name), encoding="utf-8") as f:
                return json.load(f)["bytecode"]["object"]
        return bytecode("GLaDOS.sol/GLaDOS.json"), bytecode("SwapERC20.sol/SwapERC20.json")

    # --- the SCIENCE side ---

    def cli(self, *argv):
        node = self.nodes[0]
        user, password = get_auth_cookie(node.datadir, "regtest")
        out = subprocess.run([sys.executable, CLI, "--url", "http://127.0.0.1:%d" % rpc_port(0),
                              "--user", user, "--password", password] + list(argv),
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise AssertionError("the swap CLI failed (%s):\n%s\n%s" % (" ".join(argv), out.stdout, out.stderr))
        return out.stdout

    def path(self, name):
        return os.path.join(self.options.tmpdir, name)

    def write_offer(self, name, offer):
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(offer, f)
        return self.path(name)

    def run_test(self):
        glados_code, swap_code = self.artifacts()
        node = self.nodes[0]
        address = node.getnewaddress()
        node.generatetoaddress(110, address)
        alice, bob = self.path("alice.json"), self.path("bob.json")
        try:
            accounts = self.start_anvil()
            self.evm_account, receiver = accounts[0], accounts[1]
            glados = self.deploy(glados_code)

            self.log.info("The two sides agree the offer (the SCIENCE side is the initiator)")
            draft = json.loads(self.cli(
                "init", "--role", "science", "--file", alice, "--amount", "1",
                "--token", glados[2:], "--evm-address", self.evm_account[2:], "--token-amount", "500",
                "--science-timeout-blocks", "720", "--evm-timeout-secs", "21600"))
            offer_path = self.write_offer("draft.json", draft)
            accepted = json.loads(self.cli("accept", "--role", "token", "--offer", offer_path, "--file", bob))
            accepted_path = self.write_offer("accepted.json", accepted)
            final = json.loads(self.cli("adopt", "--offer", accepted_path, "--file", alice))
            final_path = self.write_offer("final.json", final)
            self.cli("finalize", "--offer", final_path, "--file", bob)
            offer = swap.Offer.from_dict(accepted["offer"])

            self.log.info("The SCIENCE side locks the HTLC")
            self.cli("lock", "--file", alice)
            node.generatetoaddress(1, address)
            secret = bytes.fromhex(json.load(open(alice))["secret"])
            assert_equal(swap.sha256(secret), offer.secret_hash)

            self.log.info("The token side deploys the swap, approves it, and deposits")
            self.send(glados, "mint(address,uint256)", self.evm_account, "1000000")
            swap_address = self.deploy(swap_code, swap.evm_constructor_args(
                offer, offer.token_amount, bytes.fromhex(receiver[2:])))
            self.send(glados, "approve(address,uint256)", swap_address, str(offer.token_amount))
            self.send(swap_address, "--data", "0x01")
            assert_equal(self.call(glados, "balanceOf(address)(uint256)", swap_address), offer.token_amount)

            self.log.info("The SCIENCE side claims the GLaDOS with the secret, revealing it")
            self.send(swap_address, "--data", "0x" + swap.evm_claim_data(secret).hex())
            assert_equal(self.call(glados, "balanceOf(address)(uint256)", receiver), offer.token_amount)
            assert_equal(self.call(glados, "balanceOf(address)(uint256)", swap_address), 0)

            self.log.info("The token side claims the SCIENCE HTLC with the revealed secret")
            htlc_out = json.load(open(alice))["htlc"]
            destination = node.getnewaddress()
            self.cli("claim", "--file", bob, "--to", destination, "--secret", secret.hex(),
                     "--outpoint", "%s:%d" % (htlc_out["txid"], htlc_out["vout"]))
            node.generatetoaddress(1, address)
            assert_equal(node.getreceivedbyaddress(destination), Decimal("1") - FEE)
        finally:
            self.stop_anvil()


if __name__ == '__main__':
    SwapExchangeTest().main()
