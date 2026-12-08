#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A hash time-locked contract on chain (contrib/aperture-sdk/aperture_sdk/htlc.py).

The settlement half of a GLaDOS <-> SCIENCE swap is an HTLC on each chain,
bound to the same secret: the recipient claims by revealing the preimage, the
sender refunds after a timeout, and neither can do the other's move. This
test proves the ApertureCoin side actually enforces both branches:

- the recipient claims with the preimage, before the timeout;
- a wrong preimage cannot claim;
- the sender cannot refund before the timeout (CLTV), and can after it.
"""

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.htlc import (  # noqa: E402
    claim_witness, htlc_script, parse_htlc, refund_witness, sha256,
)

from test_framework.key import ECKey, sign_schnorr  # noqa: E402
from test_framework.messages import (  # noqa: E402
    CTransaction, CTxIn, CTxInWitness, CTxOut, COutPoint, FromHex, ToHex,
)
from test_framework.script import (  # noqa: E402
    CScript, LEAF_VERSION_TAPSCRIPT, SIGHASH_DEFAULT, TaprootSignatureHash, taproot_construct,
)
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal, assert_raises_rpc_error  # noqa: E402

#: A "nothing up my sleeve" internal key: BIP341's H, whose discrete log is unknown,
#: so the only spend paths are the script's.
NUMS = bytes.fromhex("50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0")

HTLC_VALUE = 1 * 100000000
FEE = 100_000


class HTLCTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def destination(self, node):
        return CScript(bytes.fromhex(node.getaddressinfo(node.getnewaddress())["scriptPubKey"]))

    def fund_htlc(self, node, script, value):
        """Send `value` to the HTLC's script and return (outpoint, spent output)."""
        tx = CTransaction()
        tx.vout = [CTxOut(value, script)]
        funded = node.fundrawtransaction(ToHex(tx))
        raw = FromHex(CTransaction(), funded["hex"])
        vout = next(i for i, o in enumerate(raw.vout) if o.scriptPubKey == script)
        signed = node.signrawtransactionwithwallet(funded["hex"])
        txid = node.sendrawtransaction(signed["hex"])
        node.generatetoaddress(1, node.getnewaddress())
        return COutPoint(int(txid, 16), vout), CTxOut(value, script)

    def spend(self, node, outpoint, spent, script, control, signer, witness_fn, locktime=None):
        """Spend the HTLC output, and return the signed transaction's hex.

        No wallet input is needed: the HTLC's value pays the output and the
        fee, so the transaction is one input and one output, and only the
        HTLC path signs it.
        """
        tx = CTransaction()
        tx.nLockTime = locktime if locktime is not None else 0
        tx.vin = [CTxIn(outpoint, nSequence=0xfffffffe if locktime else 0xffffffff)]
        tx.vout = [CTxOut(spent.nValue - FEE, self.destination(node))]
        sighash = TaprootSignatureHash(tx, [spent], SIGHASH_DEFAULT, 0,
                                       scriptpath=True, script=script, leaf_ver=LEAF_VERSION_TAPSCRIPT)
        sig = sign_schnorr(signer.get_bytes(), sighash)
        tx.wit.vtxinwit = [CTxInWitness()]
        tx.wit.vtxinwit[0].scriptWitness.stack = witness_fn(sig, script, control)
        return ToHex(tx)

    def run_test(self):
        node = self.nodes[0]
        node.generatetoaddress(110, node.getnewaddress())

        secret = hashlib.sha256(b"aperture htlc secret").digest()
        recipient, sender = ECKey(), ECKey()
        recipient.generate()
        sender.generate()
        rkey = recipient.get_pubkey().get_bytes()[1:]
        skey = sender.get_pubkey().get_bytes()[1:]

        timeout = node.getblockcount() + 10
        script = CScript(htlc_script(sha256(secret), rkey, skey, timeout))
        # One reading: the parser gets the same fields back.
        assert_equal(parse_htlc(script), (sha256(secret), rkey, skey, timeout))
        self.log.info("The HTLC script parses back to its fields")

        tap = taproot_construct(NUMS, [("htlc", script)])
        leaf = tap.leaves["htlc"]
        control = bytes([leaf.version + tap.negflag]) + tap.inner_pubkey + leaf.merklebranch
        outpoint, spent = self.fund_htlc(node, tap.scriptPubKey, HTLC_VALUE)

        self.log.info("A wrong preimage cannot claim")
        claim = lambda sig, sc, cb: claim_witness(sig, b"not the secret", sc, cb)  # noqa: E731
        # Taproot is a soft fork here, so its script failures are reported as
        # non-mandatory (the reduced-flag recheck passes, because an unknown
        # witness version is anyone-can-spend without the taproot rules).
        assert_raises_rpc_error(-26, "non-mandatory-script-verify-flag (Script failed an OP_EQUALVERIFY operation)",
                               node.sendrawtransaction,
                               self.spend(node, outpoint, spent, script, control, recipient, claim))

        self.log.info("The recipient claims with the preimage")
        claim = lambda sig, sc, cb: claim_witness(sig, secret, sc, cb)  # noqa: E731
        node.sendrawtransaction(self.spend(node, outpoint, spent, script, control, recipient, claim))
        node.generatetoaddress(1, node.getnewaddress())

        self.log.info("The sender cannot refund before the timeout, and can after it")
        timeout2 = node.getblockcount() + 5
        script2 = CScript(htlc_script(sha256(secret), rkey, skey, timeout2))
        tap2 = taproot_construct(NUMS, [("htlc", script2)])
        leaf2 = tap2.leaves["htlc"]
        control2 = bytes([leaf2.version + tap2.negflag]) + tap2.inner_pubkey + leaf2.merklebranch
        outpoint2, spent2 = self.fund_htlc(node, tap2.scriptPubKey, HTLC_VALUE)

        refund = lambda sig, sc, cb: refund_witness(sig, sc, cb)  # noqa: E731
        assert_raises_rpc_error(-26, "non-final", node.sendrawtransaction,
                               self.spend(node, outpoint2, spent2, script2, control2, sender, refund,
                                          locktime=timeout2 - 1))

        node.generatetoaddress(timeout2 - node.getblockcount() + 1, node.getnewaddress())
        node.sendrawtransaction(self.spend(node, outpoint2, spent2, script2, control2, sender, refund,
                                           locktime=node.getblockcount()))
        node.generatetoaddress(1, node.getnewaddress())
        self.log.info("The refund is mined")


if __name__ == '__main__':
    HTLCTest().main()
