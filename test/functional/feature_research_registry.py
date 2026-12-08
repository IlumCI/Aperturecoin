#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The research registry, end to end (doc/autoresearch.md).

The registry is the chain's record of registered evaluators and accepted
rounds, and it is a fold over the chain's per-block deltas rather than a
mutable database: a block's delta is keyed by the block's hash, so a reorg
changes which deltas the fold reads and nothing else.

What is checked here:

- an evaluator's registration (`APEV` marker plus its bond) appears in the
  registry, with the bond's outpoint and value;
- a round's settlement (`APSS` marker) appears, and the round's result is
  recorded;
- the bond is spent and the evaluator leaves the registry;
- the registry is rebuilt from the chain after a restart - it is a cache of a
  fold, not state that has to survive;
- the epoch's student is checked against the registry: an epoch that names a
  round is refused unless that round settled to the epoch's weights root
  (the automatic promotion, doc/autoresearch.md).
"""

import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.round import (  # noqa: E402
    Attestation, RoundCommit, evaluator_registration_script, settlement_script,
)

from test_framework.messages import CTransaction, CTxOut, FromHex, ToHex  # noqa: E402
from test_framework.script import CScript, OP_RETURN  # noqa: E402
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal, assert_raises_rpc_error  # noqa: E402

BOND = 1 * 100000000

# The regtest epoch's student (the built-in tiny decoder, seed 1): the round's
# settlement below names it as its result, so the epoch check can succeed.
STUDENT_ROOT = "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6"


class ResearchRegistryTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def send_outputs(self, node, outputs):
        """Fund, sign and send a transaction carrying the given outputs.

        The raw transaction is built here rather than by createrawtransaction,
        because the markers are multi-push scripts and createrawtransaction's
        output keys are addresses or one data push.
        """
        tx = CTransaction()
        tx.vout = outputs
        funded = node.fundrawtransaction(ToHex(tx))
        signed = node.signrawtransactionwithwallet(funded["hex"])
        return node.sendrawtransaction(signed["hex"])

    def run_test(self):
        node = self.nodes[0]
        addr = node.getnewaddress()
        node.generatetoaddress(110, addr)

        self.log.info("An evaluator registers with a bond")
        key = bytes(range(32))
        bond_script = CScript(bytes.fromhex(node.getaddressinfo(addr)["scriptPubKey"]))
        # The bond's output index is not known before funding: the wallet puts
        # the change where it likes. So the marker is patched in after funding,
        # with the bond's real index - the marker names the bond rather than
        # guessing it.
        tx = CTransaction()
        tx.vout = [CTxOut(0, CScript([OP_RETURN])), CTxOut(BOND, bond_script)]
        funded = node.fundrawtransaction(ToHex(tx))
        raw = FromHex(CTransaction(), funded["hex"])
        bond_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == BOND and o.scriptPubKey == bond_script)
        # The change's position is the wallet's choice, so the marker is found
        # by identity: patching index 0 would overwrite the change when the
        # wallet puts it first, leaving two OP_RETURNs.
        marker_vout = next(i for i, o in enumerate(raw.vout)
                           if o.nValue == 0 and o.scriptPubKey == CScript([OP_RETURN]))
        raw.vout[marker_vout].scriptPubKey = CScript(evaluator_registration_script(key, 5, bond_vout))
        signed = node.signrawtransactionwithwallet(ToHex(raw))
        txid = node.sendrawtransaction(signed["hex"])
        node.generatetoaddress(1, addr)
        bond = "%s:%d" % (txid, bond_vout)
        # Keep the bond out of the wallet's coin selection: it is not a coin to
        # spend, it is the evaluator's stake.
        node.lockunspent(False, [{"txid": txid, "vout": bond_vout}])

        state = node.getresearchstate()
        assert_equal(len(state["evaluators"]), 1)
        entry = state["evaluators"][0]
        assert_equal(entry["key"], key.hex())
        assert_equal(entry["classes"], 5)
        assert_equal(entry["bond"], bond)
        assert_equal(entry["value"], BOND)
        assert_equal(entry["height"], node.getblockcount())

        self.log.info("A round commits its plan")
        commitment = bytes(range(32))
        self.send_outputs(node, [CTxOut(0, CScript(RoundCommit(7, commitment).marker_script()))])
        node.generatetoaddress(1, addr)
        record = next(r for r in node.getresearchstate()["rounds"] if r["round"] == 7)
        assert_equal(record["inputs_commitment"], commitment[::-1].hex())
        assert_equal(record["commit_height"], node.getblockcount())
        assert "result" not in record

        self.log.info("A round settles, and its result is recorded")
        att = Attestation(7, bytes.fromhex(STUDENT_ROOT), -123456789, bytes(range(32, 64)))
        self.send_outputs(node, [CTxOut(0, CScript(settlement_script(0, att)))])
        node.generatetoaddress(1, addr)

        # A restart comes back before the node has re-activated its tip, so
        # the chain has to be at the height again before the registry is asked.
        const_tip = node.getblockcount()
        self.restart_node(0)
        self.wait_until(lambda: node.getblockcount() == const_tip)
        state = node.getresearchstate()
        # The RPC prints uint256 values in their display order, which is the
        # reverse of the byte order the attestation encodes.
        record = state["rounds"][0]
        assert_equal(record["round"], 7)
        assert_equal(record["result"], bytes.fromhex(STUDENT_ROOT)[::-1].hex())
        assert_equal(record["inputs_commitment"], commitment[::-1].hex())
        assert_equal(len(state["families"]), 1)
        assert_equal(state["families"][0]["family"], 0)
        settlement = state["families"][0]["settlements"][0]
        assert_equal(settlement["round"], 7)
        assert_equal(settlement["score_q16"], -123456789)
        assert_equal(settlement["heldout"], bytes(range(32, 64))[::-1].hex())

        self.log.info("The bond is spent, and the evaluator leaves the registry")
        raw = node.createrawtransaction([{"txid": txid, "vout": bond_vout}], [{addr: Decimal("0.999")}])
        node.sendrawtransaction(node.signrawtransactionwithwallet(raw)["hex"])
        node.generatetoaddress(1, addr)
        assert_equal(node.getresearchstate()["evaluators"], [])

        self.log.info("The registry is rebuilt from the chain after a restart")
        before = node.getresearchstate()
        const_tip = node.getblockcount()
        self.restart_node(0)
        self.wait_until(lambda: self.nodes[0].getblockcount() == const_tip)
        assert_equal(self.nodes[0].getresearchstate(), before)

        self.log.info("An epoch that names an unsettled round is refused")
        # Activate v3 at 120 naming round 8, which never settled: block 120 cannot
        # be produced, because the epoch's student would be a declaration.
        self.restart_node(0, extra_args=["-powv3height=120", "-powv3roundid=8"])
        node = self.nodes[0]
        node.generatetoaddress(120 - const_tip - 1, addr)
        assert_equal(node.getblockcount(), 119)
        # generatetoaddress stops quietly when a block cannot be made, so the
        # rejection is read from the log and the height.
        with node.assert_debug_log(["bad-powv3-epoch"]):
            node.generatetoaddress(1, addr)
        assert_equal(node.getblockcount(), 119)
        self.stop_node(0)

        self.log.info("An epoch that names the settled round activates")
        self.start_node(0, extra_args=["-powv3height=120", "-powv3roundid=7"])
        node = self.nodes[0]
        self.wait_until(lambda: node.getblockcount() == 119)
        # A fresh payout address: the refused block is marked invalid in the
        # block index, and an identical block would be refused for that reason,
        # not for the epoch's.
        node.generatetoaddress(1, node.getnewaddress())
        assert_equal(node.getblockcount(), 120)
        # From there the proof of work is the training.
        assert_equal(bool(node.getblockheader(node.getbestblockhash())["version"] & 0x100), True)


if __name__ == '__main__':
    ResearchRegistryTest().main()
