#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The dispute game, end to end (doc/autoresearch.md).

A settlement is not final once written: it can be disputed inside its window,
and the dispute is decided by a committee re-sampled without the first one. This
test drives the whole game on chain:

1. eight evaluators register with bonds, all vested;
2. a round commits, the reveal window passes, and two are drawn to settle it -
   one signs, the other is slashed for staying silent;
3. the settlement is disputed, with a bond of its own;
4. the re-sampled committee (six, none of the first two) attests to a different
   result with the two-thirds threshold, and the round is overturned;
5. the first committee's signer is slashed, the round's result is the new one,
   and the disputer's bond survives.

The committee draw is reproduced here by the SDK's sampler, which the C++ unit
test pins against the node's: if the two disagreed, the test would sign for a
committee the node did not draw, and the settlement would be refused.
"""

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.round import Attestation, RoundCommit, sample_committee  # noqa: E402

from hashlib import sha256  # noqa: E402

from test_framework.blake3 import blake3  # noqa: E402
from test_framework.key import ECKey, sign_schnorr  # noqa: E402
from test_framework.messages import CTransaction, CTxOut, FromHex, ToHex  # noqa: E402
from test_framework.script import CScript, OP_0, OP_RETURN  # noqa: E402
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal  # noqa: E402

BOND = 1 * 100000000
REVEAL_WINDOW = 100
EVALUATORS = 8
COMMITTEE = 2
RESAMPLE = COMMITTEE * 3
RESOLVED_THRESHOLD = RESAMPLE * 2 // 3

FIRST_RESULT = bytes(range(32))
SECOND_RESULT = bytes(range(32, 64))
HELDOUT = bytes(range(64, 96))


class ResearchDisputeTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [["-powv3vesting=2", "-powv3committee=%d" % COMMITTEE, "-powv3threshold=1"]]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    @staticmethod
    def bond_script():
        return CScript([OP_0, sha256(b"\x51").digest()])

    def register(self, node, key, owner, bond_script):
        """Register an evaluator; returns its bond's outpoint as (txid, vout)."""
        tx = CTransaction()
        tx.vout = [CTxOut(0, CScript([OP_RETURN])), CTxOut(BOND, bond_script)]
        funded = node.fundrawtransaction(ToHex(tx))
        raw = FromHex(CTransaction(), funded["hex"])
        bond_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == BOND and o.scriptPubKey == bond_script)
        marker_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == 0 and o.scriptPubKey == CScript([OP_RETURN]))
        from aperture_sdk.round import evaluator_registration_script
        raw.vout[marker_vout].scriptPubKey = CScript(evaluator_registration_script(
            key.get_pubkey().get_bytes()[1:], 5, bond_vout, owner))
        txid = node.sendrawtransaction(node.signrawtransactionwithwallet(ToHex(raw))["hex"])
        node.lockunspent(False, [{"txid": txid, "vout": bond_vout}])
        return txid, bond_vout

    def send_marker(self, node, outputs):
        tx = CTransaction()
        tx.vout = outputs
        funded = node.fundrawtransaction(ToHex(tx))
        signed = node.signrawtransactionwithwallet(funded["hex"])
        return node.sendrawtransaction(signed["hex"])

    def run_test(self):
        node = self.nodes[0]
        addr = node.getnewaddress()
        owner = CScript(bytes.fromhex(node.getaddressinfo(addr)["scriptPubKey"]))
        node.generatetoaddress(110, addr)

        self.log.info("Eight evaluators register")
        keys = []
        bond_script = self.bond_script()
        for _ in range(EVALUATORS):
            key = ECKey()
            key.generate()
            keys.append(key)
            self.register(node, key, owner, bond_script)
        node.generatetoaddress(1, addr)
        by_xonly = {k.get_pubkey().get_bytes()[1:]: k for k in keys}
        state = node.getresearchstate()
        assert_equal(len(state["evaluators"]), EVALUATORS)
        # The registry's order is the order the sampler sees.
        order = [bytes.fromhex(e["key"]) for e in state["evaluators"]]
        bonds = [e["value"] for e in state["evaluators"]]

        self.log.info("A round commits, and the reveal window passes")
        commitment = bytes(range(32))
        self.send_marker(node, [CTxOut(0, CScript(RoundCommit(7, commitment).marker_script()))])
        node.generatetoaddress(1, addr)
        commit_height = node.getblockcount()
        node.generatetoaddress(REVEAL_WINDOW + 6, addr)

        self.log.info("The settlement: two drawn, one signs")
        # The seed is the chain's, not the submitter's: the hash of the block
        # six after the reveal deadline (doc/research-market.md). The node
        # refuses a settlement whose seed is anything else.
        seed = bytes.fromhex(node.getblockhash(commit_height + REVEAL_WINDOW + 6))[::-1]
        drawn = sample_committee(seed, bonds, COMMITTEE)
        payout = CScript(bytes.fromhex(node.getaddressinfo(node.getnewaddress())["scriptPubKey"]))
        att = Attestation(7, FIRST_RESULT, -100, HELDOUT, seed=seed, submitter_hash=blake3(payout),
                          committee_hash=blake3(payout))
        sig = sign_schnorr(by_xonly[order[drawn[0]]].get_bytes(), blake3(att.encode()))
        self.send_marker(node, [CTxOut(0, CScript(self.settlement_script(0, att, [sig], payout, payout)))])
        node.generatetoaddress(1, addr)
        state = node.getresearchstate()
        assert_equal(state["rounds"][0]["result"], FIRST_RESULT[::-1].hex())
        # The other drawn member stayed silent and is slashed out.
        assert_equal(len(state["evaluators"]), EVALUATORS - 1)
        self.log.info("The settlement is disputed")

        # A dispute needs a bond of its own, and the marker names it.
        dispute = CTransaction()
        dispute.vout = [CTxOut(0, CScript([OP_RETURN])), CTxOut(BOND, bond_script)]
        funded = node.fundrawtransaction(ToHex(dispute))
        raw = FromHex(CTransaction(), funded["hex"])
        dispute_bond_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == BOND and o.scriptPubKey == bond_script)
        marker_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == 0 and o.scriptPubKey == CScript([OP_RETURN]))
        from aperture_sdk.round import make_dispute_script
        raw.vout[marker_vout].scriptPubKey = CScript(make_dispute_script(7, dispute_bond_vout))
        dispute_txid = node.sendrawtransaction(node.signrawtransactionwithwallet(ToHex(raw))["hex"])
        node.lockunspent(False, [{"txid": dispute_txid, "vout": dispute_bond_vout}])
        node.generatetoaddress(1, addr)
        dispute_height = node.getblockcount()

        self.log.info("The re-sampled committee overturns it")
        # The re-sample's seed is the dispute block's hash, and its weight
        # excludes the first committee.
        seed = bytes.fromhex(node.getblockhash(dispute_height))[::-1]
        state = node.getresearchstate()
        order2 = [bytes.fromhex(e["key"]) for e in state["evaluators"]]
        bonds2 = [e["value"] for e in state["evaluators"]]
        excluded = set(order[i] for i in drawn)
        weights = [0 if k in excluded else b for k, b in zip(order2, bonds2)]
        resampled = sample_committee(seed, weights, RESAMPLE)
        assert_equal(len(resampled), RESAMPLE)
        self.log.info("the re-sampled committee: %d of %d, needs %d" % (len(resampled), RESAMPLE, RESOLVED_THRESHOLD))

        resolution_att = Attestation(7, SECOND_RESULT, -90, HELDOUT)
        res_sigs = [sign_schnorr(by_xonly[order2[i]].get_bytes(), blake3(resolution_att.encode()))
                    for i in resampled[:RESOLVED_THRESHOLD]]
        from aperture_sdk.round import make_resolution_script
        self.send_marker(node, [CTxOut(0, CScript(make_resolution_script(7, resolution_att, res_sigs)))])
        node.generatetoaddress(1, addr)

        self.log.info("The round is overturned, the wrong signer is slashed, the disputer keeps its bond")
        state = node.getresearchstate()
        assert_equal(state["rounds"][0]["result"], SECOND_RESULT[::-1].hex())
        remaining = {bytes.fromhex(e["key"]) for e in state["evaluators"]}
        assert order[drawn[0]] not in remaining
        assert node.gettxout(dispute_txid, dispute_bond_vout) is not None

    @staticmethod
    def settlement_script(family, att, sigs, submitter=b"", committee=b""):
        from aperture_sdk.round import settlement_script
        return settlement_script(family, att, sigs, submitter, committee)


if __name__ == '__main__':
    ResearchDisputeTest().main()
