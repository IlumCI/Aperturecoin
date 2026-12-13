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
- a round commits its plan (`APSC`), and the record keeps it with its height;
- a settlement (`APSS`) is accepted only when the committee drawn from the
  registry at the reveal deadline signed it - the positive case, with a real
  BIP340 signature - and its result is recorded;
- the bond is spent and the evaluator leaves the registry;
- the registry is rebuilt from the chain after a restart;
- the epoch's student is checked against the registry: an epoch that names a
  round is refused unless that round settled to the epoch's weights root.

The regtest parameters are small on purpose: one evaluator, a committee of
one, a threshold of one and a two-block vesting, so the whole rule runs in a
few blocks.
"""

import hashlib
import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.round import (  # noqa: E402
    Attestation, RoundCommit, evaluator_registration_script, settlement_script, slash_script,
)

from hashlib import sha256  # noqa: E402

from test_framework.blake3 import blake3  # noqa: E402
from test_framework.key import ECKey, sign_schnorr  # noqa: E402
from test_framework.messages import (  # noqa: E402
    CTransaction, CTxIn, CTxInWitness, CTxOut, COutPoint, FromHex, ToHex,
)
from test_framework.script import CScript, OP_0, OP_RETURN  # noqa: E402
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal  # noqa: E402

BOND = 1 * 100000000

#: The regtest epoch's student (the built-in tiny decoder, seed 1): the round's
#: settlement names it as its result, so the epoch check can succeed.
STUDENT_ROOT = "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6"

#: The node's REVEAL_WINDOW (src/research/settlement.h).
REVEAL_WINDOW = 100

#: Two conflicting attestations of round 7, both signed by the key of
#: secret bytes 1 repeated 32 times (the Python reference makes them; the C++
#: unit test verifies them).
SIG_A = "74521270ee5d288bda6dd55fd3ebbbe86d02b0a1254c6c427a2d508cf8c93f34d3525bd165516d58f781c5c299850a08e9a1313d34b01df42887e9906972cc9b"
SIG_B = "f95746454e7f03e4ff7518367a2a15ca18bffb0b17b8979b176b000f4ad5f86ce787c262760111ca9042aafc84b27772096e8795784722916de1dd302eebc4df"


class ResearchRegistryTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        # The bond vests in two blocks: the vesting period is a chain
        # parameter, and the real one is 4,032 blocks.
        self.extra_args = [["-powv3vesting=2", "-powv3committee=2", "-powv3threshold=1", "-researchbps=1000"]]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    @staticmethod
    def bond_script():
        """P2WSH over OP_TRUE: the bond's script, which defers to consensus."""
        return CScript([OP_0, sha256(b"\x51").digest()])

    def spend_bond(self, node, txid, bond_vout, outputs):
        """Spend a bond with its OP_TRUE witness and the given outputs."""
        tx = CTransaction()
        tx.vin = [CTxIn(COutPoint(int(txid, 16), bond_vout))]
        tx.vout = outputs
        tx.wit.vtxinwit = [CTxInWitness()]
        tx.wit.vtxinwit[0].scriptWitness.stack = [b"\x51"]
        return node.sendrawtransaction(ToHex(tx))

    def register(self, node, key, bond_script, owner):
        """Register an evaluator: the marker, its bond, and a lock on the bond.

        Returns (txid, bond vout, the bond's outpoint string).
        """
        tx = CTransaction()
        tx.vout = [CTxOut(0, CScript([OP_RETURN])), CTxOut(BOND, bond_script)]
        funded = node.fundrawtransaction(ToHex(tx))
        raw = FromHex(CTransaction(), funded["hex"])
        # The bond's output index is not known before funding (the wallet puts
        # the change where it likes), so the marker is patched in afterwards
        # with the bond's real index: it names the bond rather than guessing.
        bond_vout = next(i for i, o in enumerate(raw.vout) if o.nValue == BOND and o.scriptPubKey == bond_script)
        marker_vout = next(i for i, o in enumerate(raw.vout)
                           if o.nValue == 0 and o.scriptPubKey == CScript([OP_RETURN]))
        raw.vout[marker_vout].scriptPubKey = CScript(evaluator_registration_script(
            key.get_pubkey().get_bytes()[1:], 5, bond_vout, owner))
        signed = node.signrawtransactionwithwallet(ToHex(raw))
        txid = node.sendrawtransaction(signed["hex"])
        # Keep the bond out of the wallet's coin selection: it is not a coin
        # to spend, it is the evaluator's stake.
        node.lockunspent(False, [{"txid": txid, "vout": bond_vout}])
        return txid, bond_vout, "%s:%d" % (txid, bond_vout)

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

        self.log.info("Two evaluators register with a bond")
        key, second = ECKey(), ECKey()
        key.generate()
        second.generate()
        xonly = key.get_pubkey().get_bytes()[1:]
        bond_script = self.bond_script()
        owner = CScript(bytes.fromhex(node.getaddressinfo(addr)["scriptPubKey"]))
        txid, bond_vout, bond = self.register(node, key, bond_script, owner)
        self.register(node, second, bond_script, owner)
        node.generatetoaddress(1, addr)

        state = node.getresearchstate()
        assert_equal(len(state["evaluators"]), 2)
        entry = next(e for e in state["evaluators"] if e["key"] == xonly.hex())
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

        self.log.info("The reveal deadline passes")
        node.generatetoaddress(REVEAL_WINDOW, addr)
        # The seed block: six after the reveal deadline. The committee's seed
        # is the chain's, not the submitter's (doc/research-market.md), and
        # the node refuses a settlement that names another.
        node.generatetoaddress(6, addr)
        seed7 = bytes.fromhex(node.getblockhash(node.getblockcount()))[::-1]

        self.log.info("A round settles, signed by the committee the registry gives")
        committee_script = CScript(bytes.fromhex(node.getaddressinfo(node.getnewaddress())["scriptPubKey"]))
        att = Attestation(7, bytes.fromhex(STUDENT_ROOT), -123456789, bytes(range(32, 64)), seed=seed7,
                          submitter_hash=blake3(owner), committee_hash=blake3(committee_script))
        sig = sign_schnorr(key.get_bytes(), blake3(att.encode()))
        self.send_outputs(node, [CTxOut(0, CScript(settlement_script(0, att, [sig], owner, committee_script)))])
        node.generatetoaddress(1, addr)

        const_tip = node.getblockcount()
        self.restart_node(0)
        self.wait_until(lambda: node.getblockcount() == const_tip)
        state = node.getresearchstate()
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

        self.log.info("The member that stayed silent is slashed out of the registry")
        # Two were drawn, one signed: the silent member's bond is out for
        # good, and the signer stays.
        state = node.getresearchstate()
        assert_equal([e["key"] for e in state["evaluators"]], [xonly.hex()])

        self.log.info("A second round improves the record, and the coinbase pays it")
        self.send_outputs(node, [CTxOut(0, CScript(RoundCommit(8, commitment).marker_script()))])
        node.generatetoaddress(REVEAL_WINDOW + 1, addr)
        node.generatetoaddress(6, addr)
        seed8 = bytes.fromhex(node.getblockhash(node.getblockcount()))[::-1]
        att2 = Attestation(8, bytes.fromhex(STUDENT_ROOT), -200000000, bytes(range(32, 64)), seed=seed8,
                           submitter_hash=blake3(owner), committee_hash=blake3(committee_script))
        sig2 = sign_schnorr(key.get_bytes(), blake3(att2.encode()))
        self.send_outputs(node, [CTxOut(0, CScript(settlement_script(0, att2, [sig2], owner, committee_script)))])
        height = node.getblockcount() + 1
        node.generatetoaddress(1, addr)

        # The pool's budget and this round's reward, computed independently
        # of the node's closed form: the accrual is 10% of each block's
        # subsidy, summed era by era (regtest halves every 150 blocks), and
        # the budget is min(20% of the balance, twice the previous epoch's
        # accrual).
        COIN = 100000000
        HALVING = 150

        def accrued(h):
            total, frm = 0, 1
            while frm <= h:
                era = frm // HALVING
                end = min(h, (era + 1) * HALVING - 1)
                total += ((50 * COIN) >> era) * 1000 // 10000 * (end - frm + 1)
                frm = end + 1
            return total

        budget = min(accrued(height) * 2000 // 10000, 2 * (accrued(height) - accrued(max(0, height - 2016))))
        improvement = (att.score_q16 - att2.score_q16) * 65536 // abs(att.score_q16)
        reward = min(budget, budget * improvement // 65536)
        committee_share = reward * 1000 // 10000
        submitter_share = reward - committee_share
        coinbase = node.getrawtransaction(node.getblock(node.getbestblockhash())["tx"][0], True,
                                          node.getbestblockhash())
        paid = {}
        for out in coinbase["vout"]:
            paid[out["scriptPubKey"]["hex"]] = paid.get(out["scriptPubKey"]["hex"], 0) + int(out["value"] * COIN)
        # The payout is exactly the rule's, and it did not come out of the
        # miner: the owner's script is also the miner's, so its total is the
        # payout plus the miner's own coinbase output.
        assert_equal(paid.get(committee_script.hex()), committee_share)
        miner_part = int(coinbase["vout"][0]["value"] * COIN)
        assert miner_part > 0
        assert_equal(paid.get(owner.hex()), submitter_share + miner_part)

        self.log.info("The bond is unbonded, and the evaluator leaves the registry")
        self.spend_bond(node, txid, bond_vout, [CTxOut(BOND - 1000, owner)])
        node.generatetoaddress(1, addr)
        assert_equal(node.getresearchstate()["evaluators"], [])

        self.log.info("A bond is slashed by proven equivocation")
        # The third evaluator's key is the one the evidence's signatures are
        # from: the secret key is bytes 1 repeated 32 times.
        equivocator = ECKey()
        equivocator.set(bytes([1]) * 32, True)
        slash_txid, slash_vout, _ = self.register(node, equivocator, bond_script, owner)
        node.generatetoaddress(1, addr)
        att_a = Attestation(7, bytes(range(32)), -123456789, bytes(range(32, 64)))
        att_b = Attestation(7, bytes(range(32)), -123456788, bytes(range(32, 64)))
        sig_a = bytes.fromhex(SIG_A)
        sig_b = bytes.fromhex(SIG_B)
        # The evidence marker carries half the bond as its value: an OP_RETURN
        # output's coins are burned. The rest is the slasher's bounty.
        self.spend_bond(node, slash_txid, slash_vout, [
            CTxOut(BOND // 2, CScript(slash_script(att_a, sig_a, att_b, sig_b))),
            CTxOut(BOND // 2 - 1000, owner),
        ])
        node.generatetoaddress(1, addr)
        state = node.getresearchstate()
        assert_equal([e["key"] for e in state["evaluators"]], [])

        self.log.info("The registry is rebuilt from the chain after a restart")
        before = node.getresearchstate()
        const_tip = node.getblockcount()
        self.restart_node(0)
        self.wait_until(lambda: self.nodes[0].getblockcount() == const_tip)
        assert_equal(self.nodes[0].getresearchstate(), before)

        self.log.info("An epoch that names an unsettled round is refused")
        activation = const_tip + 10
        self.restart_node(0, extra_args=["-powv3height=%d" % activation, "-powv3roundid=9"])
        node = self.nodes[0]
        node.generatetoaddress(activation - node.getblockcount() - 1, addr)
        # generatetoaddress stops quietly when a block cannot be made, so the
        # rejection is read from the log and the height.
        with node.assert_debug_log(["bad-powv3-epoch"]):
            node.generatetoaddress(1, node.getnewaddress())
        assert_equal(node.getblockcount(), activation - 1)
        self.stop_node(0)

        self.log.info("An epoch that names the settled round activates")
        self.start_node(0, extra_args=["-powv3height=%d" % activation, "-powv3roundid=7"])
        node = self.nodes[0]
        self.wait_until(lambda: node.getblockcount() == activation - 1)
        node.generatetoaddress(1, node.getnewaddress())
        assert_equal(node.getblockcount(), activation)
        # From there the proof of work is the training.
        assert_equal(bool(node.getblockheader(node.getbestblockhash())["version"] & 0x100), True)


if __name__ == '__main__':
    ResearchRegistryTest().main()
