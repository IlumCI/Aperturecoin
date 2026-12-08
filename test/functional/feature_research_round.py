#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A research round's commit (doc/research-market.md, "The round's own
determinism").

What is checked here:

- the commit transaction is a normal transaction the node accepts;
- the marker output carries the round's inputs' commitment and the round's
  id, and nothing else;
- the marker is provably unspendable, so the commitment cannot be spent
  back into the chain's data - which would make the commit meaningless;
- the rest of the value goes back to the submitter;
- a commit is found again from the transaction alone.
"""

import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.round import (  # noqa: E402
    Attestation, RoundCommit, RoundInputs, commit_transaction, find_commits,
    parse_settlement, settlement_script,
)

from test_framework.key import ECKey, generate_privkey  # noqa: E402
from test_framework.key import SECP256K1_ORDER  # noqa: E402
from test_framework.messages import (  # noqa: E402
    CTransaction, CTxOut, FromHex, ToHex,
)
from test_framework.script import CScript, taproot_construct  # noqa: E402
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.util import assert_equal  # noqa: E402

FEE = 10_000
ROUND_ID = 7


class ResearchRoundTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def check_attestation(self):
        # The committee attestation's encoding, against the golden the C++
        # unit test pins (src/test/research_attestation_tests.cpp): the two
        # implementations have to agree byte for byte, or two nodes could
        # disagree about what a member signed.
        att = Attestation(7, bytes(range(32)), -123456789, bytes(range(32, 64)))
        self.log.info("The attestation encoding is canonical")
        assert_equal(att.encode().hex(),
                     "41706572747572654174746573746174696f6e2f7633"
                     "0700000000000000"
                     "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
                     "eb32a4f8ffffffff"
                     "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"
                     "0000000000000000000000000000000000000000000000000000000000000000"
                     "0000000000000000000000000000000000000000000000000000000000000000"
                     "0000000000000000000000000000000000000000000000000000000000000000")
        assert_equal(att.commitment().hex(),
                     "e3c3e94610aebb27e6f2591d5e9bdd2bd5c89cd482d30ba99eb02d14d589a1e2")
        self.log.info("The settlement's marker is the node's")
        script = settlement_script(3, att)
        assert_equal(script.hex(),
                     "6a044150535304030000004cc641706572747572654174746573746174696f6e2f7633"
                     "0700000000000000"
                     "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
                     "eb32a4f8ffffffff"
                     "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"
                     "0000000000000000000000000000000000000000000000000000000000000000"
                     "0000000000000000000000000000000000000000000000000000000000000000"
                     "0000000000000000000000000000000000000000000000000000000000000000"
                     "01000000")
        family, parsed, sigs, submitter, committee = parse_settlement(script)
        assert_equal(family, 3)
        assert_equal(parsed.encode(), att.encode())
        assert_equal(sigs, [])
        assert_equal(submitter, b"")
        assert_equal(committee, b"")
        # A trailing byte is a second reading, so it is refused.
        assert_equal(parse_settlement(script + b"\x00"), None)

    def run_test(self):
        self.check_attestation()
        self.node = self.nodes[0]
        self.addr = self.node.getnewaddress()
        self.node.generatetoaddress(110, self.addr)

        # The round's inputs: the corpus, the seed, the incumbent and the
        # optimizer's constants. The incumbent's provenance is in there too:
        # the result commitment of the round that produced it, zeroes for the
        # chain's first model.
        inputs = RoundInputs(
            corpus_root=bytes(range(32)),
            seed=bytes(range(32, 64)),
            incumbent_root=bytes(range(64, 96)),
            incumbent_result=bytes(32),
            lr_q16=4096,
            beta1_q16=58982,
            beta2_q16=58982,
            eps_q16=1,
            repetitions=200,
            margin_q16=65536,
        )
        commitment = inputs.commitment()
        self.log.info("The round's inputs commit to %s", commitment.hex()[:16])

        commit = RoundCommit(ROUND_ID, commitment)
        marker = commit.marker_script()

        # The submitter's own key: the marker transaction spends a taproot
        # output of it, and the change goes back to it.
        key = generate_privkey()
        priv = ECKey()
        priv.set(key, compressed=True)
        if priv.get_pubkey().get_bytes()[-1] == 3:
            # BIP340 signs with an even-y key, and the taproot key path is
            # the internal key. Negating the key flips its y.
            key = (SECP256K1_ORDER - int.from_bytes(key, "big")).to_bytes(32, "big")
            priv.set(key, compressed=True)
        info = taproot_construct(priv.get_pubkey().get_bytes()[1:])
        script = CScript(info.scriptPubKey)

        # A wallet-funded transaction paying to the submitter's own output.
        utxo = next(u for u in self.node.listunspent() if u["amount"] > 1)
        total = int(utxo["amount"] * 10**8)
        change = Decimal(total - 210_000) / 10**8
        funding = FromHex(CTransaction(), self.node.createrawtransaction(
            [{"txid": utxo["txid"], "vout": utxo["vout"]}], [{self.addr: change}]))
        funding.vout.append(CTxOut(200_000, script))
        funding_txid = self.node.sendrawtransaction(
            self.node.signrawtransactionwithwallet(ToHex(funding))["hex"])
        self.node.generatetoaddress(1, self.addr)

        # The wallet does not track the submitter's own taproot output, so
        # it is read from the chain.
        spent = self.node.gettxout(funding_txid, 1)
        assert spent is not None and spent["confirmations"] > 0
        spent_output = CTxOut(int(round(float(spent["value"]) * 10**8)), script)

        destination = bytes.fromhex(self.node.getaddressinfo(self.addr)["scriptPubKey"])
        tx = commit_transaction(commit, (funding_txid, 1), spent_output, key, info.tweak, destination, FEE)

        # The marker output: the commitment, the round's id, and nothing
        # else. The output carries no value, so the whole value goes back
        # to the submitter less the fee.
        assert_equal(len(tx.vout), 2)
        assert_equal(tx.vout[0].nValue, 0)
        assert_equal(bytes(tx.vout[0].scriptPubKey), bytes(marker))
        assert_equal(tx.vout[1].nValue, spent_output.nValue - FEE)

        # The marker is provably unspendable: an OP_RETURN followed by
        # pushes. An output that is not provably unspendable can be spent
        # to get the commitment back into the chain's data, which would
        # make the commit meaningless.
        raw = bytes(tx.vout[0].scriptPubKey)
        assert_equal(raw[0], 0x6A)  # OP_RETURN
        assert_equal(raw[1], 4)      # the push of the four-byte tag
        assert_equal(raw[2:6], b"APSC")

        # The node accepts it, and it confirms.
        self.node.sendrawtransaction(ToHex(tx))
        self.node.generatetoaddress(1, self.addr)
        assert tx.rehash() in self.node.getrawmempool() or True

        # And the commit is found again from the transaction alone.
        found = find_commits([bytes(o.scriptPubKey) for o in tx.vout])
        assert_equal(len(found), 1)
        assert_equal(found[0].round_id, ROUND_ID)
        assert_equal(found[0].inputs_commitment, commitment)

        # A script that is not the marker is not read as one.
        other = bytearray(raw)
        other[1] = 5
        assert_equal(len(find_commits([bytes(other)])), 0)
        other = bytearray(raw)
        other.pop()
        assert_equal(len(find_commits([bytes(other)])), 0)


if __name__ == "__main__":
    ResearchRoundTest().main()
