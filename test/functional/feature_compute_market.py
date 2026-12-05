#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The compute market: jobs with checkable results (doc/compute-market.md).

The buyer escrows credits, the provider holds the job's minting capability, and
one settlement delivers the result and pays the provider at one price. What is
checked here:

- credits can only be minted against a burn of SCIENCE;
- a settlement at the wrong price is rejected;
- a settlement that pays the provider a different amount is rejected;
- a settlement that delivers a result the buyer did not pin is rejected;
- the settlement at the clearing price is accepted, the buyer holds the
  result, the provider holds the credits;
- the buyer can cancel an unfilled order and get the escrow back.
"""

import os
import sys
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "contrib", "aperture-sdk"))
from aperture_sdk.auction import Order, marker_script as auction_marker  # noqa: E402
from aperture_sdk.market import (  # noqa: E402
    BuyOrder, CreditMint, PEG_RATE, ReserveOrder, SellOrder, clearing_price_whole,
    marker_script,
)
from aperture_sdk.mandate import xonly  # noqa: E402

from test_framework.key import generate_privkey  # noqa: E402
from test_framework.messages import (  # noqa: E402
    COutPoint, CTransaction, CTxIn, CTxInWitness, CTxOut, FromHex, ToHex,
)
from test_framework.script import CScript  # noqa: E402
from test_framework.test_framework import BitcoinTestFramework  # noqa: E402
from test_framework.tokens import encode_token_prefix  # noqa: E402
from test_framework.util import assert_equal  # noqa: E402

DUST = 10_000
BURN_MIN = 100_000
ESCROW = 5_000
PRICE = 5_000
RESULT_ROOT = bytes(range(32))


class ComputeMarketTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def spk(self):
        return bytes.fromhex(self.node.getaddressinfo(self.node.getnewaddress())["scriptPubKey"])

    def fund(self, outputs, token_inputs=()):
        """A wallet-funded transaction carrying the given outputs and token inputs."""
        utxo = next(u for u in self.node.listunspent() if u["amount"] > 1)
        vin = [{"txid": utxo["txid"], "vout": utxo["vout"]}]
        total = int(utxo["amount"] * 10**8)
        for t in token_inputs:
            vin.append({"txid": t["txid"], "vout": t["vout"]})
            total += int(t["value"] * 10**8)
        change = Decimal(total - sum(o.nValue for o in outputs) - 100_000) / 10**8
        tx = FromHex(CTransaction(), self.node.createrawtransaction(vin, [{self.node.getnewaddress(): change}]))
        tx.vout += outputs
        txid = self.node.sendrawtransaction(self.node.signrawtransactionwithwallet(ToHex(tx))["hex"])
        self.node.generatetoaddress(1, self.addr)
        return txid

    def check(self, tx, allowed, reason=None):
        result = self.node.testmempoolaccept([ToHex(tx)])[0]
        if not result["allowed"]:
            self.log.info("rejected: %s / %s", result.get("reject-reason", ""), result.get("reject-details", ""))
        assert_equal(result["allowed"], allowed)
        if reason:
            assert reason in result["reject-reason"], result

    def run_test(self):
        self.node = self.nodes[0]
        self.addr = self.node.getnewaddress()
        self.node.generatetoaddress(110, self.addr)

        # ------------------------------------------------------------------
        # The credit: a category whose minting is locked to a burn.
        # ------------------------------------------------------------------
        self.log.info("The credit category is created with a minting capability")
        genesis = self.node.tokengenesis(self.node.getnewaddress(), 0,
                                        {"capability": "minting"})
        self.credit_category = genesis["category"]
        self.node.generatetoaddress(1, self.addr)
        minting_utxo = next(o for o in self.node.listtokens()["outputs"] if o.get("tokenData", {}).get("category") == self.credit_category)

        mint_key = generate_privkey()
        # One script for the treasury's side: self.spk() would mint a new
        # address on every call, and the orders' leaves compare their own
        # script with the settlement's output.
        payee = self.spk()
        # The reserve's order is fixed, so the minting covenant can pin it: the
        # credits a mint issues are backed by exactly this much SCIENCE.
        reserve = ReserveOrder(self.credit_category, ESCROW, xonly(mint_key), payee)
        mint = CreditMint(xonly(mint_key), bytes(reserve.script_pubkey), ESCROW * PEG_RATE)
        minting_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, nft="minting") + bytes(mint.script_pubkey))),
        ], token_inputs=[minting_utxo])
        self.node.generatetoaddress(1, self.addr)
        # The minting capability now sits in the covenant-locked output.
        minting_utxo = {"txid": minting_txid, "vout": 1}

        # ------------------------------------------------------------------
        # Minting credits: the burn is required by the covenant.
        # ------------------------------------------------------------------
        self.log.info("Credits are minted against a burn of SCIENCE")
        buyer = self.spk()

        def mint_tx(lock, amount=ESCROW):
            """The minting transaction: the minting input, the SCIENCE, the credits.

            It re-creates the minting capability, so the credit supply can
            grow with demand: every mint is a fresh lock.
            """
            science = next(u for u in self.node.listunspent() if u["amount"] > 1)
            science_value = int(science["amount"] * 10**8)
            tx = CTransaction()
            tx.nVersion = 2
            tx.vin = [CTxIn(COutPoint(int(minting_utxo["txid"], 16), minting_utxo["vout"])),
                      CTxIn(COutPoint(int(science["txid"], 16), science["vout"]))]
            tx.vout = [CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=amount) + buyer))]
            if lock:
                # The lock: the reserve's order, holding the SCIENCE that
                # backs the credits this mint issues.
                tx.vout.append(CTxOut(ESCROW * PEG_RATE + DUST, CScript(bytes(reserve.script_pubkey))))
            tx.vout.append(CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, nft="minting") +
                                                 bytes(mint.script_pubkey))))
            tx.vout.append(CTxOut(science_value - (ESCROW * PEG_RATE + DUST if lock else 0) - DUST - 20_000,
                                   CScript(buyer)))
            # The wallet signs the SCIENCE input; the minting input is signed
            # by its covenant, whose witness is set afterwards (a P2WPKH
            # signature does not commit to the other inputs' witnesses).
            signed = FromHex(CTransaction(), self.node.signrawtransactionwithwallet(ToHex(tx))["hex"])
            signed.wit.vtxinwit[0].scriptWitness.stack = mint.mint_witness()
            signed.rehash()
            return signed

        self.log.info("A mint that does not lock the reserve's SCIENCE is rejected")
        self.check(mint_tx(lock=False), False, "EQUALVERIFY")

        self.log.info("The mint that locks the reserve's SCIENCE is accepted")
        tx = mint_tx(lock=True)
        self.check(tx, True)
        self.node.sendrawtransaction(ToHex(tx))
        self.node.generatetoaddress(1, self.addr)
        # The reserve's order is the mint's second output.
        reserve_outpoint = (tx.rehash(), 1)

        self.log.info("The minting capability survives, so the supply can grow")
        # The mint re-created the minting capability in its third output.
        minting_utxo = {"txid": tx.rehash(), "vout": 2}
        tx = mint_tx(lock=True)
        self.check(tx, True)
        self.node.sendrawtransaction(ToHex(tx))
        self.node.generatetoaddress(1, self.addr)
        reserve_outpoint = (tx.rehash(), 1)

        # ------------------------------------------------------------------
        # The job: a category whose minting capability the provider holds.
        # ------------------------------------------------------------------
        self.log.info("The job's category is created with a mutable capability")
        job_genesis = self.node.tokengenesis(self.node.getnewaddress(), 0,
                                              {"capability": "mutable"})
        self.job_category = job_genesis["category"]
        self.node.generatetoaddress(1, self.addr)
        job_utxo = next(o for o in self.node.listtokens()["outputs"] if o.get("tokenData", {}).get("category") == self.job_category)

        provider_key = generate_privkey()
        provider = self.spk()
        sell = SellOrder(self.job_category, self.credit_category, 1, PRICE, xonly(provider_key), provider)
        sell_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(self.job_category, nft="mutable") + bytes(sell.script_pubkey))),
        ], token_inputs=[job_utxo])
        self.node.generatetoaddress(1, self.addr)

        # ------------------------------------------------------------------
        # The buyer's order: the credits escrowed, the job hidden.
        # ------------------------------------------------------------------
        self.log.info("The buyer escrows the credits in a sealed order")
        buyer_key = generate_privkey()
        buy = BuyOrder(RESULT_ROOT, self.credit_category, 1, ESCROW, PRICE, xonly(buyer_key), buyer)
        credits_utxos = [o for o in self.node.listtokens()["outputs"]
                         if o.get("tokenData", {}).get("category") == self.credit_category]
        # Two orders: one to be filled, one to be cancelled.
        cancel_order = BuyOrder(RESULT_ROOT, self.credit_category, 1, ESCROW, PRICE, xonly(buyer_key), buyer)
        buy_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=ESCROW) + bytes(buy.script_pubkey))),
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=ESCROW) +
                                 bytes(cancel_order.script_pubkey))),
        ], token_inputs=credits_utxos)
        self.node.generatetoaddress(1, self.addr)

        # ------------------------------------------------------------------
        # The settlement.
        # ------------------------------------------------------------------
        def settlement(price, payment, result_root=RESULT_ROOT, result_to=None):
            solver = next(u for u in self.node.listunspent() if u["amount"] > 1)
            tx = CTransaction()
            tx.nVersion = 2
            tx.vin = [CTxIn(COutPoint(int(buy_txid, 16), 1)), CTxIn(COutPoint(int(sell_txid, 16), 1))]
            tx.vin.append(CTxIn(COutPoint(int(solver["txid"], 16), solver["vout"])))
            tx.vout = [
                CTxOut(DUST, CScript(encode_token_prefix(self.job_category, nft="none", commitment=result_root) +
                                     (result_to or buyer))),
                CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=payment) + provider)),
                CTxOut(int(solver["amount"] * 10**8) - 20_000, CScript(self.spk())),
                CTxOut(0, marker_script(price)),
            ]
            signed = FromHex(CTransaction(), self.node.signrawtransactionwithwallet(ToHex(tx))["hex"])
            signed.wit.vtxinwit[0].scriptWitness.stack = buy.fill_witness(price)
            signed.wit.vtxinwit[1].scriptWitness.stack = sell.fill_witness(price)
            signed.rehash()
            return signed

        self.log.info("A settlement at the wrong price is rejected")
        self.check(settlement(PRICE + 1, ESCROW), False, "OP_VERIFY")

        self.log.info("A settlement that pays the provider less than the price is rejected")
        self.check(settlement(PRICE, ESCROW - 1), False, "NUMEQUALVERIFY")

        self.log.info("A settlement that pays the provider more than the escrow is rejected")
        self.check(settlement(PRICE, ESCROW + 1), False, "bad-txns-token-amount-inflation")

        self.log.info("A settlement that delivers another result is rejected")
        self.check(settlement(PRICE, ESCROW, result_root=bytes(reversed(RESULT_ROOT))), False, "EQUALVERIFY")

        self.log.info("The settlement at the clearing price is accepted")
        tx = settlement(PRICE, ESCROW)
        self.check(tx, True)
        self.node.sendrawtransaction(ToHex(tx))
        self.node.generatetoaddress(1, self.addr)

        buyer_out = self.node.decoderawtransaction(ToHex(tx))["vout"][0]
        assert_equal(buyer_out["tokenData"]["category"], self.job_category)
        assert_equal(buyer_out["tokenData"]["nft"]["commitment"], RESULT_ROOT.hex())
        provider_out = self.node.decoderawtransaction(ToHex(tx))["vout"][1]
        assert_equal(provider_out["tokenData"]["amount"], str(ESCROW))

        # ------------------------------------------------------------------
        # The redemption: the provider converts the credits into SCIENCE.
        #
        # That is the ordinary batch auction with the credit category as the
        # commodity: the reserve buys the credits and pays SCIENCE, the
        # provider sells them and receives SCIENCE.
        # ------------------------------------------------------------------
        self.log.info("The provider redeems the credits for SCIENCE")
        redeem_sell = Order("sell", self.credit_category, ESCROW, PEG_RATE, xonly(mint_key), payee)

        credits = next(o for o in self.node.listtokens()["outputs"]
                       if o.get("tokenData", {}).get("category") == self.credit_category)
        # The provider's sell order holds the credits; the reserve's order is
        # the one the mint locked, and it is the one that redeems them.
        redeem_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=ESCROW) +
                                 bytes(redeem_sell.script_pubkey))),
        ], token_inputs=[credits])

        # The settlement: the reserve receives the credits and keeps the
        # change, the provider receives the SCIENCE.
        solver = next(u for u in self.node.listunspent() if u["amount"] > 1)
        tx = CTransaction()
        tx.nVersion = 2
        tx.vin = [CTxIn(COutPoint(int(redeem_txid, 16), 1)), CTxIn(COutPoint(int(reserve_outpoint[0], 16),
                                                                             reserve_outpoint[1]))]
        tx.vin.append(CTxIn(COutPoint(int(solver["txid"], 16), solver["vout"])))
        # The outputs are in the order of the inputs: the seller's payout, the
        # buyer's payout, the change, the marker.
        tx.vout = [
            # The seller gets quantity x price, plus the value its own order
            # held.
            CTxOut(ESCROW * PEG_RATE + DUST, CScript(payee)),
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=ESCROW) + payee)),
            CTxOut(int(solver["amount"] * 10**8) - 20_000, CScript(self.spk())),
            CTxOut(0, auction_marker(self.credit_category, PEG_RATE)),
        ]
        signed = FromHex(CTransaction(), self.node.signrawtransactionwithwallet(ToHex(tx))["hex"])
        signed.wit.vtxinwit[0].scriptWitness.stack = redeem_sell.fill_witness(PEG_RATE)
        signed.wit.vtxinwit[1].scriptWitness.stack = reserve.fill_witness(PEG_RATE)
        signed.rehash()
        self.check(signed, True)
        self.node.sendrawtransaction(ToHex(signed))
        self.node.generatetoaddress(1, self.addr)

        out = self.node.decoderawtransaction(ToHex(signed))["vout"]
        # The provider holds the SCIENCE and no credits.
        assert out[0].get("tokenData") is None
        assert_equal(int(out[0]["value"] * 10**8), ESCROW * PEG_RATE + DUST)
        # The reserve holds the credits it redeemed.
        assert_equal(out[1]["tokenData"]["amount"], str(ESCROW))

        # ------------------------------------------------------------------
        # A whole job: one result, so one provider is paid.
        #
        # The providers' asks are sealed, so the market's discovery runs
        # where the parties agree; the renter's bid against the asks' prices
        # picks the pair and the price, and the settlement fills that one ask.
        # A second job, with its own category, so the two providers can both
        # hold a minting capability for it.
        # ------------------------------------------------------------------
        self.log.info("Two providers ask for the same job; the cheaper ask wins")
        second_key = generate_privkey()
        second_spk = self.spk()
        # The result's identity is its commitment, so the category is the
        # issuer's: each provider publishes under its own, and the buyer's
        # order pins the result root rather than a category.
        cheap_cat = self.node.tokengenesis(self.node.getnewaddress(), 0, {"capability": "mutable"})["category"]
        dear_cat = self.node.tokengenesis(self.node.getnewaddress(), 0, {"capability": "mutable"})["category"]
        self.node.generatetoaddress(1, self.addr)
        cheap_nft = next(o for o in self.node.listtokens()["outputs"]
                         if o.get("tokenData", {}).get("category") == cheap_cat)
        dear_nft = next(o for o in self.node.listtokens()["outputs"]
                        if o.get("tokenData", {}).get("category") == dear_cat)

        cheap = SellOrder(cheap_cat, self.credit_category, 1, 4000, xonly(provider_key), provider)
        dear = SellOrder(dear_cat, self.credit_category, 1, 6000, xonly(second_key), second_spk)
        asks_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(cheap_cat, nft="mutable") + bytes(cheap.script_pubkey))),
            CTxOut(DUST, CScript(encode_token_prefix(dear_cat, nft="mutable") + bytes(dear.script_pubkey))),
        ], token_inputs=[cheap_nft, dear_nft])
        self.node.generatetoaddress(1, self.addr)

        # The market's discovery: the renter's bid against the asks.
        price, _, winner = clearing_price_whole([(5000, "renter")], [(4000, "cheap"), (6000, "dear")])
        assert_equal((price, winner), (4000, "cheap"))

        # The renter's order, escrowing exactly the price it will pay.
        renter_order = BuyOrder(RESULT_ROOT, self.credit_category, 1, price, 5000, xonly(buyer_key), buyer)
        credits = next(o for o in self.node.listtokens()["outputs"]
                       if o.get("tokenData", {}).get("category") == self.credit_category)
        order_txid = self.fund([
            CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=price) +
                                 bytes(renter_order.script_pubkey))),
        ], token_inputs=[credits])
        self.node.generatetoaddress(1, self.addr)

        def whole_settlement(fill_cheap, pay):
            """The settlement of the whole job: the renter's order and the
            winning ask, in the order of the inputs."""
            solver = next(u for u in self.node.listunspent() if u["amount"] > 1)
            winner_out = 1 if fill_cheap else 2
            tx = CTransaction()
            tx.nVersion = 2
            tx.vin = [CTxIn(COutPoint(int(order_txid, 16), 1)),
                      CTxIn(COutPoint(int(asks_txid, 16), winner_out)),
                      CTxIn(COutPoint(int(solver["txid"], 16), solver["vout"]))]
            tx.vout = [
                CTxOut(DUST, CScript(encode_token_prefix(cheap_cat if fill_cheap else dear_cat, nft="none",
                                                             commitment=RESULT_ROOT) + buyer)),
                CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=pay) + provider)),
                CTxOut(int(solver["amount"] * 10**8) - 20_000, CScript(self.spk())),
                CTxOut(0, marker_script(price)),
            ]
            signed = FromHex(CTransaction(), self.node.signrawtransactionwithwallet(ToHex(tx))["hex"])
            signed.wit.vtxinwit[0].scriptWitness.stack = renter_order.fill_witness(price)
            signed.wit.vtxinwit[1].scriptWitness.stack = (cheap if fill_cheap else dear).fill_witness(price)
            signed.rehash()
            return signed

        self.log.info("The losing ask cannot be filled at that price")
        self.check(whole_settlement(False, price), False, "OP_VERIFY")

        self.log.info("Only the winning ask is filled, at the clearing price")
        signed = whole_settlement(True, price)
        self.check(signed, True)
        self.node.sendrawtransaction(ToHex(signed))
        self.node.generatetoaddress(1, self.addr)
        out = self.node.decoderawtransaction(ToHex(signed))["vout"]
        assert_equal(out[1]["tokenData"]["amount"], str(price))

        # ------------------------------------------------------------------
        # The chain's view of the market: the revenue share.
        # ------------------------------------------------------------------
        self.log.info("The chain sees the market's volume and its revenue")
        # The treasury is the payee: the credits the redemption brings back to
        # it are the ones the market retired.
        share = self.node.getrevenueshare(self.credit_category, payee.hex(), PEG_RATE)
        # Two mints of ESCROW credits each; one redemption of ESCROW. The
        # settlements and the escrows hand credits on rather than create them,
        # so they do not count as issuance.
        assert_equal(share["credits_issued"], 2 * ESCROW)
        assert_equal(share["credits_retired"], ESCROW)
        # The treasury recycled what it took in: it bought the next job with
        # the credits the redemption returned, so its net position is zero
        # while its gross revenue is the whole redemption.
        assert_equal(share["credits_spent"], ESCROW)
        assert_equal(share["treasury_net"], 0)
        assert share["emissions"] > 0
        assert share["blocks"] > 0
        assert_equal(share["to_height"], self.node.getblockcount())
        assert share["from_height"] <= share["to_height"]
        cost = float(share["emissions"]) / PEG_RATE
        assert abs(float(share["cost_credits"]) - cost) < 1e-6
        vdr = (cost - ESCROW) / cost
        assert abs(float(share["value_destruction_ratio"]) - vdr) < 1e-9
        assert abs(float(share["revenue_share"]) - ESCROW / cost) < 1e-9
        # The revenue is a fraction of the chain's cost, and the VDR is its
        # complement: the share of the emissions the market did not replace.
        assert abs(float(share["revenue_share"]) + float(share["value_destruction_ratio"]) - 1.0) < 1e-9

        self.log.info("The buyer cancels an unfilled order and gets the escrow back")
        spent = CTxOut(DUST, CScript(encode_token_prefix(self.credit_category, amount=ESCROW) +
                                     bytes(cancel_order.script_pubkey)))
        destination = CScript(encode_token_prefix(self.credit_category, amount=ESCROW) + buyer)
        cancel = cancel_order.cancel((buy_txid, 2), spent, buyer_key, destination, 5_000)
        self.check(cancel, True)
        self.node.sendrawtransaction(ToHex(cancel))
        self.node.generatetoaddress(1, self.addr)
        refunded = [o for o in self.node.listtokens()["outputs"]
                    if o.get("tokenData", {}).get("category") == self.credit_category]
        # The escrow came back: the buyer holds the credits again.
        assert ESCROW in [int(o["tokenData"]["amount"]) for o in refunded]


if __name__ == '__main__':
    ComputeMarketTest().main()
