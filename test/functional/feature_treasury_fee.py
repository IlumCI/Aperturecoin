#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The treasury's share of transaction fees (doc/token-tax.md, "Gas").

The share is a chain parameter (regtest: -treasuryfee, default 0):

- getblocktemplate reports the treasury output and includes it in coinbasevalue
- a generated block pays it, and the miner keeps the rest
- a coinbase that omits or underpays it is rejected with bad-cb-treasury
- a coinbase that pays it exactly is accepted
- with -treasuryfee=0 there is no output and no field
"""

from test_framework.blocktools import (
    DEVFUND_REGTEST_SCRIPT,
    NORMAL_GBT_REQUEST_PARAMS,
    TREASURY_REGTEST_SCRIPT,
    devfund_amount,
    add_witness_commitment,
    create_block,
    create_coinbase,
    treasury_fee_amount,
)
from test_framework.messages import CTxOut
from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal

TREASURY_FEE_BPS = 1000


class TreasuryFeeTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1
        self.setup_clean_chain = True
        self.extra_args = [[f"-treasuryfee={TREASURY_FEE_BPS}", "-fallbackfee=0.0001"]]

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def fee_sats(self, txid):
        return int(-self.nodes[0].gettransaction(txid)["fee"] * 10**8)

    def block_with(self, treasury_value, script=TREASURY_REGTEST_SCRIPT):
        """A block from the template, with its transactions and a coinbase that
        pays the treasury treasury_value (None: no treasury output)."""
        node = self.nodes[0]
        tmpl = node.getblocktemplate(NORMAL_GBT_REQUEST_PARAMS)
        height = tmpl["height"]
        fees = sum(tx["fee"] for tx in tmpl["transactions"])
        coinbase = create_coinbase(height, fees=fees)
        if treasury_value is not None:
            coinbase.vout[0].nValue -= treasury_value
            coinbase.vout.append(CTxOut(treasury_value, script))
            coinbase.rehash()
        block = create_block(tmpl=tmpl, coinbase=coinbase, txlist=[tx["data"] for tx in tmpl["transactions"]])
        add_witness_commitment(block)
        block.solve()
        return block

    def run_test(self):
        node = self.nodes[0]
        address = node.getnewaddress()
        node.generatetoaddress(110, address)

        self.log.info("getblocktemplate reports the treasury's share of the fees")
        txid = node.sendtoaddress(node.getnewaddress(), 1)
        fee = self.fee_sats(txid)
        tmpl = node.getblocktemplate(NORMAL_GBT_REQUEST_PARAMS)
        assert_equal(tmpl["treasuryfee"]["script"], TREASURY_REGTEST_SCRIPT.hex())
        assert_equal(tmpl["treasuryfee"]["amount"], treasury_fee_amount(fee))

        self.log.info("A generated block pays the treasury, and the miner keeps the rest")
        blockhash = node.generatetoaddress(1, address)[0]
        coinbase = node.getblock(blockhash, 2)["tx"][0]
        outs = [o for o in coinbase["vout"] if o["scriptPubKey"]["hex"] == TREASURY_REGTEST_SCRIPT.hex()]
        assert_equal(len(outs), 1)
        assert_equal(int(round(outs[0]["value"] * 10**8)), treasury_fee_amount(fee))
        # The whole coinbase is the subsidy plus the fees: the treasury's share
        # is carved out of them, not added on top.
        assert_equal(int(round(coinbase["vout"][0]["value"] * 10**8)),
                     50 * 10**8 + fee - treasury_fee_amount(fee))

        self.log.info("A coinbase without the treasury output is rejected")
        node.sendtoaddress(node.getnewaddress(), 1)
        assert_equal(node.submitblock(self.block_with(None).serialize().hex()), "bad-cb-treasury")

        self.log.info("A coinbase that underpays the treasury is rejected")
        expected = node.getblocktemplate(NORMAL_GBT_REQUEST_PARAMS)["treasuryfee"]["amount"]
        assert_equal(node.submitblock(self.block_with(expected - 1).serialize().hex()), "bad-cb-treasury")

        self.log.info("A coinbase that pays the treasury exactly is accepted")
        block = self.block_with(expected)
        assert_equal(node.submitblock(block.serialize().hex()), None)
        assert_equal(node.getbestblockhash(), block.hash)

        self.log.info("When the treasury is the development fund's script, one output cannot pay both")
        self.restart_node(0, extra_args=[f"-treasuryfee={TREASURY_FEE_BPS}", "-devfundendheight=1000000",
                                        "-treasuryscript=%s" % DEVFUND_REGTEST_SCRIPT.hex(),
                                        "-fallbackfee=0.0001"])
        node.sendtoaddress(node.getnewaddress(), 1)
        tmpl = node.getblocktemplate(NORMAL_GBT_REQUEST_PARAMS)
        share = tmpl["treasuryfee"]["amount"]
        dev = devfund_amount(tmpl["height"])
        # The development fund's amount alone satisfies each check on its own.
        assert_equal(node.submitblock(self.block_with(dev, DEVFUND_REGTEST_SCRIPT).serialize().hex()),
                     "bad-cb-treasury")
        block = self.block_with(dev + share, DEVFUND_REGTEST_SCRIPT)
        assert_equal(node.submitblock(block.serialize().hex()), None)

        self.log.info("With -treasuryfee=0 there is no treasury output")
        self.restart_node(0, extra_args=["-treasuryfee=0", "-fallbackfee=0.0001"])
        tmpl = node.getblocktemplate(NORMAL_GBT_REQUEST_PARAMS)
        assert "treasuryfee" not in tmpl
        blockhash = node.generatetoaddress(1, address)[0]
        coinbase = node.getblock(blockhash, 2)["tx"][0]
        assert_equal([o for o in coinbase["vout"] if o["scriptPubKey"]["hex"] == TREASURY_REGTEST_SCRIPT.hex()], [])


if __name__ == '__main__':
    TreasuryFeeTest().main()
