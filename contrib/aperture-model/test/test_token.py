#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The token codec and launch flow (aperture_sdk.token).

The codec is a second implementation of src/primitives/token.cpp, so its
cases are the C++ unit test's (src/test/token_tests.cpp), byte for byte. The
flow is tested against a node stand-in: the exact inputs and outputs of each
transaction are asserted, so a wrong selection or a lost NFT fails here.

Run: python3 test/test_token.py
"""

import os
import sys
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk import token as TK  # noqa: E402
from aperture_sdk import tx as T  # noqa: E402

#: The C++ test's Category(), as the RPCs display it (uint256S of this hex).
CAT = "0102030405060708091011121314151617181920212223242526272829303132"
#: The same category in wire order: what the prefix stores.
CAT_WIRE = bytes.fromhex(CAT)[::-1]


def nft(capability="none", commitment="ff"):
    return {"capability": capability, "commitment": commitment}


def coin(txid, vout, amount=0, nft_json=None):
    token_data = {"category": CAT, "amount": str(amount)}
    if nft_json is not None:
        token_data["nft"] = nft_json
    return {"txid": txid, "vout": vout, "tokenData": token_data}


def script_for(address):
    return b"\x51" + address.encode()


class FakeRpc:
    """A node stand-in: the calls the flow makes, answered from a coin list.

    It keeps state the way a wallet does - change addresses are handed out,
    transactions are funded with a fee input and a SCIENCE change output -
    so the flow's bookkeeping is exercised, not mocked away.
    """

    def __init__(self, coins):
        self.coins = [dict(c) for c in coins]
        self.change = 0
        self.txid = 0
        self.funded = []

    def __call__(self, method, *params):
        return getattr(self, "_" + method)(*params)

    def _listtokens(self):
        return {"balances": {}, "outputs": self.coins}

    def _getrawchangeaddress(self):
        self.change += 1
        return "change%d" % self.change

    def _getaddressinfo(self, address):
        return {"scriptPubKey": script_for(address).hex()}

    def _createrawtransaction(self, inputs, outputs):
        tx = T.Tx()
        tx.vin = [[bytes.fromhex(i["txid"])[::-1], i["vout"], b"", 0xffffffff] for i in inputs]
        merged = {}
        for output in ([outputs] if isinstance(outputs, dict) else outputs):
            merged.update(output)
        for address, value in merged.items():
            if isinstance(value, dict):
                script = TK.encode(TK.TokenData.from_json(value["token"]), script_for(address))
                sats = int(Decimal(value["amount"]) * 100000000)
            else:
                script = script_for(address)
                sats = int(Decimal(value) * 100000000)
            tx.vout.append([sats, script])
        return T.serialize(tx).hex()

    def _fundrawtransaction(self, raw):
        tx = T.parse(bytes.fromhex(raw))
        # The wallet adds a fee input it owns and its SCIENCE change.
        tx.vin.append([b"\x00" * 32, 0, b"", 0xffffffff])
        tx.vout.append([100000, script_for("feechange")])
        self.funded.append(tx)
        return {"hex": T.serialize(tx).hex(), "fee": "0.001", "changepos": len(tx.vout) - 1}

    def _signrawtransactionwithwallet(self, raw):
        return {"hex": raw, "complete": True}

    def _sendrawtransaction(self, raw):
        self.txid += 1
        return "%064x" % self.txid


def token_outputs(tx):
    """The token-carrying outputs of a transaction: [(vout, TokenData, locking)]."""
    out = []
    for vout, (_, script) in enumerate(tx.vout):
        try:
            token_data, locking = TK.parse_prefix(script)
        except ValueError:
            continue
        if token_data is not None:
            out.append((vout, token_data, locking))
    return out


class CodecTest(unittest.TestCase):
    def test_known_encoding(self):
        # The C++ test's vector: a mutable NFT with commitment ab and 1000 base
        # units, behind OP_TRUE. The prefix stores the category in wire order.
        token_data = TK.TokenData(CAT, 1000, TK.NFT("mutable", b"\xab"))
        expected = "ef" + CAT_WIRE.hex() + "71" + "01ab" + "fde803" + "51"
        self.assertEqual(TK.encode(token_data, b"\x51").hex(), expected)

    def test_round_trip(self):
        cases = [
            TK.TokenData(CAT, 1),
            TK.TokenData(CAT, TK.MAX_AMOUNT),
            TK.TokenData(CAT, 0, TK.NFT("none")),
            TK.TokenData(CAT, 0, TK.NFT("mutable", b"\xaa")),
            TK.TokenData(CAT, 253, TK.NFT("minting", b"\x01" * 40)),
        ]
        locking = b"\x00\x14" + b"\x42" * 20
        for token_data in cases:
            self.assertTrue(TK.is_valid(token_data)[0], token_data)
            parsed, rest = TK.parse_prefix(TK.encode(token_data, locking))
            self.assertEqual(parsed, token_data)
            self.assertEqual(rest, locking)

    def test_invalid_prefixes(self):
        # The C++ test's cases, with the category in wire order as it wrote them.
        cat = CAT_WIRE.hex()
        parse = lambda h: TK.parse_prefix(bytes.fromhex(h))  # noqa: E731
        self.assertEqual(parse("51"), (None, b"Q"))
        with self.assertRaisesRegex(ValueError, "truncated"):
            parse("ef")
        with self.assertRaisesRegex(ValueError, "no-nft-or-amount"):
            parse("ef" + cat + "00")
        with self.assertRaisesRegex(ValueError, "reserved-bit"):
            parse("ef" + cat + "90" + "01")
        with self.assertRaisesRegex(ValueError, "flags-without-nft"):
            parse("ef" + cat + "13" + "01")
        with self.assertRaisesRegex(ValueError, "bad-capability"):
            parse("ef" + cat + "23")
        with self.assertRaisesRegex(ValueError, "commitment-empty"):
            parse("ef" + cat + "60" + "00")
        with self.assertRaisesRegex(ValueError, "commitment-oversize"):
            parse("ef" + cat + "60" + "29" + "00" * 41)
        with self.assertRaisesRegex(ValueError, "amount-zero"):
            parse("ef" + cat + "10" + "00")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse("ef" + cat + "10" + "fd0100")  # non-canonical CompactSize
        with self.assertRaisesRegex(ValueError, "amount-overflow"):
            parse("ef" + cat + "10" + "ff0000000000000080")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse("ef" + cat + "10" + "fd")
        parsed, rest = parse("ef" + cat + "20")
        self.assertEqual(parsed, TK.TokenData(CAT, 0, TK.NFT("none")))
        self.assertEqual(rest, b"")

    def test_is_valid(self):
        self.assertFalse(TK.is_valid(TK.TokenData(CAT))[0])
        self.assertFalse(TK.is_valid(TK.TokenData(CAT, -1))[0])
        self.assertFalse(TK.is_valid(TK.TokenData(CAT, TK.MAX_AMOUNT + 1))[0])
        self.assertTrue(TK.is_valid(TK.TokenData(CAT, 1))[0])
        self.assertTrue(TK.is_valid(TK.TokenData(CAT, 0, TK.NFT("minting")))[0])

    def test_json_is_the_rpc_shape(self):
        token_data = TK.TokenData(CAT, 1000, TK.NFT("mutable", b"\xab"))
        self.assertEqual(token_data.to_json(),
                         {"category": CAT, "amount": "1000", "nft": {"capability": "mutable", "commitment": "ab"}})
        self.assertEqual(TK.TokenData.from_json(token_data.to_json()), token_data)
        self.assertEqual(TK.TokenData.from_json({"category": CAT, "amount": 1000}),
                         TK.TokenData(CAT, 1000))

    def test_a_genesis_spends_index_zero(self):
        self.assertEqual(TK.category_from_outpoint("AB" * 32, 0), "ab" * 32)
        with self.assertRaisesRegex(ValueError, "index 0"):
            TK.category_from_outpoint("ab" * 32, 1)
        with self.assertRaisesRegex(ValueError, "hex"):
            TK.category_from_outpoint("zz" * 32, 0)


class MintTest(unittest.TestCase):
    def test_the_minting_nft_is_spent_and_returned(self):
        rpc = FakeRpc([coin("aa" * 32, 3, nft_json=nft("minting", "00"))])
        txid = TK.mint(rpc, CAT, "recipient", 1000, TK.NFT("none", b"\xab"))
        self.assertEqual(txid, "%064x" % 1)
        tx = rpc.funded[0]
        self.assertEqual((tx.vin[0][0][::-1].hex(), tx.vin[0][1]), ("aa" * 32, 3))
        outs = token_outputs(tx)
        self.assertEqual(len(outs), 2)
        self.assertEqual(outs[0][1], TK.TokenData(CAT, 1000, TK.NFT("none", b"\xab")))
        self.assertEqual(outs[0][2], script_for("recipient"))
        self.assertEqual(outs[1][1], TK.TokenData(CAT, 0, TK.NFT("minting", b"\x00")))
        self.assertEqual(outs[1][2], script_for("change1"))

    def test_the_minting_coin_amount_is_not_burned(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=500, nft_json=nft("minting"))])
        TK.mint(rpc, CAT, "recipient", 100)
        outs = token_outputs(rpc.funded[0])
        self.assertEqual(outs[1][1].amount, 500)

    def test_minting_needs_the_minting_nft(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=500)])
        with self.assertRaisesRegex(RuntimeError, "no minting NFT"):
            TK.mint(rpc, CAT, "recipient", 100)

    def test_minting_something(self):
        rpc = FakeRpc([coin("aa" * 32, 0, nft_json=nft("minting"))])
        with self.assertRaisesRegex(ValueError, "nothing to mint"):
            TK.mint(rpc, CAT, "recipient")
        with self.assertRaisesRegex(ValueError, "must differ"):
            TK.mint(rpc, CAT, "change1", change_address="change1", amount=1)


class DistributeTest(unittest.TestCase):
    def test_each_recipient_is_paid(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=1000)])
        self.assertEqual(TK.distribute(rpc, CAT, [("a", 100), ("b", 200)]), ["%064x" % 1])
        tx = rpc.funded[0]
        self.assertEqual([(tx.vin[0][0][::-1].hex(), tx.vin[0][1])], [("aa" * 32, 0)])
        outs = token_outputs(tx)
        self.assertEqual(outs[0][1], TK.TokenData(CAT, 100))
        self.assertEqual(outs[0][2], script_for("a"))
        self.assertEqual(outs[1][1], TK.TokenData(CAT, 200))
        self.assertEqual(outs[2][1], TK.TokenData(CAT, 700))
        self.assertEqual(outs[2][2], script_for("change1"))

    def test_a_kept_nft_returns_with_the_change(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=1000, nft_json=nft("mutable", "aa")),
                       coin("bb" * 32, 1, amount=50)])
        TK.distribute(rpc, CAT, [("a", 100)])
        outs = token_outputs(rpc.funded[0])
        # The NFT coin's 1000 covered the payment; its NFT returns, with the change.
        self.assertEqual(outs[0][1], TK.TokenData(CAT, 100))
        self.assertEqual(outs[1][1], TK.TokenData(CAT, 900, TK.NFT("mutable", b"\xaa")))
        self.assertEqual(outs[1][2], script_for("change1"))
        self.assertEqual(rpc.funded[0].vin[0][0][::-1].hex(), "aa" * 32)

    def test_a_requested_nft_is_sent(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=10, nft_json=nft("none", "c0ffee"))])
        TK.distribute(rpc, CAT, [("a", 0, "c0ffee")])
        outs = token_outputs(rpc.funded[0])
        self.assertEqual(outs[0][1], TK.TokenData(CAT, 0, TK.NFT("none", b"\xc0\xff\xee")))
        # The coin's 10 base units are change, not lost.
        self.assertEqual(outs[1][1], TK.TokenData(CAT, 10))

    def test_batches_never_respend(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=1000)])
        txids = TK.distribute(rpc, CAT, [("a", 600), ("b", 100), ("c", 100)], batch_size=2)
        self.assertEqual(txids, ["%064x" % 1, "%064x" % 2])
        first = token_outputs(rpc.funded[0])
        change = next(o for o in first if o[1].amount == 300)
        second = rpc.funded[1]
        # The second batch can only spend the first batch's change.
        self.assertEqual((second.vin[0][0][::-1].hex(), second.vin[0][1]), ("%064x" % 1, change[0]))

    def test_refusals(self):
        rpc = FakeRpc([coin("aa" * 32, 0, amount=100)])
        with self.assertRaisesRegex(RuntimeError, "insufficient"):
            TK.distribute(rpc, CAT, [("a", 101)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            TK.distribute(rpc, CAT, [("a", 10), ("a", 20)])
        with self.assertRaisesRegex(ValueError, "nothing to send"):
            TK.distribute(rpc, CAT, [("a", 0)])
        with self.assertRaisesRegex(RuntimeError, "no NFT"):
            TK.distribute(rpc, CAT, [("a", 0, "deadbeef")])
        with self.assertRaisesRegex(ValueError, "no recipients"):
            TK.distribute(rpc, CAT, [])

    def test_a_commitment_twice(self):
        rpc = FakeRpc([coin("aa" * 32, 0, nft_json=nft("none", "ff"))])
        with self.assertRaisesRegex(ValueError, "twice"):
            TK.distribute(rpc, CAT, [("a", 0, "ff"), ("b", 0, "ff")])


if __name__ == "__main__":
    unittest.main()
