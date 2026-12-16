#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The cross-chain swap's offer and its safety rule (aperture_sdk.swap).

The rule is the whole security of the swap: the side that locks second must
have the shorter timeout, or the side that locked first can refund while the
second is still waiting to be paid. These tests pin it in both directions.

Run: python3 test/test_swap.py
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk import htlc, swap  # noqa: E402

from test_framework.key import ECKey  # noqa: E402


def pubkey(secret):
    """The x-only public key of a 32-byte secret."""
    key = ECKey()
    key.set(secret, True)
    return key.get_pubkey().get_bytes()[1:]


TOKEN = bytes(range(20))
SCI_SECRET = bytes(range(32))
SCI_KEY = pubkey(SCI_SECRET)
CLAIM_SECRET = bytes(range(64, 96))
CLAIM_KEY = pubkey(CLAIM_SECRET)
EVM_KEY = bytes(range(20))
RECV_KEY = bytes(range(40, 60))
SECRET = bytes(range(32, 64))
HEIGHT = 1000
NOW = 900000


def offer(**kw):
    fields = dict(token=TOKEN, token_amount=1000, science_amount=50000,
                  secret_hash=swap.sha256(SECRET), science_timeout=2100, evm_timeout=1000000,
                  science_key=SCI_KEY, claim_key=CLAIM_KEY, token_key=EVM_KEY,
                  receiver=RECV_KEY, science_is_initiator=True, expiry=2000000)
    fields.update(kw)
    return swap.Offer(**fields)


class OfferTest(unittest.TestCase):
    def test_round_trip_and_canonical(self):
        o = offer()
        self.assertEqual(swap.Offer.decode(o.encode()).encode(), o.encode())
        # The encoding is canonical: two equal offers commit the same.
        self.assertEqual(o.commitment(), offer().commitment())
        self.assertEqual(o.encode(), json.dumps(o.to_dict(), sort_keys=True, separators=(",", ":")).encode())

    def test_exactly_its_fields(self):
        d = offer().to_dict()
        d["extra"] = 1
        with self.assertRaises(ValueError):
            swap.Offer.decode(json.dumps(d))
        del d["extra"]
        del d["token"]
        with self.assertRaises(ValueError):
            swap.Offer.decode(json.dumps(d))

    def test_the_margin_when_science_locks_first(self):
        # SCIENCE locks first, so its timeout must outlast the token side's
        # by the margin: (2100 - 1000) * 120 = 132000 s against
        # 1000000 - 900000 = 100000 s, a gap of 32000 >= 21600.
        self.assertIsNone(swap.check_offer(offer(), HEIGHT, NOW))
        # Too close: 2000 gives 120000, a gap of 20000 < 21600.
        self.assertIn("too close", swap.check_offer(offer(science_timeout=2000), HEIGHT, NOW))

    def test_the_margin_when_science_locks_second(self):
        # The token side locks first, so the SCIENCE timeout is the shorter.
        self.assertIsNone(swap.check_offer(offer(science_is_initiator=False, science_timeout=1600), HEIGHT, NOW))
        self.assertIn("too close", swap.check_offer(offer(science_is_initiator=False), HEIGHT, NOW))

    def test_the_other_refusals(self):
        self.assertIn("expired", swap.check_offer(offer(expiry=NOW - 1), HEIGHT, NOW))
        self.assertIn("already passed", swap.check_offer(offer(science_timeout=HEIGHT), HEIGHT, NOW))
        self.assertIn("not positive", swap.check_offer(offer(token_amount=0), HEIGHT, NOW))
        self.assertIn("20 bytes", swap.check_offer(offer(token=bytes(19)), HEIGHT, NOW))
        self.assertIn("receiver", swap.check_offer(offer(receiver=bytes(19)), HEIGHT, NOW))
        self.assertIn("32 bytes", swap.check_offer(offer(secret_hash=bytes(31)), HEIGHT, NOW))
        self.assertIn("claim key", swap.check_offer(offer(claim_key=bytes(31)), HEIGHT, NOW))
        self.assertIn("same key", swap.check_offer(offer(claim_key=SCI_KEY), HEIGHT, NOW))

    def test_the_science_htlc_is_the_chain_htlc(self):
        o = offer()
        parsed = htlc.parse_htlc(swap.science_htlc(o))
        self.assertIsNotNone(parsed)
        secret_hash, recipient, sender, timeout = parsed
        self.assertEqual(secret_hash, o.secret_hash)
        self.assertEqual(recipient, CLAIM_KEY)
        self.assertEqual(sender, SCI_KEY)
        self.assertEqual(timeout, o.science_timeout)

    def test_signatures_bind_the_offer(self):
        o = offer()
        sig = swap.sign_offer(o, SCI_SECRET)
        self.assertIsNotNone(sig)
        self.assertTrue(swap.verify_offer(o, SCI_KEY, sig))
        # Another key does not verify it.
        self.assertFalse(swap.verify_offer(o, CLAIM_KEY, sig))
        # Neither does any change to the offer.
        for changed in (offer(science_amount=50001), offer(science_timeout=2101),
                        offer(claim_key=bytes(range(96, 128))), offer(token=bytes(range(1, 21)))):
            self.assertFalse(swap.verify_offer(changed, SCI_KEY, sig))
        # Both sides sign the same message.
        self.assertEqual(swap.offer_digest(o), swap.offer_digest(offer()))

    def test_the_evm_encoding(self):
        o = offer()
        args = swap.evm_constructor_args(o)
        # SwapERC20(token, receiver, amount, timeout, secretHash), five words.
        self.assertEqual(len(args), 160)
        self.assertEqual(args[0:32], b"\x00" * 12 + o.token)
        self.assertEqual(args[32:64], b"\x00" * 12 + o.receiver)
        self.assertEqual(int.from_bytes(args[64:96], "big"), o.token_amount)
        self.assertEqual(int.from_bytes(args[96:128], "big"), o.evm_timeout)
        self.assertEqual(args[128:160], o.secret_hash)
        claim = swap.evm_claim_data(SECRET)
        self.assertEqual(claim[0], swap.OP_CLAIM)
        self.assertEqual(claim[1:33], SECRET)
        self.assertEqual(swap.evm_refund_data(), bytes([swap.OP_REFUND]))


if __name__ == "__main__":
    unittest.main()
