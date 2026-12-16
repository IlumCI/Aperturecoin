# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A cross-chain atomic swap between ApertureCoin and an EVM token.

The two sides are hash-time-locked with one secret:

    H = sha256(S)

- The SCIENCE side is the chain's HTLC (aperture_sdk/htlc.py):
  OP_SHA256 <H> EQUALVERIFY <receiver> CHECKSIG ... OP_CHECKLOCKTIMEVERIFY
  with the sender's refund key and a block-height timeout.
- The token side is an EVM contract (contrib/evm/SwapERC20.sol): the
  depositor's tokens go to a fixed receiver when S is revealed, or back to
  the depositor after a timestamp timeout.

The safety rule is the timeout order. One side locks first; the other
locks second with the shorter timeout, so the first side can never refund
while the second is still waiting to be paid. The margin covers slow blocks
and slow transactions on both chains: six hours, checked against the
current SCIENCE height and the current time before either side locks.

The offer is advisory data, not authority: a forged offer can waste a
counterparty's time but cannot take their coins, because the coins are
locked by the HTLCs, which name the keys. That is why there is no signature
scheme here - the chain is the arbiter.
"""

import hashlib
import json

from test_framework.key import sign_schnorr, verify_schnorr

#: The safety margin between the two timeouts, in seconds.
MARGIN = 6 * 3600

#: The chain's target block spacing, for turning heights into seconds.
BLOCK_SECONDS = 120

#: The EVM contract's opcodes for the calls after deployment. The contract is
#: ours and dispatches from a one-byte opcode in its fallback rather than a
#: four-byte selector, so this side needs no keccak (which the chain's tooling
#: does not have). The deposit is the constructor, so it needs none either.
OP_INIT = 1
OP_CLAIM = 2
OP_REFUND = 3


class Offer:
    """The terms of a swap, as one JSON object.

    Fields, all required:
      token            the ERC-20's address, 20 bytes
      token_amount     the token's base units
      science_amount   satoshis
      secret_hash      sha256 of the secret, 32 bytes
      science_timeout  the SCIENCE HTLC's CLTV height
      evm_timeout      the EVM deposit's timeout, unix seconds
      science_key      the SCIENCE side's x-only public key, 32 bytes (the refund key)
      claim_key        the token side's x-only public key, 32 bytes (the claim key)
      token_key        the EVM side's address, 20 bytes (the depositor)
      receiver         the SCIENCE side's EVM address, 20 bytes (where GLaDOS goes)
      science_is_initiator  True if the SCIENCE side locks first
      expiry           unix seconds after which the offer is void
    """

    FIELDS = ("token", "token_amount", "science_amount", "secret_hash", "science_timeout",
              "evm_timeout", "science_key", "claim_key", "token_key", "receiver",
              "science_is_initiator", "expiry")

    def __init__(self, token, token_amount, science_amount, secret_hash, science_timeout,
                 evm_timeout, science_key, claim_key, token_key, receiver, science_is_initiator, expiry):
        self.token = bytes(token)
        self.token_amount = int(token_amount)
        self.science_amount = int(science_amount)
        self.secret_hash = bytes(secret_hash)
        self.science_timeout = int(science_timeout)
        self.evm_timeout = int(evm_timeout)
        self.science_key = bytes(science_key)
        self.claim_key = bytes(claim_key)
        self.token_key = bytes(token_key)
        self.receiver = bytes(receiver)
        self.science_is_initiator = bool(science_is_initiator)
        self.expiry = int(expiry)

    def to_dict(self):
        return {
            "token": self.token.hex(), "token_amount": self.token_amount,
            "science_amount": self.science_amount, "secret_hash": self.secret_hash.hex(),
            "science_timeout": self.science_timeout, "evm_timeout": self.evm_timeout,
            "science_key": self.science_key.hex(), "claim_key": self.claim_key.hex(),
            "token_key": self.token_key.hex(), "receiver": self.receiver.hex(),
            "science_is_initiator": self.science_is_initiator, "expiry": self.expiry,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(bytes.fromhex(d["token"]), d["token_amount"], d["science_amount"],
                   bytes.fromhex(d["secret_hash"]), d["science_timeout"], d["evm_timeout"],
                   bytes.fromhex(d["science_key"]), bytes.fromhex(d["claim_key"]),
                   bytes.fromhex(d["token_key"]), bytes.fromhex(d["receiver"]),
                   d["science_is_initiator"], d["expiry"])

    def encode(self):
        """The canonical encoding: sorted keys, no spaces - what people exchange."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def decode(cls, raw):
        if isinstance(raw, str):
            raw = raw.encode()
        d = json.loads(bytes(raw).decode())
        if sorted(d) != sorted(cls.FIELDS):
            raise ValueError("an offer has exactly the fields it has")
        return cls.from_dict(d)

    def commitment(self):
        return hashlib.sha256(self.encode()).digest()


def check_offer(offer, science_height, now, margin=MARGIN):
    """Whether the offer is safe to lock against. Returns a reason or None.

    science_height: the current SCIENCE block height.
    now: the current unix time.

    The margin rule: the side that locks second must have the SHORTER
    timeout, so the side that locked first cannot refund while the second
    side is still waiting to be paid. The SCIENCE timeout is a height, so it
    is turned into seconds at the chain's target spacing; the estimate is
    conservative in the direction of refusing, never accepting.
    """
    if len(offer.token) != 20:
        return "the token address is not 20 bytes"
    if len(offer.token_key) != 20:
        return "the token side's address is not 20 bytes"
    if len(offer.receiver) != 20:
        return "the receiver is not 20 bytes"
    if len(offer.secret_hash) != 32:
        return "the secret hash is not 32 bytes"
    if len(offer.science_key) != 32:
        return "the SCIENCE side's key is not 32 bytes"
    if len(offer.claim_key) != 32:
        return "the token side's claim key is not 32 bytes"
    if offer.claim_key == offer.science_key:
        return "the two HTLC keys are the same key"
    if offer.token_amount <= 0 or offer.science_amount <= 0:
        return "an amount is not positive"
    if now > offer.expiry:
        return "the offer has expired"
    if offer.science_timeout <= science_height:
        return "the SCIENCE timeout has already passed"
    science_seconds = (offer.science_timeout - science_height) * BLOCK_SECONDS
    evm_seconds = offer.evm_timeout - now
    if offer.science_is_initiator:
        # SCIENCE locks first: it has the longer timeout.
        if science_seconds < evm_seconds + margin:
            return "the SCIENCE timeout is too close to the token side's"
    else:
        # The token locks first: the SCIENCE timeout is the shorter one.
        if evm_seconds < science_seconds + margin:
            return "the token side's timeout is too close to the SCIENCE timeout's"
    return None


def science_htlc(offer):
    """The SCIENCE side's HTLC script: claim with the secret and the token
    side's key, refund with the SCIENCE side's key after the timeout."""
    from . import htlc
    return htlc.htlc_script(offer.secret_hash, offer.claim_key, offer.science_key,
                            offer.science_timeout)


def evm_constructor_args(offer):
    """The constructor's arguments for the token side's deposit.

    The contract is deployed per swap: SwapERC20(token, receiver, amount,
    timeout, secretHash), so the deposit is the deployment and these five
    words are appended to the creation bytecode. Every one of them is a
    signed term of the offer.
    """
    out = bytearray()
    out += b"\x00" * 12 + offer.token
    out += b"\x00" * 12 + offer.receiver
    out += offer.token_amount.to_bytes(32, "big")
    out += offer.evm_timeout.to_bytes(32, "big")
    out += offer.secret_hash
    return bytes(out)


def evm_init_data():
    """The calldata that deposits the tokens, after the depositor approves."""
    return bytes([OP_INIT])


def evm_claim_data(secret):
    """The calldata for claiming: opcode 0x02 and the secret as one word."""
    return bytes([OP_CLAIM]) + bytes(secret).ljust(32, b"\x00")


def evm_refund_data():
    """The calldata for refunding after the timeout."""
    return bytes([OP_REFUND])


def sha256(secret):
    return hashlib.sha256(bytes(secret)).digest()


#: The domain separator of an offer's signature: it signs an offer, nothing else.
OFFER_TAG = b"aperture-swap-offer"


def offer_digest(offer):
    """The 32-byte message both sides sign: the offer's canonical encoding, tagged."""
    return hashlib.sha256(OFFER_TAG + offer.encode()).digest()


def sign_offer(offer, secret_key):
    """A BIP340 signature over the offer, by one of the two HTLC keys."""
    return sign_schnorr(bytes(secret_key), offer_digest(offer))


def verify_offer(offer, public_key, signature):
    """Whether signature is public_key's signature over the offer."""
    return verify_schnorr(bytes(public_key), bytes(signature), offer_digest(offer))
