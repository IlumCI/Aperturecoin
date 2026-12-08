# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Hash time-locked contracts: the settlement half of a cross-chain swap.

A GLaDOS <-> SCIENCE exchange is not a bridge. Every swap settles as two
HTLCs bound to the same secret, one on each chain, so there is no pool to
steal and no custodian to trust (doc/autoresearch.md's bond section is a
different question; the swap's design is the owner's). This module is the
ApertureCoin side: the tapscript, its parser, and the two witnesses.

The script:

    OP_IF
        OP_SHA256 <secret hash 32> OP_EQUALVERIFY
        <recipient key> OP_CHECKSIG
    OP_ELSE
        <timeout> OP_CHECKLOCKTIMEVERIFY OP_DROP
        <sender key> OP_CHECKSIG
    OP_ENDIF

The recipient claims by revealing the preimage before the timeout; the sender
refunds after it. The load-bearing rule for the two-chain construction is
that the side holding the secret expires LAST, so a maker who follows the
rule can always claim what it is owed, and a maker who reverses it hands the
other side a free option.

Everything here is bytes-in, bytes-out: the SDK does not need a node to
build or read a contract, and the same script is checkable by hand.
"""

import hashlib

from . import scriptnum

#: The opcodes used, named so the script reads as written above.
OP_IF = 0x63
OP_ELSE = 0x67
OP_ENDIF = 0x68
OP_SHA256 = 0xa8
OP_EQUALVERIFY = 0x88
OP_CHECKSIG = 0xac
OP_CHECKLOCKTIMEVERIFY = 0xb1
OP_DROP = 0x75

#: A tapscript push is a length byte for 0..75, PUSHDATA1 for 76..255.
OP_PUSHDATA1 = 0x4c


def _push(data):
    data = bytes(data)
    if len(data) < OP_PUSHDATA1:
        return bytes([len(data)]) + data
    if len(data) <= 0xff:
        return bytes([OP_PUSHDATA1, len(data)]) + data
    raise ValueError("a push over 255 bytes is not expected in an HTLC")


def htlc_script(secret_hash, recipient_key, sender_key, timeout):
    """The HTLC's tapscript.

    secret_hash: sha256 of the secret, 32 bytes.
    recipient_key, sender_key: x-only public keys, 32 bytes each.
    timeout: the absolute locktime (a height or a time) of the refund path.
    """
    if len(secret_hash) != 32:
        raise ValueError("the secret hash must be 32 bytes")
    for name, key in (("recipient", recipient_key), ("sender", sender_key)):
        if len(key) != 32:
            raise ValueError("the %s key must be 32 bytes" % name)
    if timeout <= 0:
        raise ValueError("the timeout must be positive")
    return (bytes([OP_IF, OP_SHA256]) + _push(secret_hash) + bytes([OP_EQUALVERIFY])
            + _push(recipient_key) + bytes([OP_CHECKSIG])
            + bytes([OP_ELSE]) + _push(scriptnum.encode(timeout))
            + bytes([OP_CHECKLOCKTIMEVERIFY, OP_DROP])
            + _push(sender_key) + bytes([OP_CHECKSIG])
            + bytes([OP_ENDIF]))


def parse_htlc(script):
    """Read an HTLC. Returns (secret_hash, recipient_key, sender_key, timeout), or None.

    Exactly one reading: the layout is fixed, and anything else is refused
    rather than half-read.
    """
    script = bytes(script)
    try:
        off = 0
        if script[off] != OP_IF:
            return None
        off += 1
        if script[off] != OP_SHA256:
            return None
        off += 1
        n = script[off]
        off += 1
        secret_hash = script[off:off + n]
        off += n
        if len(secret_hash) != 32 or script[off] != OP_EQUALVERIFY:
            return None
        off += 1
        n = script[off]
        off += 1
        recipient = script[off:off + n]
        off += n
        if len(recipient) != 32 or script[off] != OP_CHECKSIG:
            return None
        off += 1
        if script[off] != OP_ELSE:
            return None
        off += 1
        n = script[off]
        off += 1
        raw_timeout = script[off:off + n]
        off += n
        timeout = _decode_num(raw_timeout)
        if script[off] != OP_CHECKLOCKTIMEVERIFY or script[off + 1] != OP_DROP:
            return None
        off += 2
        n = script[off]
        off += 1
        sender = script[off:off + n]
        off += n
        if len(sender) != 32 or script[off] != OP_CHECKSIG:
            return None
        off += 1
        if script[off] != OP_ENDIF or off + 1 != len(script):
            return None
    except IndexError:
        return None
    return secret_hash, recipient, sender, timeout


def _decode_num(data):
    if not data:
        return 0
    value = int.from_bytes(data, "little")
    negative = data[-1] & 0x80
    if negative:
        value &= ~(0x80 << (8 * (len(data) - 1)))
    return -value if negative else value


def sha256(secret):
    """The secret hash an HTLC commits to."""
    return hashlib.sha256(bytes(secret)).digest()


def claim_witness(signature, secret, script, control_block):
    """The witness stack that takes the claim path: [sig, secret, 1, script, control].

    The 1 is the OP_IF branch selector, and it is on top of the stack when the
    script starts, so the branch is decided before anything else runs.
    """
    return [bytes(signature), bytes(secret), b"\x01", bytes(script), bytes(control_block)]


def refund_witness(signature, script, control_block):
    """The witness stack that takes the refund path: [sig, 0, script, control].

    The empty push is the OP_ELSE selector (OP_0), and the transaction's
    nLockTime must be at (or past) the script's timeout for CLTV to pass.
    """
    return [bytes(signature), b"", bytes(script), bytes(control_block)]
