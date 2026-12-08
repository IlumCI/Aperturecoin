# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The evaluator's bond: the script, and the payout commitments.

The bond is a P2WSH over `OP_TRUE` on purpose. The two things that may happen
to it - the owner unbonding after the vesting period, and the chain slashing it
- are chainstate, not script facts, so the script permits any spend and the
node's rule validates every spend of a registered bond (src/research/evaluator.cpp).
"""

import hashlib

OP_0 = 0x00
OP_TRUE = 0x51


def bond_witness_script():
    """The witness script the bond's spenders provide."""
    return bytes([OP_TRUE])


def bond_script():
    """P2WSH over OP_TRUE: the script a registered bond's output must have."""
    return bytes([OP_0, 32]) + hashlib.sha256(bond_witness_script()).digest()


def script_hash(script):
    """BLAKE3 of a script, as an attestation commits to a payout destination."""
    from blake3 import blake3
    return blake3(bytes(script)).digest()
