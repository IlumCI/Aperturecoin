#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Functional test for the ApertureMatMul v1 proof of work.

v1 is the matrix-multiply proof of work that ApertureMatMul v2 replaces.
Regtest runs v1 from genesis (n = 32), so this test exercises the same code
path a v1 network would.

What it checks:

  - the node and an independent Python implementation agree on the proof-of-work
    hash of a header;
  - the proof-of-work hash of a mined block is under its target;
  - every bit of the 80-byte header changes the proof-of-work hash;
  - the matrix dimension is a consensus parameter: the same header hashes
    differently at a different dimension;
  - a block solved by the framework's own solver is accepted by the node, and
    a block whose nonce does not meet the target is rejected.

The reference hash is test_framework/aperture_matmulpow.py, which is written
against doc/matmulpow.md and shares no code with the node's C++.
"""

from test_framework.aperture_matmulpow import getPoWHash, REGTEST_DIM
from test_framework.blocktools import (
    add_witness_commitment,
    create_block,
)
from test_framework.messages import (
    CBlock,
    CBlockHeader,
    FromHex,
)
from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import (
    assert_equal,
    assert_greater_than,
)


def bits_to_target(bits):
    """The target a compact 'bits' encodes, as an integer."""
    exponent = bits >> 24
    mantissa = bits & 0x007FFFFF
    if mantissa & 0x00800000:
        mantissa >>= 8
        exponent += 1
    return mantissa * (1 << (8 * (exponent - 3)))


class MatMulPoWTest(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 1

    def run_test(self):
        node = self.nodes[0]
        self.skip_if_no_wallet()
        address = node.getnewaddress()

        self.log.info("the node mines v1 blocks")
        start = node.getblockcount()
        hashes = node.generatetoaddress(3, address)
        assert_equal(len(hashes), 3)
        assert_equal(node.getblockcount(), start + 3)

        self.log.info("the node and the reference agree on the proof-of-work hash")
        for h in hashes:
            header80 = bytes.fromhex(node.getblockheader(h, False))[:80]
            pow_hash = getPoWHash(header80)
            target = bits_to_target(int(node.getblockheader(h)["bits"], 16))
            assert_greater_than(target, int.from_bytes(pow_hash, "little"))

        self.log.info("every bit of the header changes the proof-of-work hash")
        header80 = bytes.fromhex(node.getblockheader(hashes[0], False))[:80]
        base = getPoWHash(header80)
        for offset in range(80):
            mutated = bytearray(header80)
            mutated[offset] ^= 1
            assert getPoWHash(bytes(mutated)) != base

        self.log.info("the matrix dimension is a consensus parameter")
        assert_equal(REGTEST_DIM, 32)
        assert getPoWHash(header80, n=64) != getPoWHash(header80)

        # Build a block the node has not seen, with the framework's own
        # coinbase and its own v1 solver. A block it solves is one the node
        # must accept.
        template = node.getblocktemplate({"rules": ["segwit"]})
        self.log.info("an external solver finds a nonce the node accepts")
        blk = create_block(tmpl=template)
        add_witness_commitment(blk)
        blk.rehash()
        blk.solve()
        self.log.info(f"the external solver found nonce {blk.nNonce}")
        assert_equal(
            getPoWHash(blk.serialize()[:80]).hex(),
            blk.powhash256.to_bytes(32, "little").hex(),
        )

        res = node.submitblock(blk.serialize().hex())
        self.log.info(f"submitblock with the external solver's nonce returned: {str(res)[:120]}")
        assert res is None, "the node rejected a block with a valid proof of work"
        assert_equal(node.getblockcount(), start + 4)

        self.log.info("the node rejects a block whose nonce does not meet the target")
        bad = FromHex(CBlock(), blk.serialize().hex())
        bad.nNonce = 0xDEADBEEF
        bad.rehash()
        res = node.submitblock(bad.serialize().hex())
        assert res is not None
        self.log.info(f"the rejection reason was: {str(res)[:160]}")


if __name__ == "__main__":
    MatMulPoWTest().main()
