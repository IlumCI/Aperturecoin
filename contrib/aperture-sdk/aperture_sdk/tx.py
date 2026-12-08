# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A minimal transaction codec: enough to build and patch a marker output.

The market's markers are multi-push scripts, and a node's `createrawtransaction`
only makes addresses and single data pushes. So a tool builds a transaction with
a placeholder output, has the wallet fund it, and then patches the placeholder's
script - which needs the transaction read and written again.

This is not a wallet and not a validator: it reads and writes the wire format,
and it keeps the witness section so a funded transaction survives a round trip.
"""

import struct


def _read_compact(raw, off):
    n = raw[off]
    off += 1
    if n < 0xfd:
        return n, off
    if n == 0xfd:
        return struct.unpack_from("<H", raw, off)[0], off + 2
    if n == 0xfe:
        return struct.unpack_from("<I", raw, off)[0], off + 4
    return struct.unpack_from("<Q", raw, off)[0], off + 8


def ser_compact(n):
    if n < 0xfd:
        return bytes([n])
    if n <= 0xffff:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xffffffff:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


class Tx:
    """A transaction: the fields the wire format has, in order."""

    def __init__(self):
        self.version = 1
        self.vin = []       # [txid (32 bytes), vout, scriptSig, sequence]
        self.vout = []      # [value, script]
        self.witness = []   # per input: [items]
        self.locktime = 0

    def effective_value(self):
        return sum(o[0] for o in self.vout)

    def witness(self, index):
        """The witness items of an input, creating the section if needed."""
        while len(self.witness) < len(self.vin):
            self.witness.append([])
        return self.witness[index]


def parse(raw):
    tx = Tx()
    off = 0
    tx.version = struct.unpack_from("<i", raw, off)[0]
    off += 4
    has_witness = raw[off:off + 2] == b"\x00\x01"
    if has_witness:
        off += 2
    nin, off = _read_compact(raw, off)
    for _ in range(nin):
        txid = raw[off:off + 32]
        off += 32
        vout = struct.unpack_from("<I", raw, off)[0]
        off += 4
        n, off = _read_compact(raw, off)
        script = raw[off:off + n]
        off += n
        sequence = struct.unpack_from("<I", raw, off)[0]
        off += 4
        tx.vin.append([txid, vout, script, sequence])
    nout, off = _read_compact(raw, off)
    for _ in range(nout):
        value = struct.unpack_from("<q", raw, off)[0]
        off += 8
        n, off = _read_compact(raw, off)
        tx.vout.append([value, raw[off:off + n]])
        off += n
    if has_witness:
        for _ in range(nin):
            n, off = _read_compact(raw, off)
            items = []
            for _ in range(n):
                k, off = _read_compact(raw, off)
                items.append(raw[off:off + k])
                off += k
            tx.witness.append(items)
    tx.locktime = struct.unpack_from("<I", raw, off)[0]
    off += 4
    if off != len(raw):
        raise ValueError("trailing bytes in the transaction")
    return tx


def serialize(tx):
    has_witness = any(tx.witness)
    out = struct.pack("<i", tx.version)
    if has_witness:
        out += b"\x00\x01"
    out += ser_compact(len(tx.vin))
    for txid, vout, script, sequence in tx.vin:
        out += txid + struct.pack("<I", vout) + ser_compact(len(script)) + script + struct.pack("<I", sequence)
    out += ser_compact(len(tx.vout))
    for value, script in tx.vout:
        out += struct.pack("<q", value) + ser_compact(len(script)) + script
    if has_witness:
        for i in range(len(tx.vin)):
            items = tx.witness[i] if i < len(tx.witness) else []
            out += ser_compact(len(items))
            for item in items:
                out += ser_compact(len(item)) + item
    out += struct.pack("<I", tx.locktime)
    return out
