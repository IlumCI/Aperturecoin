#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""ApertureMatMul v3 in pure Python (doc/pouw-v3.md).

An independent implementation of the v3 proof of work's ticket machinery and
of the spec and batch encodings, used by the functional tests.

The v3 ticket is the v2 ticket over a different panel: the panel is the
model's *activation* panel, recomputed by the node from the training's
forward pass over the block's batch, so a test miner that fabricates a panel
produces a block the node refuses.

The round's model is the tiny decoder model (seed=1), whose weights are read
straight from its BLAKE3 stream, exactly as the v2 helper does for the tiny
embedding model.
"""

import struct

from .blake3 import blake3

GROUP = 256
QMAX = 95
SEED_TAG = b"ApertureMatMul/v3/seed"
NOISE_TAG = b"ApertureMatMul/v3/noise"
SPEC_TAG = b"AperturePoWSpec/v1"
BATCH_TAG = b"AperturePoWBatch/v1"
STAGE_RECORD_TAG = b"AperturePoWStage/v1"
EL, ER, FL, FR = 0, 1, 2, 3

# tiny_decoder_model(seed=1): H, L, NH, KV, D, FF, V = 256, 2, 2, 1, 128, 768, 257
_H, _L, _NH, _KV, _D, _FF, _V = 256, 2, 2, 1, 128, 768, 257
_SHAPES = [(_NH * _D, _H), (_KV * _D, _H), (_KV * _D, _H), (_H, _NH * _D), (_FF, _H), (_FF, _H), (_H, _FF)]


def tiny_decoder_op(op, seed=1):
    """(d_in, d_out, weights row-major d_out x d_in) of a tiny-decoder weight matmul.

    The decoder model's stream is the tiny model's with the decoder head
    appended and the profiles' scales differing, so the offsets are the tiny
    model's up to the last layer's projections.

    The op index is the model's own: the projections in layer-major order,
    seven per layer. The decoder head is not an op of the model's list, so
    the op indices run to layers * 7 - 1.
    """
    xof = b"ApertureTinyDecoder/v1" + struct.pack("<I", seed)
    # The embedding table's weights and scale, then the per-layer norms and
    # the seven projections, exactly as the C++ fixture lays them out.
    off = _V * _H + 4 * _V
    for layer in range(_L):
        off += 4 * (_H + _H + _D + _D)
        for p, (dout, din) in enumerate(_SHAPES):
            if layer * 7 + p == op:
                raw = blake3(xof, dout * din, off)
                return din, dout, [(b % (2 * QMAX + 1)) - QMAX for b in raw]
            off += dout * din + 4 * dout
    raise ValueError("op out of range")


def seed(header80, spec_root):
    """The v3 sigma: the seed commits to the epoch's spec."""
    return blake3(SEED_TAG + header80 + spec_root)


def noise(sigma, op, factor, offset, length):
    raw = blake3(NOISE_TAG + sigma + struct.pack("<HB", op, factor), length, offset)
    return [(b % 3) - 1 for b in raw]


def fold(p):
    lanes = [0, 0, 0, 0]
    for k, v in enumerate(p):
        x = (v & 0xffffffff) ^ k
        y = ((x ^ (x >> 15)) * 0x2c1b3c6d) & 0xffffffff
        m = y ^ (y >> 12)
        rot = k % 32
        m = ((m << rot) | (m >> (32 - rot))) & 0xffffffff if rot else m
        lanes[k % 4] = (lanes[k % 4] + m) & 0xffffffff
    return struct.pack("<4I", *lanes)


def ticket_pow(sigma, r, op, op_desc, i, j, s, panel):
    """pow hash (int, little-endian) of ticket (op, i, j, s) over an r x r int8 panel.

    The ticket's K-width equals the noise rank r (KW: block size = rank).
    """
    din, dout, w = op_desc
    el = noise(sigma, op, EL, i * r * r, r * r)
    er = sum((noise(sigma, op, ER, k * din + s * r, r) for k in range(r)), [])
    fl = noise(sigma, op, FL, s * r * r, r * r)
    fr = sum((noise(sigma, op, FR, k * dout + j * r, r) for k in range(r)), [])
    ap = [[panel[a * r + c] + sum(el[a * r + k] * er[k * r + c] for k in range(r)) for c in range(r)] for a in range(r)]
    wp = [[w[(j * r + c) * din + s * r + k] + sum(fl[k * r + q] * fr[q * r + c] for q in range(r)) for c in range(r)] for k in range(r)]
    p = []
    for a in range(r):
        for c in range(r):
            p.append(sum(ap[a][k] * wp[k][c] for k in range(r)))
    digest = fold([v if v >= 0 else v + (1 << 32) for v in p])
    h = blake3(sigma + struct.pack("<4H", op, i, j, s) + digest)
    return int.from_bytes(h, "little")


def target_from_bits(bits):
    exp, mant = bits >> 24, bits & 0x7fffff
    return mant << (8 * (exp - 3)) if exp >= 3 else mant >> (8 * (3 - exp))


def spec_encode(corpus_root, weights_root, seed_bytes, corpus_len, batch_size,
                lr_q16, beta1_q16, beta2_q16, eps_q16, stage_order=(0,)):
    """The spec's canonical encoding: the bytes the commitment is a hash of."""
    out = bytearray(SPEC_TAG)
    out += corpus_root
    out += weights_root
    out += seed_bytes
    out += struct.pack("<Q", corpus_len)
    out += struct.pack("<I", batch_size)
    out += struct.pack("<Q", lr_q16 & 0xFFFFFFFFFFFFFFFF)
    out += struct.pack("<Q", beta1_q16 & 0xFFFFFFFFFFFFFFFF)
    out += struct.pack("<Q", beta2_q16 & 0xFFFFFFFFFFFFFFFF)
    out += struct.pack("<Q", eps_q16 & 0xFFFFFFFFFFFFFFFF)
    # The epoch's pipeline: the stage count and the walk.
    out += struct.pack("<I", len(stage_order))
    for s in stage_order:
        out += struct.pack("<I", s)
    return bytes(out)


def spec_commitment(corpus_root, weights_root, seed_bytes, corpus_len, batch_size,
                    lr_q16, beta1_q16, beta2_q16, eps_q16, stage_order=(0,)):
    return blake3(spec_encode(corpus_root, weights_root, seed_bytes, corpus_len, batch_size,
                              lr_q16, beta1_q16, beta2_q16, eps_q16, stage_order))


def stage_record_encode(index, input_root, output_root):
    """The stage record's canonical encoding: the index and the two roots."""
    return STAGE_RECORD_TAG + struct.pack("<I", index) + input_root + output_root


def stage_index_for_height(height, stage_order):
    """The stage a height's block publishes: the order walked cyclically."""
    return stage_order[height % len(stage_order)]


def plan_stages(layers, stages):
    """The epoch's plan: the balanced split of the model's layers.

    Every stage is non-empty, so a stage count above the layer count is not a
    plan (the node's PlanStages refuses it too).
    """
    plan = [(i * layers // stages, (i + 1) * layers // stages) for i in range(stages)]
    if any(first == last for first, last in plan):
        return []
    return plan


def batch_encode(entries):
    """The batch's canonical encoding: the sequences and their proofs.

    entries: [(index, ids, proof)], where proof is the list of 32-byte
    sibling hashes.
    """
    out = bytearray(BATCH_TAG)
    out += struct.pack("<I", len(entries))
    for index, ids, proof in entries:
        out += struct.pack("<Q", index)
        out += struct.pack("<I", len(ids))
        for i in ids:
            out += struct.pack("<I", i)
        out += struct.pack("<I", len(proof))
        for level in proof:
            out += level
    return bytes(out)


CORPUS_LEAF_TAG = b"ApertureCorpusLeaf/v1"
CORPUS_NODE_TAG = b"ApertureCorpusNode/v1"


def corpus_leaf(sequence):
    """The leaf hash of one sequence: the tag, the length and the ids."""
    data = bytearray(CORPUS_LEAF_TAG)
    data += struct.pack("<I", len(sequence))
    for tid in sequence:
        data += struct.pack("<I", tid)
    return blake3(bytes(data))


def corpus_node(left, right):
    """The hash of a pair of nodes."""
    return blake3(CORPUS_NODE_TAG + left + right)


def corpus_encoding(sequences):
    """The corpus's canonical encoding: the tag, the count, then each
    sequence's length and its token ids. Every field is fixed width, so the
    encoding has exactly one reading."""
    out = bytearray(b"ApertureCorpus/v1")
    out += struct.pack("<I", len(sequences))
    for seq in sequences:
        out += struct.pack("<I", len(seq))
        for tid in seq:
            out += struct.pack("<I", tid)
    return bytes(out)


def corpus_leaves(sequences):
    """The corpus's leaves, padded to a power of two with the zero hash."""
    leaves = [corpus_leaf(s) for s in sequences]
    size = 1
    while size < len(leaves):
        size <<= 1
    leaves.extend([bytes(32)] * (size - len(leaves)))
    return leaves


def corpus_commitment(sequences):
    """The corpus's Merkle root: what the spec commits to."""
    level = corpus_leaves(sequences)
    if not level:
        return bytes(32)
    while len(level) > 1:
        level = [corpus_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def corpus_proof(sequences, index):
    """The membership proof of one sequence: the sibling hash at each level."""
    level = corpus_leaves(sequences)
    if index >= len(sequences):
        return []
    pos = index
    proof = []
    while len(level) > 1:
        parent = pos // 2
        sibling = parent * 2 + 1 if pos % 2 == 0 else parent * 2
        proof.append(level[sibling])
        level = [corpus_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        pos = parent
    return proof


def batch_window(base, count, corpus_len):
    """The corpus window a block's batch is: the count sequences from base.

    The window wraps at the corpus's end, so the indices are not
    necessarily increasing.
    """
    if count == 0 or corpus_len == 0:
        return []
    return [(base + i) % corpus_len for i in range(count)]


ROUND_TAG = b"ApertureRound/v1"


def round_inputs_encode(corpus_root, seed, incumbent_root, incumbent_result,
                        lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions, margin_q16):
    """A round's inputs, in their canonical encoding.

    Every field is fixed width, so the encoding has exactly one reading: the
    tag, the four roots, the four optimizer's constants, the repetitions and
    the margin. The commitments are signed, so the two constants are written
    as they are stored.
    """
    out = bytearray(ROUND_TAG)
    out += corpus_root
    out += seed
    out += incumbent_root
    out += incumbent_result
    out += struct.pack("<q", lr_q16)
    out += struct.pack("<q", beta1_q16)
    out += struct.pack("<q", beta2_q16)
    out += struct.pack("<q", eps_q16)
    out += struct.pack("<I", repetitions)
    out += struct.pack("<q", margin_q16)
    return bytes(out)


def round_inputs_commitment(corpus_root, seed, incumbent_root, incumbent_result,
                            lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions, margin_q16):
    """The inputs' commitment: what the round is committed to."""
    return blake3(round_inputs_encode(corpus_root, seed, incumbent_root, incumbent_result,
                                      lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions, margin_q16))


def round_weights_root(profile, matrices):
    """The hash of a round's trained matrices.

    matrices: [(name, rows, cols, exps, q)], where exps and q are the
    per-row scale exponents and the row-major int8 weights.
    """
    h = blake3()
    h.update(b"ApertureRoundWeights/v1")
    h.update(profile.encode())
    for name, rows, cols, exps, q in matrices:
        h.update(name.encode())
        h.update(struct.pack("<I", rows))
        h.update(struct.pack("<I", cols))
        for e in exps:
            h.update(struct.pack("<q", int(e)))
        for v in q:
            h.update(struct.pack("<b", int(v)))
    return h.digest()


def ser_extension(spec_root, op, i, j, s, panel):
    """The v3 header extension: spec_root, op, i, j, s, panel."""
    from .messages import ser_compact_size
    return spec_root + struct.pack("<4H", op, i, j, s) + ser_compact_size(len(panel)) + bytes(v & 0xff for v in panel)
