# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The proof of work's panel, recomputed from the model's forward pass.

The v2 proof of work checks a ticket against the miner's *word* for the
activation panel. Nothing checks that the panel is an activation of anything,
so the work a miner does need not be the model's work at all.

v3 closes it by making the panel a *function* of the spec: the batch of
corpus sequences is pinned by the height, and the panel is cut from the
model's forward pass over that batch. A Pearl-style miner cannot produce a
valid ticket, because the panel it would need is an activation panel of this
model on this corpus, and the node recomputes it rather than believing it.

This is the second implementation of the panel: the C++ one is
`src/model/powv3.cpp`, and the two have to agree byte for byte.

Run: python3 test/test_powv3.py
"""

import numpy as np


def batch_trace(model, entries):
    """The batch's forward pass: every weight matmul's quantized input.

    entries: the batch's sequences, each a list of token ids, in the batch's
        order.

    The rows of a matmul's activation are the batch's sequences
    concatenated, in the batch's order - the same concatenation the proof of
    work's kernel makes over the block's requests.

    Returns a list of (op, rows, d_in, q): the op is the matmul's index in
    the model, which is the index the ticket names; the rows are the
    positions; the d_in is the width of the activation the matmul consumed;
    the q is the int8 activation, row after row.
    """
    d_ins = model.op_d_ins()
    q = {op: [] for op in range(len(d_ins))}
    rows = {op: 0 for op in range(len(d_ins))}
    for ids in entries:
        for op, r, d_in, one in model.training_trace(ids):
            if op >= len(d_ins):
                raise ValueError("the training forward pass gave an op the model does not have")
            if d_in != d_ins[op]:
                raise ValueError("the activation's width is not the op's width")
            q[op].append(one)
            rows[op] += r
    out = []
    for op in range(len(d_ins)):
        if not q[op]:
            raise ValueError("the batch is empty")
        out.append((op, rows[op], d_ins[op], np.concatenate(q[op], axis=0)))
    return out


def panel(trace, op, tile_i, span_s, r):
    """The panel the batch's forward pass gives the ticket's op.

    The panel is the r-by-r block of the activation the ticket's weight
    matmul consumed, at the ticket's row tile and K-block.

    The row tile has to be inside the activation's rows. The proof of work's
    kernel pads the rows up to a multiple of the rank, so its last tile
    reaches into the padding - and a panel of zeroes is a panel a miner can
    produce *without running the forward pass at all*. A ticket that names
    such a tile is not a ticket over the model's activation, so it is
    refused rather than recomputed.
    """
    for t_op, rows, d_in, q in trace:
        if t_op != op:
            continue
        if d_in % r != 0:
            return None
        if span_s * r + r > d_in:
            return None
        if tile_i * r + r > rows:
            return None
        out = np.zeros((r, r), dtype=np.int8)
        for x in range(r):
            out[x, :] = q[tile_i * r + x, span_s * r:span_s * r + r]
        return out
    return None


def panel_matches(model, entries, op, tile_i, span_s, r, claimed):
    """Whether the panel a block claims is the one the training gives.

    This is the anti-Pearl check: the block's panel is compared with the
    recomputed one, and a block whose panel is not the model's activation
    panel is rejected.
    """
    d_ins = model.op_d_ins()
    if op >= len(d_ins):
        return False, "the ticket names an op the model does not have"
    try:
        trace = batch_trace(model, entries)
    except ValueError as e:
        return False, "the batch's forward pass failed: %s" % e
    p = panel(trace, op, tile_i, span_s, r)
    if p is None:
        return False, "the ticket names a tile that is not in the activation"
    if len(claimed) != p.size:
        return False, "the panel has the wrong size"
    if not np.array_equal(np.asarray(claimed, dtype=np.int8).reshape(p.shape), p):
        return False, "the panel is not the model's activation panel for this batch"
    return True, ""
