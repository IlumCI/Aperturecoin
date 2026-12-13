# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A round's re-execution (doc/research-market.md, "The round's own
determinism").

The committee does not trust the submitter's numbers: it re-executes the
round and compares the weights it gets with the ones the submitter claims.
For that comparison to be a byte comparison, the round's steps have to be
pinned, and they are:

- a step is the corpus's sequences in the corpus's order, one optimizer step
  per sequence: the sequence's forward and backward pass give the gradient,
  and the gradient gives one optimizer step;
- a round runs `repetitions` passes over the corpus;
- the optimizer's state belongs to the round, from its first step.

This is the second implementation of the round: the C++ one is in
`src/model/round.cpp`, and the two have to reach the same weights from the
same incumbent and the same corpus. The optimizer's two implementations
already agree bit for bit, and the round's loop is where the two could
still disagree.
"""

import struct

import numpy as np

from . import intops as I
from .apm import blake3_bytes
from .optim import FixedPointOptimizer

# The matrices a round trains, in the profile's order: every layer's seven
# projections, then the decoder head. The embedding is not among them: its
# scale is an activation scale and not the power of two the optimizer's rule
# speaks.
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _matrix_names(model):
    """The names of the matrices a round trains, in the profile's order.

    The node's order (IntModel::Init): each layer's attention half - four
    matmuls for a softmax layer, seven for a linear-attention one - then the
    feed-forward block, and the decoder head last.
    """
    names = []
    E = model.c.get("num_experts", 0)
    for l in range(model.c["num_hidden_layers"]):
        if model.is_linear_layer(l):
            names.extend("layers.%u.%s" % (l, p) for p in
                         ("q_proj", "k_proj", "v_proj", "z_proj", "b_proj", "a_proj", "o_proj"))
        else:
            names.extend("layers.%u.%s" % (l, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj"))
        if E > 1:
            names.append("layers.%u.router" % l)
            for e in range(E):
                names.extend("layers.%u.experts.%u.%s" % (l, e, p) for p in
                             ("gate_proj", "up_proj", "down_proj"))
            if model.c.get("shared_expert_intermediate_size", 0) > 0:
                if model.c.get("shared_expert_gate", 0):
                    names.append("layers.%u.shared_gate" % l)
                names.extend("layers.%u.shared_expert.%s" % (l, p) for p in
                             ("gate_proj", "up_proj", "down_proj"))
        else:
            names.extend("layers.%u.%s" % (l, p) for p in ("gate_proj", "up_proj", "down_proj"))
    names.append("lm_head")
    return names


def _tensor_names(name):
    """The tensors a matrix is stored in."""
    if name == "lm_head":
        return "lm_head.weight", "lm_head.scale"
    return name + ".q", name + ".s"


def matrices(model):
    """The matrices a round trains, as (name, rows, cols, exps, q).

    The scale exponents are the ones the profile stores: under the v1
    profile the weight scale is a power of two and its exponent is what is
    stored. The weights are flat, in the row-major order the model's tensors
    are in, which is the order the result's hash covers.
    """
    out = []
    for name in _matrix_names(model):
        q_name, s_name = _tensor_names(name)
        q = np.asarray(model.t[q_name], dtype=np.int64)
        exps = np.asarray(model.t[s_name], dtype=np.int64)
        out.append((name, q.shape[0], q.shape[1], exps, q.reshape(-1)))
    return out


def set_matrix(model, name, q, exps, shape):
    """Put a trained matrix back into the model, so the next step sees it."""
    q_name, s_name = _tensor_names(name)
    model.t[q_name] = np.asarray(q, dtype=np.int8).reshape(shape)
    model.t[s_name] = np.asarray(exps, dtype=np.int64)
    # The cached weights are the ones that were loaded, so they are stale.
    model._wcache.pop(name, None)


CORPUS_TAG = b"ApertureCorpus/v1"
CORPUS_LEAF_TAG = b"ApertureCorpusLeaf/v1"
CORPUS_NODE_TAG = b"ApertureCorpusNode/v1"


def corpus_encode(sequences):
    """The corpus's canonical encoding: the tag, the count, then each
    sequence's length and its token ids. Every field is fixed width, so the
    encoding has exactly one reading (`src/model/round.cpp`, `Corpus::Encode`).
    """
    out = bytearray(CORPUS_TAG)
    out += struct.pack("<I", len(sequences))
    for seq in sequences:
        out += struct.pack("<I", len(seq))
        for tid in seq:
            out += struct.pack("<I", tid)
    return bytes(out)


def corpus_decode(encoding):
    """Read a canonical encoding. Raises ValueError if it is not one of ours."""
    tag = CORPUS_TAG
    if encoding[:len(tag)] != tag:
        raise ValueError("not a corpus encoding")
    off = len(tag)
    (count,) = struct.unpack_from("<I", encoding, off)
    off += 4
    sequences = []
    for _ in range(count):
        (n,) = struct.unpack_from("<I", encoding, off)
        off += 4
        seq = list(struct.unpack_from("<%dI" % n, encoding, off))
        off += 4 * n
        sequences.append([int(t) for t in seq])
    if off != len(encoding):
        raise ValueError("trailing bytes in the corpus encoding")
    return sequences


def corpus_leaves(sequences):
    """The corpus's leaves, padded to a power of two with the zero hash."""
    leaves = []
    for seq in sequences:
        data = bytearray(CORPUS_LEAF_TAG)
        data += struct.pack("<I", len(seq))
        for tid in seq:
            data += struct.pack("<I", tid)
        leaves.append(blake3_bytes(bytes(data)))
    size = 1
    while size < len(leaves):
        size <<= 1
    leaves.extend([bytes(32)] * (size - len(leaves)))
    return leaves


def corpus_root(sequences):
    """The corpus's Merkle root: what the spec commits to (`Corpus::Commitment`)."""
    level = corpus_leaves(sequences)
    if not level:
        return bytes(32)
    while len(level) > 1:
        level = [blake3_bytes(CORPUS_NODE_TAG, level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def corpus_proof(sequences, index):
    """The membership proof of one sequence: the sibling at each level."""
    level = corpus_leaves(sequences)
    if index >= len(sequences):
        return []
    proof = []
    pos = index
    while len(level) > 1:
        parent = pos // 2
        sibling = parent * 2 + 1 if pos % 2 == 0 else parent * 2
        proof.append(level[sibling])
        level = [blake3_bytes(CORPUS_NODE_TAG, level[i], level[i + 1]) for i in range(0, len(level), 2)]
        pos = parent
    return proof


def tiny_corpus():
    """The tiny corpus: the fixture for regtest and the test vectors.

    The real corpus is off chain and content addressed (doc/pouw-v3.md), so
    the epoch's root is a consensus parameter and the corpus itself is
    fetched by that root. A test network needs one to exist, so the node
    carries a small built-in one: eight sequences of nine tokens, the token
    ids running from one to seventy-two.

    The node's counterpart is `intmodel::BuildTinyCorpus`, and the two have
    to agree on the root, since the root is what the spec commits to.
    """
    return [list(range(1 + 9 * s, 10 + 9 * s)) for s in range(8)]


def run_round(model, sequences, lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions):
    """Re-execute the round: the trained matrices, in the profile's order.

    The model is trained in place.
    """
    names = _matrix_names(model)
    opt = FixedPointOptimizer(lr_q16, beta1_q16, beta2_q16, eps_q16)
    states = [opt.new_state(rows) for (_, rows, _, _, _) in matrices(model)]
    grads_by_name = {}

    for _ in range(repetitions):
        for seq in sequences:
            ids = [int(t) for t in seq]
            if len(ids) < 2:
                raise ValueError("the corpus has a sequence that is too short to train on")
            # The targets: the token that follows each one. The last token
            # is only a target, so its own target is never read.
            targets = ids[1:] + [0]
            grads = model.backward(ids, targets)
            for name, g in grads.items():
                grads_by_name[name] = g
            for i, name in enumerate(names):
                g = grads_by_name.get(name)
                if g is None:
                    raise ValueError("the backward pass gave no gradient for " + name)
                g_q, g_exp = g
                _, rows, cols, exps, q = matrices(model)[i]
                nq, ne, states[i] = opt.step(states[i], q.reshape(rows, cols), exps, g_q, g_exp)
                set_matrix(model, name, nq.reshape(-1), ne, (rows, cols))

    return matrices(model)
