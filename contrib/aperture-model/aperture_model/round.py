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

import numpy as np

from . import intops as I
from .optim import FixedPointOptimizer

# The matrices a round trains, in the profile's order: every layer's seven
# projections, then the decoder head. The embedding is not among them: its
# scale is an activation scale and not the power of two the optimizer's rule
# speaks.
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _matrix_names(model):
    """The names of the matrices a round trains, in the profile's order."""
    names = []
    for l in range(model.c["num_hidden_layers"]):
        for p in PROJ:
            names.append("layers.%u.%s" % (l, p))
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
        if not model.exponent_scales:
            raise ValueError("a round trains the v1 profile's weight scales")
        out.append((name, q.shape[0], q.shape[1], exps, q.reshape(-1)))
    return out


def set_matrix(model, name, q, exps, shape):
    """Put a trained matrix back into the model, so the next step sees it."""
    q_name, s_name = _tensor_names(name)
    model.t[q_name] = np.asarray(q, dtype=np.int8).reshape(shape)
    model.t[s_name] = np.asarray(exps, dtype=np.int64)
    # The cached weights are the ones that were loaded, so they are stale.
    model._wcache.pop(name, None)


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
