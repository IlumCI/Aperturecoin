# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Pipeline stages: the layer-range split and its boundary commitments.

The C++ twin is src/model/stage.{h,cpp}; the two must produce the same roots
for the same activations, and test/test_stage.py pins the values both sides
must reproduce (doc/pouw-v3.md, "Stages").
"""

import struct

import numpy as np

from . import apm

BOUNDARY_TAG = b"ApertureBoundary/v1"


def split_stages(layers, stages):
    """The balanced split of `layers` layers into `stages` contiguous ranges."""
    assert stages > 0
    return [((i * layers) // stages, ((i + 1) * layers) // stages) for i in range(stages)]


def hash_boundary(x):
    """BLAKE3("ApertureBoundary/v1" || rows || cols || x LE), x a (rows, cols) block."""
    x = np.ascontiguousarray(x, dtype="<i8")
    h = apm._blake3(BOUNDARY_TAG)
    h.update(struct.pack("<QQ", x.shape[0], x.shape[1]))
    h.update(x.tobytes())
    return h.digest()


def run_stage(model, stage, x):
    """Run one stage over x. Returns (x_after, input_root, output_root)."""
    first, last = stage
    assert 0 <= first <= last <= model.c["num_hidden_layers"]
    inp = hash_boundary(x)
    for i in range(first, last):
        x, _cache = model._layer_fwd(x, i)
    return x, inp, hash_boundary(x)


def run_stages(model, stages, x):
    """Run a plan in order. Returns (x_after, [(stage, input_root, output_root)])."""
    assert stages and stages[0][0] == 0
    out = []
    prev = None
    for i, st in enumerate(stages):
        x, inp, op = run_stage(model, st, x)
        if i:
            assert st[0] == stages[i - 1][1], "stage plan has a gap or an overlap"
            assert inp == prev, "stage hand-off does not match the previous stage"
        prev = op
        out.append((st, inp, op))
    assert stages[-1][1] == model.c["num_hidden_layers"], "stage plan does not reach the last layer"
    return x, out


def verify_stage(model, stage, x, claimed_input, claimed_output):
    """Whether the stage's work, rerun from x, is the claimed work."""
    if hash_boundary(x) != claimed_input:
        return False
    _, _inp, op = run_stage(model, stage, np.array(x, copy=True))
    return op == claimed_output
