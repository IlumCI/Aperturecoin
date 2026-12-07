#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The fixed-point optimizer's golden vectors (doc/protocol-model-v3.md).

The optimizer is the last piece the chain's rounds need, and it is part of
the profile: a re-execution from the same spec has to reach the same weights.
So the node's implementation and this one have to agree bit for bit.

The vectors are a few hundred steps of the optimizer on a small quadratic,
with the golden weights at the end. The setup is deliberately small and
explicit - a fixed corpus, a fixed learning rate - so that any
implementation can regenerate it without this file.

The weights are in the model's own convention: int8 counts with a per-row
power-of-two scale, the value being the count times the scale. The row's
largest count stays in (47.5, 95], which is where the profile's
requantization puts it, so the scale stays at one and the values stay
integers.

Run: python3 test/test_optimizer.py
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_model import intops as I  # noqa: E402
from aperture_model.optim import FixedPointOptimizer  # noqa: E402

# The setup: a quadratic, four rows of sixteen weights, and the target.
ROWS = 4
COLS = 16
LR_Q16 = 1024
BETA1_Q16 = 58982      # 0.9
BETA2_Q16 = 58982      # 0.9
EPS_Q16 = 1
STEPS = 200

# The golden weights after STEPS, as the int8 values and the per-row scale
# exponents. The C++ has to reproduce these exactly (src/test/protocolmodel_tests.cpp).
GOLDEN_WEIGHTS = {
    "rows.0.q": "b834b0c14adfdcda2bd54afbfefe1603",
    "rows.1.q": "f95b3d412220e44c04bb4dae5013b3ab",
    "rows.2.q": "fcaec8fd51f147524b13fcffd3fbebc6",
    "rows.3.q": "4cb4a4c346323cc427ebf7b5144d1cce",
    "rows.0.exps": "[0, 0, 0, 0]",
}


# The corpus. It is written out rather than generated, so that the node's
# implementation can reproduce it without this file and without a random
# number generator: the two implementations have to agree on the same
# numbers, and a generator is one more thing they could disagree about.
X = [4, 1, 2, 4, 1, 2, 3, -2, -4, -2, -2, 3, 4, -4, 0, 3]

# The optimum: the row's weights.
W_TRUE = [
    [-77, 61, -84, -53, 68, -41, -31, -46, 47, -52, 82, -10, -5, 0, 15, 10],
    [0, 82, 68, 61, 41, 26, -36, 82, -5, -61, 72, -72, 77, 26, -82, -77],
    [-10, -77, -61, 5, 77, -5, 67, 87, 67, 26, -10, 5, -51, 0, -26, -51],
    [82, -82, -87, -67, 77, 41, 67, -61, 47, -26, 0, -82, 26, 72, 36, -57],
]

# The start: the optimum plus a fixed perturbation, so the loss is not zero
# and the optimizer has something to do.
DELTA = [
    [7, -9, 5, -8, 6, 9, -4, 7, -6, 8, -9, 6, 5, -4, 7, -6],
    [-6, 8, -7, 5, -8, 6, 9, -5, 8, -7, 6, -9, 4, -8, 5, -7],
    [8, -5, 7, -6, 4, -8, 5, -7, 6, -9, 4, -5, 8, -7, 5, -6],
    [-7, 6, -8, 5, -7, 6, -9, 4, -7, 8, -6, 5, -7, 6, -8, 5],
]


def setup():
    """The corpus, the initial weights and the initial exponents."""
    x = np.asarray(X, dtype=np.int64)
    w_true = np.asarray(W_TRUE, dtype=np.int64)
    delta = np.asarray(DELTA, dtype=np.int64)
    y = np.asarray([int(w_true[r] @ x) for r in range(ROWS)], dtype=np.int64)
    w_q = (w_true + delta).astype(np.int64)
    w_exp = np.zeros(ROWS, dtype=np.int64)
    return x, y, w_q, w_exp


def gradient(x, y, w_q, w_exp):
    """The gradient of the quadratic, in the profile's form: int8 and a per-row
    power-of-two exponent."""
    g = np.zeros((ROWS, COLS), dtype=np.int64)
    for r in range(ROWS):
        w = w_q[r].astype(np.int64) * (1 << int(w_exp[r]))
        g[r] = 2 * (int(w @ x) - int(y[r])) * x
    g_exp = np.zeros(ROWS, dtype=np.int64)
    g_q = np.zeros((ROWS, COLS), dtype=np.int64)
    for r in range(ROWS):
        mx = int(np.max(np.abs(g[r])))
        e = 0
        if mx > 0:
            e = mx.bit_length() - 1
            if (1 << e) < mx:
                e += 1
        g_exp[r] = e
        g_q[r] = np.clip(I.rdiv(g[r] * 95, np.int64(1 << e)), -95, 95)
    return g_q, g_exp


def loss(x, y, w_q, w_exp):
    total = 0
    for r in range(ROWS):
        w = w_q[r].astype(np.int64) * (1 << int(w_exp[r]))
        total += int(((w @ x - y[r]) ** 2))
    return total


class OptimizerTest(unittest.TestCase):
    def test_converges(self):
        """The optimizer's whole point is that the loss goes down.

        The floor is the int8 grid: a step smaller than half a count is
        rounded away, so the loss cannot go below the level where the step
        reaches the grid. The learning rate has to be big enough to reach
        it and small enough not to overshoot.
        """
        x, y, w_q, w_exp = setup()
        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(ROWS)
        first = loss(x, y, w_q, w_exp)
        for _ in range(STEPS):
            g_q, g_exp = gradient(x, y, w_q, w_exp)
            w_q, w_exp, state = opt.step(state, w_q, w_exp, g_q, g_exp)
        last = loss(x, y, w_q, w_exp)
        self.assertLess(last, first / 4, "the loss did not go down")

    def test_deterministic(self):
        """Two runs of the same steps reach the same weights."""
        x, y, w_q, w_exp = setup()
        w0, e0 = w_q.copy(), w_exp.copy()
        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(ROWS)
        for _ in range(8):
            g_q, g_exp = gradient(x, y, w_q, w_exp)
            w_q, w_exp, state = opt.step(state, w_q, w_exp, g_q, g_exp)
        again = opt.new_state(ROWS)
        w2, e2 = w0.copy(), e0.copy()
        for _ in range(8):
            g_q, g_exp = gradient(x, y, w2, e2)
            w2, e2, again = opt.step(again, w2, e2, g_q, g_exp)
        self.assertTrue(np.array_equal(w_q, w2))
        self.assertTrue(np.array_equal(w_exp, e2))

    def test_representation_invariant(self):
        """The same weight value stored two ways takes the same step.

        The row's values are the same; only the grid they are stored on
        differs. The optimizer has to reach the same values either way.
        """
        # the values 10, 6, -8, 4, stored on two grids
        w_a = np.asarray([[10, 6, -8, 4]], dtype=np.int64)
        e_a = np.asarray([0], dtype=np.int64)
        w_b = np.asarray([[5, 3, -4, 2]], dtype=np.int64)
        e_b = np.asarray([1], dtype=np.int64)
        self.assertEqual((w_a[0] * (1 << int(e_a[0]))).tolist(),
                         (w_b[0] * (1 << int(e_b[0]))).tolist())
        g_q = np.asarray([[40, -20, 10, 5]], dtype=np.int64)
        g_exp = np.asarray([30], dtype=np.int64)

        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(1)
        n_a, e_a2, _ = opt.step(state, w_a, e_a, g_q, g_exp)
        state = opt.new_state(1)
        n_b, e_b2, _ = opt.step(state, w_b, e_b, g_q, g_exp)

        self.assertEqual(int(e_a2[0]), int(e_b2[0]))
        # the values, on a common scale: the exponent may be negative, so the
        # comparison is done on the integers the values are, times 2^shift.
        shift = max(0, -int(e_a2[0]))
        for k in range(4):
            self.assertEqual(int(n_a[0][k]) * (1 << (int(e_a2[0]) + shift)),
                             int(n_b[0][k]) * (1 << (int(e_b2[0]) + shift)))

    def test_golden(self):
        """The golden weights after STEPS steps."""
        x, y, w_q, w_exp = setup()
        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(ROWS)
        for _ in range(STEPS):
            g_q, g_exp = gradient(x, y, w_q, w_exp)
            w_q, w_exp, state = opt.step(state, w_q, w_exp, g_q, g_exp)
        for r in range(ROWS):
            key = "rows.%d.q" % r
            self.assertEqual(apm_hex(w_q[r]), GOLDEN_WEIGHTS[key], key)
        self.assertEqual(str([int(v) for v in w_exp]), GOLDEN_WEIGHTS["rows.0.exps"])


def apm_hex(values):
    """The values as a hex string, so that a golden vector is readable."""
    return "".join("%02x" % (int(v) & 0xFF) for v in np.asarray(values, dtype=np.int64))


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        x, y, w_q, w_exp = setup()
        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(ROWS)
        for _ in range(STEPS):
            g_q, g_exp = gradient(x, y, w_q, w_exp)
            w_q, w_exp, state = opt.step(state, w_q, w_exp, g_q, g_exp)
        out = {}
        for r in range(ROWS):
            out["rows.%d.q" % r] = apm_hex(w_q[r])
            out["rows.%d.exps" % r] = str([int(v) for v in w_exp])
        print(repr(out))
        print("initial loss", loss(x, y, *setup()[2:]))
    else:
        unittest.main()
