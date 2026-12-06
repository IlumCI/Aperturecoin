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
explicit - a fixed seed, a fixed corpus, a fixed learning rate - so that any
implementation can regenerate it without this file.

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
LR_Q16 = 4096
BETA1_Q16 = 58982      # 0.9
BETA2_Q16 = 58982      # 0.9
EPS_Q16 = 1
STEPS = 200

# The golden weights after STEPS, as the int8 values and the per-row scale
# exponents. The C++ has to reproduce these exactly (src/test/protocolmodel_tests.cpp).
GOLDEN_WEIGHTS = {
    "ee37dfee37dfe6ca1eca29e6eeef3045": "ea36ddea36dde4c416c423e4eae73043",
    "fe2f2f2e2f2fcf32d9d332cf2e38d1cf": "fc2f2f2c2f2fce33d7d433ce2c36d1ce",
    "e1d5d94034d93b2e282ecf3be1f8d1dc": "e0d5d83e33d83c2a252acc3ce0f5d0dc",
    "32d1d2d3303132d02ed0ffd3322e30d3": "34d2d3d5313232d02ed0ffd3342e30d3",
    "rows.0.exps": "[1, 1, 1, 1]",
}


# The corpus. It is written out rather than generated, so that the node's
# implementation can reproduce it without this file and without a random
# number generator: the two implementations have to agree on the same
# numbers, and a generator is one more thing they could disagree about.
X = [4, 1, 2, 4, 1, 2, 3, -2, -4, -2, -2, 3, 4, -4, 0, 3]
W_TRUE = [
    [-15, 12, -16, -1, 13, -8, -6, -9, 9, -10, 20, -2, -1, 0, 3, 2],
    [0, 20, 13, 12, 8, 5, -7, 20, -1, -12, 14, -14, 15, 5, -16, -19],
    [-2, -19, -15, 1, 19, -1, 13, 17, 13, 5, -2, 1, -10, 0, -5, -10],
    [20, -20, -17, -13, 19, 8, 16, -12, 9, -5, 0, -20, 5, 14, 7, -14],
]
Y = [-147, -8, -156, -83]


def setup():
    """The corpus, the initial weights and the initial exponents."""
    x = np.asarray(X, dtype=np.int64)
    w_true = np.asarray(W_TRUE, dtype=np.int64)
    y = np.asarray(Y, dtype=np.int64)
    # The initial weights: the true ones, quantized to int8 with a per-row
    # power-of-two scale, which is how the profile stores them.
    w_q = np.zeros((ROWS, COLS), dtype=np.int64)
    w_exp = np.zeros(ROWS, dtype=np.int64)
    for r in range(ROWS):
        mx = int(np.max(np.abs(w_true[r])))
        e = 0
        while mx > 95 * (1 << e):
            e += 1
        w_exp[r] = e
        w_q[r] = np.clip(I.rdiv(w_true[r] * 95, np.int64(1 << e)), -95, 95)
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
        scale = 1 << e
        g_q[r] = np.clip(I.rdiv(g[r] * 95, np.int64(scale)), -95, 95)
    return g_q, g_exp


def loss(x, y, w_q, w_exp):
    total = 0
    for r in range(ROWS):
        w = w_q[r].astype(np.int64) * (1 << int(w_exp[r]))
        total += int(((w @ x - y[r]) ** 2))
    return total


class OptimizerTest(unittest.TestCase):
    def test_converges(self):
        """The optimizer's whole point is that the loss goes down."""
        x, y, w_q, w_exp = setup()
        opt = FixedPointOptimizer(LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        state = opt.new_state(ROWS)
        first = loss(x, y, w_q, w_exp)
        for _ in range(STEPS):
            g_q, g_exp = gradient(x, y, w_q, w_exp)
            w_q, w_exp, state = opt.step(state, w_q, w_exp, g_q, g_exp)
        last = loss(x, y, w_q, w_exp)
        self.assertLess(last, first / 1000, "the loss did not go down")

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
