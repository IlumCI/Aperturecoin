#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The Gated DeltaNet layer's integer reference (doc/protocol-model-v3.md).

Every integer function is checked against the real-valued function it
approximates, and the recurrence is checked against the paper's float form.
The exact values are pinned by the golden vectors the C++ twin will share; a
tolerance test cannot replace that, but it does catch a wrong equation, which
a golden alone would not (a golden pins whatever the first implementation
computed).

Run: python3 test/test_deltanet.py
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_model import deltanet as D  # noqa: E402
from aperture_model import intops as I  # noqa: E402

ONE = I.ONE


def float_delta_rule(q, k, v, alpha, beta, state=None):
    """The paper's recurrence in float64, the same shapes as D.delta_rule."""
    q = q.astype(np.float64) / ONE
    k = k.astype(np.float64) / ONE
    v = v.astype(np.float64) / ONE
    alpha = alpha.astype(np.float64) / ONE
    beta = beta.astype(np.float64) / ONE
    T, nk, dk = k.shape
    nv, dv = v.shape[1], v.shape[2]
    r = nv // nk
    scale = 1.0 / math.sqrt(dk)
    S = np.zeros((nv, dv, dk)) if state is None else state.astype(np.float64) / ONE
    o = np.zeros((T, nv, dv))
    for t in range(T):
        for h in range(nv):
            kh = h // r
            S[h] = alpha[t, h] * S[h]
            kv = S[h] @ k[t, kh]
            delta = (v[t, h] - kv) * beta[t, h]
            S[h] += np.outer(delta, k[t, kh])
            o[t, h] = scale * (S[h] @ q[t, kh])
    return o, S


class LogTest(unittest.TestCase):
    def test_ilog_matches_float(self):
        ys = np.arange(ONE, 2 * ONE + 1, 37, dtype=np.int64)
        got = D.ilog(ys)
        want = np.log(ys / ONE) * ONE
        self.assertLessEqual(np.max(np.abs(got - want)), 8)
        self.assertEqual(int(D.ilog(np.int64(ONE))), 0)

    def test_ilog_refuses_outside_its_range(self):
        with self.assertRaises(AssertionError):
            D.ilog(np.int64(ONE - 1))
        with self.assertRaises(AssertionError):
            D.ilog(np.int64(2 * ONE + 1))

    def test_softplus_matches_float(self):
        xs = np.arange(-10 * ONE, 10 * ONE + 1, 293, dtype=np.int64)
        got = D.softplus(xs)
        want = np.log1p(np.exp(xs.astype(np.float64) / ONE)) * ONE
        # The profile's exp is a polynomial with about 2^-12 relative error,
        # so softplus inherits it; ilog itself is much closer.
        self.assertLessEqual(np.max(np.abs(got - want)), 100)
        # Large positive x is x plus a vanishing correction.
        self.assertLessEqual(abs(int(D.softplus(np.int64(10 * ONE))) - 10 * ONE), 2)


class NormTest(unittest.TestCase):
    def test_l2norm(self):
        rng = np.random.default_rng(7)
        x = rng.integers(-4 * ONE, 4 * ONE, size=(5, 6)).astype(np.int64)
        got = D.l2norm(x)
        n = np.sqrt(np.sum((x / ONE) ** 2, axis=-1, keepdims=True))
        want = x / ONE / n * ONE
        self.assertLessEqual(np.max(np.abs(got - want)), 8)
        # A zero row is zero, not a division by zero.
        self.assertTrue(np.all(D.l2norm(np.zeros((1, 6), dtype=np.int64)) == 0))

    def test_l2norm_is_scale_covariant_within_a_bit(self):
        # Doubling the row doubles the norm, so the normalized row is the
        # same to within the rounding of the shift.
        x = np.array([[3 * ONE, -5 * ONE, 7 * ONE]], dtype=np.int64)
        self.assertLessEqual(np.max(np.abs(D.l2norm(x) - D.l2norm(2 * x))), 2)


class ConvTest(unittest.TestCase):
    def test_conv_matches_float(self):
        rng = np.random.default_rng(11)
        x = rng.integers(-2 * ONE, 2 * ONE, size=(9, 4)).astype(np.int64)
        w = rng.integers(-ONE, ONE, size=(4, 4)).astype(np.int64)
        got = D.conv1d_causal(x, w)
        want = np.zeros_like(got)
        for t in range(x.shape[0]):
            for j in range(w.shape[0]):
                if t - j >= 0:
                    want[t] += w[j] * x[t - j]
        want = np.round(want / ONE).astype(np.int64)
        self.assertLessEqual(np.max(np.abs(got - want)), 1)
        # The first row sees only the first tap: the sequence has no history.
        self.assertTrue(np.array_equal(got[0], I.rdiv(w[0] * x[0], ONE)))


class DeltaRuleTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.T, self.nk, self.nv, self.dk, self.dv = 12, 2, 4, 8, 8
        self.q = self.rng.integers(-ONE, ONE, size=(self.T, self.nk, self.dk)).astype(np.int64)
        self.k = D.l2norm(self.rng.integers(-ONE, ONE, size=(self.T, self.nk, self.dk)).astype(np.int64))
        self.v = self.rng.integers(-2 * ONE, 2 * ONE, size=(self.T, self.nv, self.dv)).astype(np.int64)
        self.alpha = ONE - self.rng.integers(0, ONE // 4, size=(self.T, self.nv)).astype(np.int64)
        self.beta = self.rng.integers(ONE // 4, ONE, size=(self.T, self.nv)).astype(np.int64)

    def test_matches_the_papers_float_form(self):
        o, S = D.delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        of, Sf = float_delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        self.assertLessEqual(np.max(np.abs(o - of * ONE)) / ONE, 0.04)
        self.assertLessEqual(np.max(np.abs(S - Sf * ONE)) / ONE, 0.04)

    def test_a_state_carried_in_is_a_state_carried_out(self):
        # Running the sequence split in two with the state passed on is the
        # same as running it whole - the state is the only history.
        o, S = D.delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        o1, S1 = D.delta_rule(self.q[:5], self.k[:5], self.v[:5], self.alpha[:5], self.beta[:5])
        o2, S2 = D.delta_rule(self.q[5:], self.k[5:], self.v[5:], self.alpha[5:], self.beta[5:], S1)
        self.assertTrue(np.array_equal(np.concatenate([o1, o2]), o))
        self.assertTrue(np.array_equal(S2, S))

    def test_the_delta_rule_writes_a_memory(self):
        # alpha = beta = 1 and a normalized k: after one token the state is
        # v k^T, so reading with q = k gives v back, and writing a new v
        # replaces it - that is what the delta rule is for.
        k = np.array([[[ONE, 0, 0, 0, 0, 0, 0, 0]]], dtype=np.int64)
        q = k.copy()
        v1 = np.array([[[2 * ONE, 0, 0, 0, 0, 0, 0, 0]]], dtype=np.int64)
        v2 = np.array([[[0, 3 * ONE, 0, 0, 0, 0, 0, 0]]], dtype=np.int64)
        one = np.array([[ONE]], dtype=np.int64)
        o1, S = D.delta_rule(q, k, v1, one, one)
        # scale = 1/sqrt(8); the output is scale * v.
        expected = I.rdiv(v1[0, 0] * I.attention_scale(8), ONE)
        self.assertTrue(np.array_equal(o1[0, 0], expected))
        o2, S = D.delta_rule(q, k, v2, one, one, S)
        expected2 = I.rdiv(v2[0, 0] * I.attention_scale(8), ONE)
        self.assertTrue(np.array_equal(o2[0, 0], expected2))

    def test_the_decay_shrinks_the_state(self):
        # alpha < 1 decays the state, so a later read sees less of it.
        k = np.array([[[ONE, 0, 0, 0, 0, 0, 0, 0]]], dtype=np.int64)
        v = np.array([[[2 * ONE, 0, 0, 0, 0, 0, 0, 0]]], dtype=np.int64)
        one = np.array([[ONE]], dtype=np.int64)
        _, S = D.delta_rule(k, k, v, one, one)
        half = np.array([[ONE // 2]], dtype=np.int64)
        _, S2 = D.delta_rule(k, k, np.zeros_like(v), half, one, S)
        self.assertLess(int(S2[0, 0, 0]), int(S[0, 0, 0]))

    def test_it_is_deterministic(self):
        a = D.delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        b = D.delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.array_equal(a[1], b[1]))

    def test_gated_norm_matches_float(self):
        o, _ = D.delta_rule(self.q, self.k, self.v, self.alpha, self.beta)
        z = self.rng.integers(-ONE, ONE, size=o.shape).astype(np.int64)
        gain = self.rng.integers(ONE // 2, ONE, size=self.dv).astype(np.int64)
        got = D.gated_norm(o, z, gain)
        of = o.astype(np.float64) / ONE
        rms = np.sqrt(np.mean(of * of, axis=-1, keepdims=True))
        zf = z / ONE
        want = of / rms * (gain / ONE) * (zf / (1 + np.exp(-zf)))
        self.assertLessEqual(np.max(np.abs(got - want * ONE)) / ONE, 0.05)


if __name__ == "__main__":
    unittest.main()
