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


def float_forward(q, k, v, a, b, s0):
    """The paper's recurrence in float64, in real units, for the gradient check."""
    T, nk, dk = k.shape
    nv, dv = v.shape[1], v.shape[2]
    r = nv // nk
    scale = 1.0 / math.sqrt(dk)
    S = s0.copy()
    out = np.zeros((T, nv, dv))
    for t in range(T):
        for h in range(nv):
            kh = h // r
            S[h] = a[t, h] * S[h]
            kv = S[h] @ k[t, kh]
            delta = (v[t, h] - kv) * b[t, h]
            S[h] = S[h] + np.outer(delta, k[t, kh])
            out[t, h] = scale * (S[h] @ q[t, kh])
    return out, S


class DeltaRuleBackwardTest(unittest.TestCase):
    """The recurrence's backward against finite differences of the float form.

    The integer backward is an approximation of this derivative (the rounding
    is not differentiated), so the check is a tolerance, not an equality; the
    exact values are pinned by the goldens the C++ twin shares.
    """

    def setUp(self):
        rng = np.random.default_rng(5)
        self.T, self.nk, self.nv, self.dk, self.dv = 3, 1, 2, 4, 4
        self.q = rng.integers(-ONE, ONE, size=(self.T, self.nk, self.dk)).astype(np.int64)
        self.k = D.l2norm(rng.integers(-ONE, ONE, size=(self.T, self.nk, self.dk)).astype(np.int64))
        self.v = rng.integers(-ONE, ONE, size=(self.T, self.nv, self.dv)).astype(np.int64)
        self.alpha = (ONE - rng.integers(0, ONE // 4, size=(self.T, self.nv))).astype(np.int64)
        self.beta = rng.integers(ONE // 4, ONE, size=(self.T, self.nv)).astype(np.int64)
        self.do = rng.integers(-ONE, ONE, size=(self.T, self.nv, self.dv)).astype(np.int64)
        self.dstate = rng.integers(-ONE, ONE, size=(self.nv, self.dv, self.dk)).astype(np.int64)
        self.state = rng.integers(-ONE, ONE, size=(self.nv, self.dv, self.dk)).astype(np.int64)

    def float_loss(self, q=None, k=None, v=None, a=None, b=None, s0=None):
        q = self.q if q is None else q
        k = self.k if k is None else k
        v = self.v if v is None else v
        a = self.alpha if a is None else a
        b = self.beta if b is None else b
        s0 = self.state if s0 is None else s0
        o, S = float_forward(q / ONE, k / ONE, v / ONE, a / ONE, b / ONE, s0 / ONE)
        return np.sum(o * (self.do / ONE)) + np.sum(S * (self.dstate / ONE))

    def check(self, got, name, base, eps=1e-4):
        # The profile's gradient tensors hold dL/dx of the real-valued
        # function in Q16, so the finite difference of the real loss has to be
        # scaled by ONE to be in the same units.
        flat = base.reshape(-1)
        worst = 0.0
        for i in range(flat.size):
            plus = flat.copy()
            plus[i] += eps * ONE
            minus = flat.copy()
            minus[i] -= eps * ONE
            shape = base.shape
            fd = (self.float_loss(**{name: plus.reshape(shape)}) -
                  self.float_loss(**{name: minus.reshape(shape)})) / (2 * eps)
            worst = max(worst, abs(fd * ONE - got.reshape(-1)[i]))
        self.assertLess(worst / ONE, 0.03, name)

    def test_against_finite_differences(self):
        dq, dk, dv, da, db, ds = D.delta_rule_bwd(self.q, self.k, self.v, self.alpha, self.beta,
                                                 self.do, self.dstate, self.state)
        self.check(da, "a", self.alpha)
        self.check(db, "b", self.beta)
        self.check(dv, "v", self.v)
        self.check(dq, "q", self.q)
        self.check(dk, "k", self.k)
        self.check(ds, "s0", self.state)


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
        # 320 divides 10 * ONE, so the range includes 0 - where the profile's
        # exp overshoots 1 and the clamp matters.
        xs = np.arange(-10 * ONE, 10 * ONE + 1, 320, dtype=np.int64)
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


class ComponentBackwardTest(unittest.TestCase):
    """The layer's new backward pieces against an integer finite difference.

    The forward is integer-valued, so the difference is taken on it directly
    with an integer step: that is the function the backward differentiates,
    and it avoids the truncation bias a float perturbation would have. The
    rounding of the forward is not differentiable, so the agreement is a
    tolerance, not an equality.
    """

    def test_l2norm_bwd(self):
        rng = np.random.default_rng(9)
        x = rng.integers(-3 * ONE, 3 * ONE, size=(4,)).astype(np.int64)
        dy = rng.integers(-ONE, ONE, size=(4,)).astype(np.int64)
        den = int(np.sqrt(np.sum((x / ONE) ** 2)) * ONE)
        got = D.l2norm_bwd(x, den, dy)
        delta = 512
        for i in range(4):
            xp = x.copy(); xp[i] += delta
            xm = x.copy(); xm[i] -= delta
            fd = (np.sum(D.l2norm(xp) * dy) - np.sum(D.l2norm(xm) * dy)) // (2 * delta)
            self.assertLessEqual(abs(int(got[i]) - int(fd)), 64)

    def test_conv1d_causal_bwd(self):
        rng = np.random.default_rng(13)
        T, C, K = 6, 3, 4
        x = rng.integers(-ONE, ONE, size=(T, C)).astype(np.int64)
        w = rng.integers(-ONE, ONE, size=(K, C)).astype(np.int64)
        exps = np.array([-1, 0, 1], dtype=np.int64)
        dy = rng.integers(-ONE, ONE, size=(T, C)).astype(np.int64)

        def fwd(xx):
            acc = np.zeros((T, C), dtype=np.int64)
            for j in range(K):
                acc[j:] += w[j] * xx[:T - j]
            out = np.zeros((T, C), dtype=np.int64)
            for ch in range(C):
                e = int(exps[ch])
                out[:, ch] = (acc[:, ch] << e) if e >= 0 else I.rdiv(acc[:, ch], np.int64(1) << -e)
            return out

        got = D.conv1d_causal_bwd(x, w, dy, exps)
        delta = 512
        for t in range(T):
            for ch in range(C):
                xp = x.copy(); xp[t, ch] += delta
                xm = x.copy(); xm[t, ch] -= delta
                fd = (np.sum(fwd(xp) * dy) - np.sum(fwd(xm) * dy)) // (2 * delta)
                self.assertLessEqual(abs(int(got[t, ch]) - int(fd)), 64)


class GoldenTest(unittest.TestCase):
    """The exact values both implementations must reproduce.

    These are literals, not computed, so a change in either implementation
    is a failure rather than a silent new baseline. The C++ twin's test
    carries the same literals.
    """

    def test_ilog(self):
        ys = np.array([65536, 77881, 87381, 98304, 131072], dtype=np.int64)
        self.assertEqual(D.ilog(ys).tolist(), [0, 11310, 18854, 26572, 45424])

    def test_softplus(self):
        xs = np.array([-196608, -65536, 0, 65536, 196608], dtype=np.int64)
        self.assertEqual(D.softplus(xs).tolist(), [3190, 20542, 45424, 86078, 199798])

    def test_l2norm(self):
        x = np.array([[196608, -327680, 458752, 720896]], dtype=np.int64)
        self.assertEqual(D.l2norm(x).reshape(-1).tolist(), [13765, -22942, 32119, 50473])

    def test_conv(self):
        x = np.array([[65536, -131072], [196608, 262144], [-327680, 393216],
                      [458752, -524288]], dtype=np.int64)
        w = np.array([[65536, 32768], [-32768, 131072], [16384, -16384]], dtype=np.int64)
        self.assertEqual(D.conv1d_causal(x, w).reshape(-1).tolist(),
                         [65536, -65536, 163840, -131072, -409600, 753664, 671744, 458752])

    def test_delta_rule(self):
        q = np.array([[[65536, 0, 32768, -32768]], [[32768, 16384, 0, 65536]]], dtype=np.int64)
        k = np.array([[[58618, 29309, 0, 0]], [[0, 53511, 26755, -26755]]], dtype=np.int64)
        v = np.array([[[131072, -65536, 0, 32768], [65536, 65536, -131072, 0]],
                      [[0, 196608, 65536, -65536], [-32768, 0, 131072, 65536]]], dtype=np.int64)
        alpha = np.array([[65536, 57344], [32768, 49152]], dtype=np.int64)
        beta = np.array([[65536, 32768], [21845, 65536]], dtype=np.int64)
        o, S = D.delta_rule(q, k, v, alpha, beta)
        self.assertEqual(o.reshape(-1).tolist(),
                         [58618, -29309, 0, 14655, 14655, 14655, -29309, 0,
                          19133, -16254, -2229, 7013, 11130, 7786, -28947, -6688])
        self.assertEqual(S.reshape(-1).tolist(),
                         [58618, 22796, -3257, 3257, -29309, 42112, 28383, -28383,
                          0, 17837, 8918, -8918, 14655, -12137, -9732, 9732,
                          21982, -23092, -17041, 17041, 21982, 3664, -3664, 3664,
                          -43963, 99696, 60838, -60838, 0, 53511, 26755, -26755])

    def test_delta_rule_backward(self):
        # The same inputs as the forward golden, with a fixed output gradient
        # and a fixed final state gradient. The C++ twin's test carries these
        # literals too.
        q = np.array([[[65536, 0, 32768, -32768]], [[32768, 16384, 0, 65536]]], dtype=np.int64)
        k = np.array([[[58618, 29309, 0, 0]], [[0, 53511, 26755, -26755]]], dtype=np.int64)
        v = np.array([[[131072, -65536, 0, 32768], [65536, 65536, -131072, 0]],
                      [[0, 196608, 65536, -65536], [-32768, 0, 131072, 65536]]], dtype=np.int64)
        alpha = np.array([[65536, 57344], [32768, 49152]], dtype=np.int64)
        beta = np.array([[65536, 32768], [21845, 65536]], dtype=np.int64)
        do = np.array([[[1000, -2000, 3000, -4000], [500, 600, -700, 800]],
                       [[-100, -200, 300, 400], [50, -60, 70, -80]]], dtype=np.int64)
        dstate = (np.arange(1, 33, dtype=np.int64) * 100).reshape(2, 4, 4)
        state0 = np.zeros((2, 4, 4), dtype=np.int64)
        dq, dk, dv, da, db, ds = D.delta_rule_bwd(q, k, v, alpha, beta, do, dstate, state0)
        self.assertEqual(dq.reshape(-1).tolist(), [1453, 727, 0, 0, 20, -68, -39, 39])
        self.assertEqual(dk.reshape(-1).tolist(), [1362, 57, 813, -965, 7787, 8016, 8241, 8487])
        self.assertEqual(dv.reshape(-1).tolist(), [515, -593, 1965, -903, 795, 960, 842, 1316,
                                                  44, 156, 248, 354, 1424, 1762, 2075, 2417])
        self.assertEqual(da.reshape(-1).tolist(), [0, 0, 554, -650])
        self.assertEqual(db.reshape(-1).tolist(), [1172, 143, 1031, 5987])
        self.assertEqual(ds.reshape(-1).tolist(),
                         [77, -154, 391, -66, -245, 489, -182, 882, 230, -461, 1250, -24, -492, 985, -322, 1973,
                          721, 110, 975, 1601, 879, 120, 1169, 1896, 688, 270, 1063, 2570, 1210, 151, 1562, 2546])

    def test_gated_norm(self):
        o = np.array([[[58618, -29309, 0, 14655], [14655, 14655, -29309, 0]],
                      [[19133, -16254, -2229, 7013], [11130, 7786, -28947, -6688]],
                      ], dtype=np.int64)
        z = np.array([[[65536, -65536, 32768, 0], [21845, 21845, 21845, 21845]],
                      [[-32768, 16384, 0, 65536], [0, 0, 65536, -65536]]], dtype=np.int64)
        gain = np.array([65536, 32768, 131072, 98304], dtype=np.int64)
        self.assertEqual(D.gated_norm(o, z, gain).reshape(-1).tolist(),
                         [83624, 7697, 0, 0, 10390, 5195, -41560, 0,
                          -18065, -5719, 0, 38524, 0, 0, -169790, 10832])


if __name__ == "__main__":
    unittest.main()
