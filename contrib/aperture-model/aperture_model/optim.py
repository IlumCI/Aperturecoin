# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The fixed-point optimizer (doc/protocol-model-v3.md).

The optimizer's state and its update rule are part of the profile: a
re-execution from the same spec has to reach the same weights, and the
optimizer is where two re-executions could differ. So everything here is
integers, and every rounding is `rdiv` - round half up, floor((2a + b) / 2b)
- or an arithmetic shift.

The update is *relative*: a step moves a row's weights by a fraction of the
row's own magnitude, so a row whose weights are tiny does not get a step
that dwarfs it, and the learning rate means "a fraction of the row's scale"
rather than an absolute amount.

**The representation.** A row's weights are int8 counts `w_q[k]` with a
per-row exponent `we`; the weight's value is `w_q[k] * 2^we`. The gradient
arrives as int8 counts `g_q[k]` with its own per-row exponent `ge`, and the
gradient's *value* is `g_q[k] * 2^ge / 95`.

The row is first *canonicalised*: the counts are shifted left until the
row's largest count is in (47.5, 95], which is the finest grid on which the
row's values are exactly representable in int8. The shift is a left shift,
so it is exact - the values do not change, only the grid they sit on.

The canonicalisation is what makes the update *representation-invariant*:
the same row of values stored as (10, exp 0) and as (5, exp 1) canonicalises
to the same counts on the same exponent, so it takes the same step and comes
out the same. Without it, the step's magnitude would depend on how the
values happened to be stored, which is not a property any weight vector has.

**The rule.** For a weight matrix's row r, with the canonical counts `c[k]`
on the canonical exponent `we_c`, and the gradient's counts `g[k]`:

```
  the second moment m: an exponential moving average of the row's mean
    squared gradient value, tracked as a mantissa and an exponent so that a
    row whose gradient is many orders of magnitude away from its neighbours
    keeps its own scale and does not lose its low bits to a shared one
  the ratio moment v: an exponential moving average of the current energy
    over the moment, so the ratio is about 1 in the steady state
  the normaliser: sqrt(m), the row's gradient RMS
  the damping: 1 / sqrt(max(v, 1)), so a gradient that is hotter than the
    row's own history cannot move the row by more than its own size
  the row's weight RMS: sqrt(mean(c^2))
  the step: lr * rms(w_row) * g / (normaliser * damping * (1 + eps))
  the row is requantized: the new values go on the finest power-of-two grid
    on which they fit in int8
```

The learning rate is therefore the fraction of the row's own magnitude that
one step moves, so it is the round's knob and not the profile's. The betas
and the epsilon are the round's too.
"""

import numpy as np

from . import intops as I

# The int8 range the profile uses for weights, and the weight scale
# exponent's range (doc/protocol-model-v3.md).
QMAX = 95
EXP_MIN = -30
EXP_MAX = 9

# The precision of the integer square roots: the root of a mantissa is taken
# with this many extra bits, so the relative error of the root is about
# 2^-SQRT_SHIFT.
SQRT_SHIFT = 10

# The moment's mantissa is kept inside this range, and the exponent moves by
# this step when it does. The step is 6 so that the exponent stays 4 (mod 6),
# which keeps the root's exponent an integer.
MANT_MIN = 1 << 14
MANT_MAX = 1 << 20
EXP_STEP = 6


def _canonical_shift(mx, we):
    """The left shift that puts the row's largest count in (47.5, 95].

    The shift is a left shift, so it is exact: the row's values do not
    change, only the grid they are stored on. The exponent stays in the
    profile's range, so a row at the bottom of the range is not shifted
    past it.
    """
    if mx <= 0:
        return 0
    s = 0
    while (mx << (s + 1)) <= QMAX and (we - (s + 1)) >= EXP_MIN:
        s += 1
    return s


def _ema(beta_q16, old, new):
    """The exponential moving average, in Q16.

    `old` is the running average and `new` this step's value. The average
    is a convex combination of the two, so it stays between them.
    """
    # The mantissas reach 62 bits, so the products are wider than int64:
    # Python's own integers are exact, and the rounding is rdiv's.
    one_minus = I.ONE - beta_q16
    total = int(beta_q16) * int(old) + int(one_minus) * int(new)
    return (2 * total + I.ONE) // (2 * I.ONE)


def _rms_q16(sq_sum, n):
    """The root mean square of a row, from the sum of its squares.

    The mean square is taken in Q16 and the root in Q16 as well, so the
    result is the RMS in Q16.
    """
    mean_q16 = int(I.rdiv(np.int64(sq_sum) * np.int64(I.ONE), np.int64(n)))
    return int(I.isqrt(np.int64(mean_q16) << 16))


class FixedPointOptimizer:
    """The relative, fixed-point optimizer.

    The parameters are Q16 integers: the learning rate, the two betas and
    the relative epsilon.
    """

    def __init__(self, lr_q16, beta1_q16, beta2_q16, eps_q16):
        self.lr = int(lr_q16)
        self.beta1 = int(beta1_q16)
        self.beta2 = int(beta2_q16)
        self.eps = int(eps_q16)
        self.one_minus_beta1 = I.ONE - self.beta1
        self.one_minus_beta2 = I.ONE - self.beta2

    def new_state(self, rows):
        """The optimizer's state for a weight matrix with `rows` rows."""
        return {
            "m_mant": np.zeros(rows, dtype=np.int64),
            "m_exp": np.zeros(rows, dtype=np.int64),
            "v": np.zeros(rows, dtype=np.int64),
        }

    def step(self, state, w_q, w_exp, g_q, g_exp):
        """One optimizer step.

        w_q and g_q are int8 [rows, cols]; w_exp and g_exp are the per-row
        exponents. The weights are int8 with a power-of-two scale, so the
        row is requantized after the update. Returns the new weights, the
        new exponents and the new state.
        """
        w_q = np.asarray(w_q, dtype=np.int64)
        g_q = np.asarray(g_q, dtype=np.int64)
        w_exp = np.asarray(w_exp, dtype=np.int64)
        g_exp = np.asarray(g_exp, dtype=np.int64)
        rows, cols = w_q.shape
        assert state["m_mant"].shape[0] == rows

        m_mant = state["m_mant"].copy()
        m_exp = state["m_exp"].copy()
        v_state = state["v"].copy()
        new_w_q = np.zeros((rows, cols), dtype=np.int64)
        new_w_exp = np.zeros(rows, dtype=np.int64)

        for r in range(rows):
            we = int(w_exp[r])
            ge = int(g_exp[r])
            g = g_q[r]
            n = g.shape[0]

            # The row's canonical form: the counts shifted left until the
            # largest is in (47.5, 95], on the exponent that goes with it.
            mx = int(np.max(np.abs(w_q[r]))) if cols > 0 else 0
            shift = _canonical_shift(mx, we)
            wc = w_q[r] << shift
            we_c = we - shift

            # The row's mean squared gradient count, in Q16.
            sq = int(I.rdiv(np.int64(int(np.sum(g * g)) * I.ONE), np.int64(n)))

            # The second moment. On the first step there is no running
            # average to blend with, so the exponent is set from the
            # gradient's own scale and the moment is the contribution.
            first = int(m_mant[r]) == 0 and int(m_exp[r]) == 0
            if first:
                e = 4 + 6 * ((2 * ge - 4) // 6)
            else:
                e = int(m_exp[r])

            # The contribution, shifted into the moment's exponent. The
            # shift is bounded so that the shift cannot overflow.
            shift_g = 2 * ge - e
            if shift_g > 0:
                limit = 62 - int(int(sq).bit_length())
                if shift_g > limit:
                    shift_g = limit
                s_mant = int(sq) << shift_g
            else:
                s_mant = int(sq) >> (-shift_g)

            if first:
                m_new = s_mant
            else:
                m_new = _ema(self.beta1, int(m_mant[r]), s_mant)
            if m_new <= 0:
                m_new = 1

            # The ratio moment: the current energy over the moment, both in
            # the moment's exponent, so the ratio is dimensionless.
            # Exact, like the node's 128-bit rdiv.
            ratio = (2 * (int(s_mant) * I.ONE) + int(m_new)) // (2 * int(m_new))
            # On the first step the ratio is the only observation, so it is
            # the moment - the node does the same (src/model/optim.cpp).
            v = ratio if first else _ema(self.beta2, int(v_state[r]), ratio)

            # The moment's mantissa is renormalized into its range, and the
            # exponent moves with it. The step of 6 keeps the exponent 4
            # (mod 6), so the root's exponent stays an integer.
            while m_new >= MANT_MAX:
                m_new >>= EXP_STEP
                e += EXP_STEP
            while m_new < MANT_MIN:
                m_new <<= EXP_STEP
                e -= EXP_STEP

            # The normaliser: the row's gradient RMS, sqrt(m), where m is
            # the moment's value m_mant * 2^(m_exp - 16).
            root_exp = (e - 16) // 2 - SQRT_SHIFT
            s_mant_root = int(I.isqrt(np.int64(m_new) << np.int64(2 * SQRT_SHIFT)))
            # The damping: 1 / sqrt(max(v, 1)).
            v_eff = max(int(v), I.ONE)
            v_root = int(I.isqrt(np.int64(v_eff) << 16))

            # The row's weight RMS, in Q16 counts.
            rms = _rms_q16(int(np.sum(wc * wc)), n)
            if rms == 0 or s_mant_root == 0:
                # Nothing to move, or nothing to move it with.
                m_mant[r] = m_new
                m_exp[r] = e
                v_state[r] = v
                new_w_q[r] = np.clip(w_q[r], -QMAX, QMAX)
                new_w_exp[r] = we
                continue

            # The step. It is computed in three stages so that no
            # intermediate overflows: the scale, then the damping, then the
            # epsilon.
            #
            # The gradient's value is q * 2^ge / 95 and the normaliser is
            # the RMS of the same values, so the factor of 95 cancels
            # between them and the update never sees it.
            num = int(I.rdiv(np.int64(self.lr) * np.int64(rms), np.int64(s_mant_root)))
            num = int(I.rdiv(np.int64(num) * np.int64(I.ONE), np.int64(v_root)))
            num = int(I.rdiv(np.int64(num) * np.int64(I.ONE), np.int64(I.ONE + self.eps)))
            # num is Q16 of lr * rms / (normaliser * damping * (1 + eps)),
            # and the exponent carries the gradient's scale.
            shift_step = ge - root_exp - 16
            if shift_step >= 0:
                step = num * g << shift_step
            else:
                step = I.rdiv(num * g, np.int64(1) << np.int64(-shift_step))

            # The new row, in counts, Q16.
            row = (wc << 16) - step

            # The row's requantization: the finest power-of-two grid on
            # which the new values fit in int8.
            mx2 = int(np.max(np.abs(row))) if cols > 0 else 0
            d = 0
            while (mx2 >> d) > (QMAX << 16) and (we_c + d + 1) <= EXP_MAX:
                d += 1
            ne = we_c + d
            if ne > EXP_MAX:
                ne = EXP_MAX
            if ne < EXP_MIN:
                ne = EXP_MIN
            new_counts = np.clip(I.rdiv(row, np.int64(1) << np.int64(16 + d)), -QMAX, QMAX)
            new_w_q[r] = new_counts
            new_w_exp[r] = ne

            m_mant[r] = m_new
            m_exp[r] = e
            v_state[r] = v

        state = {
            "m_mant": m_mant,
            "m_exp": m_exp,
            "v": v_state,
        }
        return new_w_q.astype(np.int8), new_w_exp, state
