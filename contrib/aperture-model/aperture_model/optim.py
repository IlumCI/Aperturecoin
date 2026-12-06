# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The fixed-point optimizer (doc/protocol-model-v3.md).

The optimizer's state and its update rule are part of the profile: a
re-execution from the same spec has to reach the same weights, and the
optimizer is where two re-executions could differ. So everything here is
integers, and every rounding is `rdiv` - round half up, floor((2a + b) / 2b)
- or an arithmetic shift.

The update is Adafactor's, without momentum:

    m_t = b1 * m_{t-1} + (1 - b1) * mean(g_t^2)     second moment, per row
    v_t = b2 * v_{t-1} + (1 - b2) * (g_t^2 / m_t)     per row
    w   = w_t - lr * g_t * v_t^(1/3) / (m_t^(1/6) + eps)

**The representation.** A moment is a pair (mantissa, exponent) and its value
is `mantissa * 2^(exponent - 16)`: the mantissa is a plain int64 and the
exponent carries the magnitude. The exponent is the per-row exponent
tracking of arXiv:2610.16298: a row whose gradient is many orders of
magnitude away from its neighbours gets its own scale, and does not lose its
low bits to a shared one.

The exponents are constrained so that the update's fractional powers are
integer roots of scaled integers and a fractional exponent is not an
integer shift:

    the second moment's exponent is 4 (mod 6), so (exp - 16) / 6 is an integer
    the first moment's exponent is -14, so (exp - 16) / 3 is an integer

The moments' exponents are otherwise *stable*: the moment keeps the exponent
it has and the gradient's contribution is shifted into it, so a row whose
gradient changes size by a thousand keeps its history.

**The gradient's contribution.** The gradient arrives as the backward pass
returns it: int8 values `q` with a per-row exponent `e`, so the gradient's
value is `q * 2^e`. The factor of 95 that the backward's quantization
introduces is the same for every row and is absorbed into the learning rate.
The row's mean of `q^2` is `rdiv(sum(q^2) * 2^16, n)`, which is Q16 with a
truncation of less than one part in 2^16 of the mean.
"""

import numpy as np

from . import intops as I

# The shifts that buy the integer roots their precision. The relative error of
# an integer root of an N is about 1/N, and the shift buys the bits of it.
# They are also what keeps the shifted mantissa inside int64.
CUBE_SHIFT = 10
SIXTH_SHIFT = 7

# The moment's mantissa is kept inside this range; a mantissa that leaves it
# is shifted and the exponent adjusted, which is exact. The shift is a
# multiple of 6 so that the exponent stays 4 (mod 6).
MANT_MIN = 1 << 14
MANT_MAX = 1 << 20

# The first moment's exponent. It is fixed, and it is 1 (mod 3) so that
# (exponent - 16) / 3 is an integer.
V_EXP = -14

# The largest shift the gradient's contribution may be moved by. A shift past
# it means the gradient and the moment differ by more than the int64 can
# hold, and the smaller of the two is the one that is negligible.
MAX_SHIFT = 40


def icbrt(n):
    """The floor cube root of a non-negative int64."""
    n = int(n)
    if n <= 0:
        return 0
    x = 1 << ((n.bit_length() + 2) // 3)
    while True:
        y = (2 * x + n // (x * x)) // 3
        if y >= x:
            return x
        x = y


def _shift_right(value, k):
    """An arithmetic shift right, floor."""
    return value >> k if k > 0 else value << (-k)


def _fits(mx, e):
    """Whether `mx <= 95 * 2^e`, for an exponent that may be negative.

    The comparison is done on integers: a negative shift is not a thing.
    """
    if e >= 0:
        return mx <= 95 * (1 << e)
    return (mx << (-e)) <= 95


class FixedPointOptimizer:
    """Adafactor without momentum, in fixed point.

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
            "v_mant": np.zeros(rows, dtype=np.int64),
        }

    def step(self, state, w_q, w_exp, g_q, g_exp):
        """One optimizer step.

        w_q and g_q are int8 [rows, cols]; w_exp and g_exp are the per-row
        exponents. The weights are int8 with a power-of-two scale, so the row
        is requantized after the update. Returns the new weights, the new
        exponents and the new state.
        """
        w_q = np.asarray(w_q, dtype=np.int64)
        g_q = np.asarray(g_q, dtype=np.int64)
        w_exp = np.asarray(w_exp, dtype=np.int64)
        g_exp = np.asarray(g_exp, dtype=np.int64)
        rows, cols = w_q.shape
        assert state["m_mant"].shape[0] == rows

        m_mant = state["m_mant"].copy()
        m_exp = state["m_exp"].copy()
        v_mant = state["v_mant"].copy()
        new_w_q = np.zeros((rows, cols), dtype=np.int64)
        new_w_exp = np.zeros(rows, dtype=np.int64)

        for r in range(rows):
            e = int(g_exp[r])
            q = g_q[r]
            n = q.shape[0]

            # The row's mean of q^2, in Q16.
            sum_q2 = int(np.sum(q * q))
            sq = int(I.rdiv(np.int64(sum_q2 * I.ONE), np.int64(n)))

            # The moment's exponent: 4 (mod 6), and stable - it is only set
            # when the moment has no exponent yet.
            if m_mant[r] == 0 and m_exp[r] == 0:
                E = 4 + 6 * ((2 * e - 4) // 6)
                m_exp[r] = E
            E = int(m_exp[r])

            # The gradient's contribution, shifted into the moment's
            # exponent. The value is (sq / 2^16) * 2^(2e) before the shift
            # and s_mant * 2^(E - 16) after it, so the shift is 2e - E: sq is
            # already Q16 and the 2^16 is in its own scale.
            shift = 2 * e - E
            if shift > MAX_SHIFT:
                shift = MAX_SHIFT
            s_mant = _shift_right(sq, -shift)

            # The second moment.
            m_new = int(I.rdiv(np.int64(self.beta1 * int(m_mant[r]) + self.one_minus_beta1 * s_mant),
                               np.int64(I.ONE)))
            if m_new <= 0:
                m_new = 1
            # The ratio below is between the gradient's contribution and the
            # moment, so it has to use the moment *before* the renormalization
            # moves it into the mantissa's range - the two are in the same
            # domain only there.
            m_pre = m_new
            # Renormalize: the shift is a multiple of 6 so that the exponent
            # stays 4 (mod 6).
            while m_new >= MANT_MAX:
                m_new >>= 6
                E += 6
            while m_new < MANT_MIN:
                m_new <<= 6
                E -= 6

            # The first moment: (g / sqrt(m))^2 = g^2 / m, which is the
            # gradient's contribution over the moment, both in the moment's
            # exponent, so the ratio is dimensionless.
            ratio = int(I.rdiv(np.int64(s_mant * I.ONE), np.int64(m_pre)))
            # The first moment lives in the domain 2^(V_EXP - 16), so the
            # ratio's contribution is scaled into it: the two terms are
            # (b2 / 2^16) * v_old and (1 - b2) * ratio, and the ratio is
            # dimensionless.
            v_new = (int(I.rdiv(np.int64(self.beta2 * int(v_mant[r])), np.int64(I.ONE))) +
                     int(I.rdiv(np.int64(self.one_minus_beta2 * ratio), np.int64(4))))
            if v_new <= 0:
                v_new = 1

            # The update. The fractional powers are integer roots of scaled
            # integers, and the exponents are 4 (mod 6) and -14, so that the
            # powers of two are exact shifts.
            # The update uses this step's moments, not the previous step's:
            # Adafactor's update is a function of m_t and v_t.
            V = icbrt(int(v_new) << (3 * CUBE_SHIFT))
            M = icbrt(int(I.isqrt(np.int64(int(m_new) << (6 * SIXTH_SHIFT)))))
            # v^(1/3) = V * 2^((v_exp - 16) / 3 - CUBE_SHIFT)
            # m^(1/6) = M * 2^((m_exp - 16) / 6 - SIXTH_SHIFT)
            av = (V_EXP - 16) // 3 - CUBE_SHIFT
            am = (E - 16) // 6 - SIXTH_SHIFT
            # The ratio v^(1/3) / m^(1/6) = (V / M) * 2^(av - am).
            # The epsilon is relative to m, so that it means the same thing
            # however large the row's gradient is.
            k = 16
            r_scaled = int(I.rdiv(np.int64(V << k), np.int64(M)))
            r_scaled = int(I.rdiv(np.int64(r_scaled * I.ONE), np.int64(I.ONE + self.eps)))
            # The gradient arrives as the backward's quantization left it:
            # q * 2^e / 95. The factor of 95 is divided out here, so that the
            # learning rate means what it says.
            r_scaled = int(I.rdiv(np.int64(r_scaled * I.ONE), np.int64(95 * I.ONE)))
            # The row's update scale: lr * ratio. The update of an element is
            # this scale times the element's own gradient, which is what makes
            # the preconditioner a preconditioner - the gradient itself has
            # to be in there, or the row's whole gradient is one number.
            #
            # The scale is kept as a numerator and a shift rather than as a
            # number: it is usually smaller than one, and rounding it to an
            # integer first would throw the whole update away.
            num = int(self.lr) * r_scaled

            # The weights' new values, and the row's requantization. The
            # scale is the smallest power of two with max |w_new| <= 95 *
            # scale, so it is recomputed from the update's own magnitude and
            # does not depend on the order the updates were applied in. The
            # scale is at least one, so the weights' values stay integers.
            we = max(int(w_exp[r]), 0)
            row = w_q[r].copy()
            # The element's update: the row's scale times the element's
            # gradient, in the weight's int8 units. The gradient's value is
            # q * 2^e, and the 95 has already been divided out.
            # The element's update: the row's scale times the element's own
            # gradient, in the weight's value units. The gradient's value is
            # q * 2^e, and the 95 has already been divided out.
            e_delta = av - am - k - 16 + e - we
            for kk in range(cols):
                d = num * int(q[kk])
                if e_delta > 0:
                    d <<= e_delta
                elif e_delta > -62:
                    d = int(I.rdiv(np.int64(d), np.int64(1 << (-e_delta))))
                else:
                    # The update is smaller than the weight's own granularity:
                    # it would be lost in the requantization anyway.
                    d = 0
                row[kk] = int(w_q[r][kk]) * (1 << we) - d
            mx = int(np.max(np.abs(row)))
            ne = we
            while ne < 40 and not _fits(mx, ne):
                ne += 1
            while ne > 0 and _fits(mx, ne - 1):
                ne -= 1
            new_w_exp[r] = ne
            # The weight's value is the int8 times the scale - there is no
            # factor of 95 here. The 95 belongs to the *gradient's*
            # convention, where the row is normalized to use the int8 range;
            # the weights are absolute, and their scale is the weight's own.
            new_w_q[r] = np.clip(I.rdiv(row, np.int64(1 << ne)), -95, 95)

            m_mant[r] = m_new
            m_exp[r] = E
            v_mant[r] = v_new

        state = {
            "m_mant": m_mant,
            "m_exp": m_exp,
            "v_mant": v_mant,
        }
        return new_w_q.astype(np.int8), new_w_exp, state
