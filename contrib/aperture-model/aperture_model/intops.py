# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Aperture integer inference profile v0: the exact integer operators.

This module is normative. Every node, miner and kernel must reproduce these
functions bit for bit (doc/protocol-model.md). All values are integers:

- Activations are int64 fixed point with FRAC = 16 fractional bits ("Q16").
- Weight-matmul inputs are int8 with |q| <= QMAX (Variant Z headroom for the
  PoW noise, doc/pouw-v2.md), one scale per row per GROUP input channels.
- Weights are int8 with |w| <= QMAX, one scale per output channel, stored as
  a Q30 multiplier.

Rounding is always rdiv(): round half up, i.e. floor((2a + b) / (2b)) for
b > 0. Right shifts of negative numbers are arithmetic (floor).

Weight-matmul accumulation is exact. The reference uses float64 BLAS because
every partial sum of int8 x int8 products stays below 2^53 for the dimensions
allowed by the profile (d_in <= 2^20), which makes float64 accumulation exact
and order-independent.
"""

import numpy as np

FRAC = 16
ONE = 1 << FRAC
QMAX = 95                 # 127 - r, r = 32
GROUP = 256               # activation scale group = PoW K-span g * r
WS_SHIFT = 30             # weight scale multiplier precision
LN2_Q16 = 45426           # round(ln 2 * 2^16)
EPS_Q32 = 4295            # round(1e-6 * 2^32), RMSNorm epsilon in Q32

# exp(p) for p in (-ln2, 0]: 0.3585 * (p + 1.353)^2 + 0.344 (I-BERT, arXiv 2101.01321)
EXP_A_Q16 = 23495         # round(0.3585 * 2^16)
EXP_B_Q16 = 88670         # round(1.353 * 2^16)
EXP_C_Q16 = 22544         # round(0.344 * 2^16)

I64 = np.int64


def rdiv(a, b):
    """Round-half-up integer division, b > 0 (elementwise, int64)."""
    a = np.asarray(a, dtype=I64)
    b = np.asarray(b, dtype=I64)
    return np.floor_divide(2 * a + b, 2 * b)


def isqrt(n):
    """Floor square root of non-negative int64 values below 2^62.

    The digit-by-digit method, in integers. The previous version seeded a
    float and corrected it, which agreed with the C++ only because both used
    the same libm - a coincidence with an expiry date.
    """
    n = np.asarray(n, dtype=I64)

    def one(v):
        v = int(v)
        if v <= 0:
            return 0
        r, bit = 0, 1 << 62
        while bit > v:
            bit >>= 2
        while bit != 0:
            if v >= r + bit:
                v -= r + bit
                r = (r >> 1) + bit
            else:
                r >>= 1
            bit >>= 2
        return r

    flat = n.reshape(-1)
    out = np.array([one(v) for v in flat], dtype=I64)
    return out.reshape(n.shape)


def attention_scale(head_dim):
    """round(ONE / sqrt(head_dim)), in integers.

    ONE / sqrt(D) is round(sqrt(ONE^2 / D)), so the integer square root
    gives the floor and one comparison against D * (2r + 1)^2 <= 4 * ONE^2
    says whether the remainder reaches a half.
    """
    d = int(head_dim)
    if d <= 0:
        return 0
    r = int(isqrt(np.int64((ONE * ONE) // d)))
    twice = 2 * r + 1
    if d * twice * twice <= 4 * ONE * ONE:
        return r + 1
    return r


def bitlen(x):
    """Bit length of non-negative int64 values (0 for 0)."""
    x = np.asarray(x, dtype=I64)
    out = np.zeros(x.shape, dtype=I64)
    y = x.copy()
    for s in (32, 16, 8, 4, 2, 1):
        m = y >= (I64(1) << s)
        out = np.where(m, out + s, out)
        y = np.where(m, y >> s, y)
    return np.where(x > 0, out + 1, 0)


def quantize_rows(x):
    """Q16 rows -> (int8 values with |q| <= QMAX, per-row max |x| in Q16)."""
    x = np.asarray(x, dtype=I64)
    m = np.max(np.abs(x), axis=-1, keepdims=True)
    safe = np.where(m == 0, 1, m)
    q = rdiv(x * QMAX, safe)
    return q.astype(np.int8), m


def quantize_groups(x, per_tensor=False):
    """Q16 [T, d_in] -> int8 [T, d_in/GROUP, GROUP] and the scales [T, d_in/GROUP, 1].

    GROUP equals the PoW K-span (g * r = 256, doc/pouw-v2.md), so every
    ticket tile is a pure int8 x int8 product within one scale group.

    Under the v1 profile the activation scale is per *tensor* rather than per
    group (doc/protocol-model-v3.md): one scale covers the whole input row.
    The accumulator is still per group - the ticket geometry requires it - but
    the scale that dequantizes the groups is the row's one scale, so the
    result does not depend on how the matmul was dispatched. The scales are
    broadcast to the groups so that the rest of the code does not have to
    know which convention is in force.
    """
    x = np.asarray(x, dtype=I64)
    T, d = x.shape
    assert d % GROUP == 0
    ng = d // GROUP
    if per_tensor:
        m = np.max(np.abs(x), axis=-1, keepdims=True)
        safe = np.where(m == 0, 1, m)
        q = rdiv(x * QMAX, safe)
        return q.astype(np.int8).reshape(T, ng, GROUP), np.repeat(m.reshape(T, 1, 1), ng, axis=1)
    return quantize_rows(x.reshape(T, d // GROUP, GROUP))


def weight_matmul(q, m, wq_f64, ws):
    """y = dequant(q) @ W^T in Q16.

    q, m: from quantize_groups. wq_f64: int8 weights as float64 [d_out, d_in].
    ws: per-output-channel Q30 multipliers [d_out]. Each per-group acc is the
    exact int32 product that PoW tickets are computed over; groups are
    dequantized separately and summed in group order.
    """
    T, ng, G = q.shape
    out = np.zeros((T, wq_f64.shape[0]), dtype=I64)
    for g in range(ng):
        acc = (q[:, g, :].astype(np.float64) @ wq_f64[:, g * G:(g + 1) * G].T).astype(I64)
        t = rdiv(acc * ws[None, :], I64(1) << WS_SHIFT)
        out += rdiv(t * m[:, g, :], QMAX)
    return out


def rmsnorm_fwd(x, g_q16):
    """RMSNorm, returning the output and the rms that was used.

    The backward needs the rms, and recomputing it from x would be a second
    implementation of the same thing that could drift from the first.
    """
    x = np.asarray(x, dtype=I64)
    d = x.shape[-1]
    mx = np.max(np.abs(x), axis=-1, keepdims=True)
    shift = np.maximum(bitlen(mx) - 24, 0)
    xs = x >> shift
    mean = np.sum(xs * xs, axis=-1, keepdims=True) // d
    rms = isqrt(mean + (I64(EPS_Q32) >> np.minimum(2 * shift, 62)))
    rms = np.maximum(rms, 1) << shift
    return rdiv(x * g_q16, rms), rms


def rmsnorm(x, g_q16):
    """RMSNorm over the last axis. x Q16 int64, g Q16 int64 -> Q16."""
    return rmsnorm_fwd(x, g_q16)[0]


def rmsnorm_bwd(dy, x, g_q16, rms):
    """The gradient of rmsnorm.

    y_i = x_i g_i / rms, so dL/dx_j = dy_j g_j / rms - (x_j g_j / (d rms^3))
    sum_i (dy_i x_i g_i). The forward's shift (the one that keeps the sum of
    squares inside 2^48) is treated as a constant: it is a function of the
    row's maximum, and the true derivative of the shifted function is not
    defined at the points where the shift changes. Everything else is the
    exact derivative of the real-valued function the forward approximates.

    The intermediate scales are kept in range by rounding the triple product
    down to Q16 before summing it, and by multiplying by ONE before the
    second division, so that no intermediate exceeds 2^48.
    """
    x = np.asarray(x, dtype=I64)
    dy = np.asarray(dy, dtype=I64)
    g = np.asarray(g_q16, dtype=I64)
    rms = np.asarray(rms, dtype=I64)
    d = x.shape[-1]
    # S = sum_i dy_i x_i g_i, in Q32. The product is rounded to Q16 first so
    # that the sum cannot overflow.
    s = np.sum(rdiv(dy * x, ONE) * g, axis=-1, keepdims=True)
    term1 = rdiv(dy * g, rms)
    # a = x g / rms^2 and b = s / (rms d), both Q16; their product is Q32.
    a = rdiv(rdiv(x * g, rms) * ONE, rms)
    b = rdiv(s, rms * d)
    return term1 - rdiv(a * b, ONE)


def iexp_neg(z):
    """exp(z) in Q16 for z <= 0 in Q16."""
    z = np.asarray(z, dtype=I64)
    k = np.floor_divide(-z, LN2_Q16)
    p = z + k * LN2_Q16
    t = p + EXP_B_Q16
    poly = rdiv(EXP_A_Q16 * rdiv(t * t, ONE), ONE) + EXP_C_Q16
    return np.where(k >= 62, 0, poly >> np.minimum(k, 62))


def sigmoid(x):
    x = np.asarray(x, dtype=I64)
    e = iexp_neg(-np.abs(x))
    s = rdiv(I64(ONE) * ONE, ONE + e)
    return np.where(x >= 0, s, ONE - s)


def silu(x):
    x = np.asarray(x, dtype=I64)
    return rdiv(x * sigmoid(x), ONE)


def silu_bwd(dy, x):
    """The gradient of silu.

    silu(x) = x s with s = sigmoid(x), so silu'(x) = s + x s (1 - s). The
    derivative of the sigmoid is taken from the same s the forward computed,
    so the two agree on the value of the exponential by construction.
    """
    x = np.asarray(x, dtype=I64)
    dy = np.asarray(dy, dtype=I64)
    s = sigmoid(x)
    # x * s is rounded to Q16 before the second factor, so that the product
    # stays inside 2^48.
    xs = rdiv(x * s, ONE)
    term = s + rdiv(xs * (ONE - s), ONE)
    return rdiv(dy * term, ONE)


def softmax_bwd(dpr, pr):
    """The softmax's Jacobian applied to dpr: dsc_i = p_i (dp_i - sum_j p_j dp_j).

    This is the exact Jacobian of the softmax, so it does not depend on the
    max-subtraction the forward uses to keep the exponentials in range.
    """
    pr = np.asarray(pr, dtype=I64)
    dpr = np.asarray(dpr, dtype=I64)
    # sum_j p_j dp_j is Q32; the mean is taken in Q16 so that it can be
    # subtracted from a Q16 dp_i.
    p = rdiv(np.sum(pr * dpr, axis=-1, keepdims=True), ONE)
    return rdiv(pr * (dpr - p), ONE)


def rope_bwd(dr, cos, sin):
    """The gradient of the rotary embedding.

    The forward is r1 = (x1 c - x2 s), r2 = (x2 c + x1 s), so dr1/dr1 = c,
    dr1/dr2 = -s, dr2/dr1 = s, dr2/dr2 = c.
    """
    dr = np.asarray(dr, dtype=I64)
    c = np.asarray(cos, dtype=I64)
    s = np.asarray(sin, dtype=I64)
    h = dr.shape[-1] // 2
    d1, d2 = dr[..., :h], dr[..., h:]
    x1 = rdiv(d1 * c + d2 * s, ONE)
    x2 = rdiv(-d1 * s + d2 * c, ONE)
    return np.concatenate([x1, x2], axis=-1)


def weight_matmul_bwd(dy, q, m, x, wq_f64, ws):
    """The gradient of a weight matmul: (dx, dw_raw).

    The forward is

        acc_g = sum_{k in g} q_k w_ik          (exact int32)
        y_i   = sum_g rdiv(rdiv(acc_g * ws_i, 2^30) * m_g, QMAX)

    so the gradient of y with respect to the accumulator is

        dacc_g = rdiv(rdiv(dy_i * ws_i, 2^30) * m_g, QMAX)

    and the gradient with respect to the quantized input is
    dq_k = sum_i dacc_i w_ik, summed over the output channels in increasing
    order so that the sum does not depend on the order it was done in.

    The quantizer is differentiated by the straight-through estimator: the
    forward's quantized value q stands for the real activation x, so the
    gradient passes through it unchanged. Concretely, the gradient of y with
    respect to the accumulator is

        dacc_g = rdiv(rdiv(dy_i * ws_i, 2^30) * m_g, QMAX)

    which is a Q16 quantity, the gradient of y with respect to the
    accumulator; the gradient with respect to the quantized input is

        dq_k = sum_i dacc_i w_ik

    and the gradient with respect to the activation is

        dx_k = dq_k * QMAX / m_g

    The last step is the quantizer's own scale: q = round(x * QMAX / m), so
    dq/dx is QMAX/m. The rounding's derivative - which is zero almost
    everywhere - is the only part the straight-through estimator replaces,
    with one. The scale factors are differentiated exactly.

    This matters more than it looks. Substituting the three steps, the m
    cancels:

        dx_k = sum_i dy_i * s_i * w_ik

    so the backward's gain per layer is the forward's gain, s * sum_i w_ik.
    Leaving the m out of the last step (or multiplying by it) instead would
    make the backward's gain (m / QMAX) times the forward's, and the gradient
    would grow by a factor of about 690 per layer rather than tracking the
    forward - which is what a first attempt did, and which overflowed
    int64 within two layers.

    dw_raw is the gradient with respect to the weights, before it is
    quantized: dw_raw_ik = sum_t dy_ti x_tk.
    """
    dy = np.asarray(dy, dtype=I64)
    q = np.asarray(q, dtype=I64)
    m = np.asarray(m, dtype=I64)
    x = np.asarray(x, dtype=I64)
    T, ng, G = q.shape
    dout = wq_f64.shape[0]
    dx = np.zeros((T, q.shape[1] * G), dtype=I64)
    for g in range(ng):
        # dacc for this group: [T, dout]
        dacc = rdiv(rdiv(dy * ws[None, :], I64(1) << WS_SHIFT) * m[:, g, :], QMAX)
        # dq for this group: [T, G]. dq_k = sum_o dacc_o w_ik, so the
        # weights are used as they are stored, [d_out, G].
        dq = (dacc.astype(np.float64) @ wq_f64[:, g * G:(g + 1) * G]).astype(I64)
        dx[:, g * G:(g + 1) * G] = rdiv(dq * QMAX, m[:, g, :])
    # dw_raw: [dout, d_in]
    dw_raw = (dy.astype(np.float64).T @ x.astype(np.float64)).astype(I64)
    return dx, dw_raw


def quantize_grad_rows(raw, exponent=True):
    """A gradient tensor -> (int8 with |q| <= QMAX, per-row scale).

    Under the v1 profile the scale is a power of two and its *exponent* is
    what is stored, exactly as for the weights: the gradient is multiplied by
    the activation on the hardware as well, and a power-of-two multiplier is
    what makes the two agree bit for bit (doc/protocol-model-v3.md).

    The scale is the smallest power of two that is at least the row's largest
    absolute value, so the quantized row never exceeds QMAX.
    """
    raw = np.asarray(raw, dtype=I64)
    mx = np.max(np.abs(raw), axis=1)
    if exponent:
        # The smallest exponent e with 2^e >= mx.
        e = np.maximum(bitlen(mx.astype(I64)) - 1, 0)
        # Round up to the next power of two when mx is not one.
        too_small = (np.int64(1) << e) < mx
        e = np.where(too_small, e + 1, e)
        scale = np.int64(1) << e
        q = rdiv(raw * QMAX, scale[:, None])
        return q.astype(np.int8), e
    scale = np.maximum(mx, 1)
    q = rdiv(raw * QMAX, scale[:, None])
    return q.astype(np.int8), scale


def softmax_rows(s, mask=None):
    """Softmax over the last axis of Q16 scores; masked entries get 0."""
    s = np.asarray(s, dtype=I64)
    if mask is not None:
        s = np.where(mask, s, I64(-(1 << 40)))
    mx = np.max(s, axis=-1, keepdims=True)
    e = iexp_neg(s - mx)
    if mask is not None:
        e = np.where(mask, e, 0)
    tot = np.sum(e, axis=-1, keepdims=True)
    return rdiv(e * ONE, tot)


def to_int8_direction(v):
    """Final embedding: max-abs scaled int8 (cosine similarity is scale-free)."""
    v = np.asarray(v, dtype=I64)
    m = np.max(np.abs(v), axis=-1, keepdims=True)
    return rdiv(v * 127, np.where(m == 0, 1, m)).astype(np.int8)
