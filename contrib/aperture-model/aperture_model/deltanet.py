# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The Gated DeltaNet layer, in the integer profile.

The linear-attention layer of a hybrid decoder (doc/protocol-model-v3.md,
"The Gated DeltaNet layer"): the gated delta rule (Yang, Kautz and
Hatamizadeh, arXiv:2412.06464),

    S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    o_t = scale * S_t^T q_t

with every value Q16 int64, every scale change `rdiv`, and every sum exact in
increasing index order. The C++ twin is `src/model/intmodel.cpp`; the two
have to agree on the golden vectors bit for bit.

Run: python3 test/test_deltanet.py
"""

import numpy as np

from . import intops as I

I64 = np.int64

#: The terms of the log series: the odd powers 3, 5, ..., 13.
LOG_TERMS = (3, 5, 7, 9, 11, 13)


def ilog(y):
    """Natural log in Q16, for y in [ONE, 2 * ONE].

    log(y) = 2 atanh((y - 1) / (y + 1)) = 2 (z + z^3/3 + z^5/5 + ...) with
    z = (y - 1) / (y + 1), and 0 <= z <= 1/3 on [ONE, 2 * ONE], so the series
    converges fast: the first omitted term is below 2^-25 in Q16.
    """
    y = np.asarray(y, dtype=I64)
    assert (y >= I.ONE).all() and (y <= 2 * I.ONE).all(), "ilog's argument is outside [1, 2]"
    z = I.rdiv((y - I.ONE) * I.ONE, y + I.ONE)
    z2 = I.rdiv(z * z, I.ONE)
    total = z
    term = z
    for n in LOG_TERMS:
        term = I.rdiv(term * z2, I.ONE)
        total = total + I.rdiv(term, n)
    return 2 * total


def softplus(x):
    """ln(1 + exp(x)) in Q16.

    For x >= 0, ln(1 + e^x) = x + ln(1 + e^-x); for x < 0, it is ln(1 + e^x).
    Both need only `iexp_neg` (exp of a non-positive) and `ilog` on
    [1, 2].
    """
    x = np.asarray(x, dtype=I64)
    e = I.iexp_neg(-np.abs(x))
    # The profile's exp overshoots 1 slightly at 0 (it is a polynomial), so
    # the argument is clamped into ilog's domain; the clamp moves the result
    # by less than a few Q16 units.
    ln = ilog(np.minimum(I.ONE + e, 2 * I.ONE))
    return np.where(x >= 0, x + ln, ln)


def l2norm(x):
    """L2-normalize each row of x (Q16) over the last axis."""
    return l2norm_with_den(x)[0]


def l2norm_with_den(x):
    """L2-normalize, and return the denominators too (the backward needs them).

    The same shift trick as the RMSNorm: shift the row right until its
    largest value is at most 2^24, so the sum of squares stays exact in
    int64, then divide by the norm carried back to Q16. The denominator is
    the norm in Q16 per row, zero for a zero row.
    """
    x = np.asarray(x, dtype=I64)
    mx = np.max(np.abs(x), axis=-1, keepdims=True)
    s = np.maximum(I.bitlen(mx) - 24, 0)
    xs = x >> s
    ss = np.sum(xs * xs, axis=-1, keepdims=True)
    n = I.isqrt(ss)
    den = n << s
    return np.where(n == 0, 0, I.rdiv(x * I.ONE, np.where(den == 0, 1, den))), den


def conv1d_causal(x, w):
    """Causal depthwise conv over the rows of x, then nothing else.

    x: (T, C) Q16. w: (K, C) Q16, the taps from the current row backwards.
    Row t is sum_j w[j] * x[t - j], with x[< 0] = 0 - the start of a sequence
    has no history. The accumulation is exact int64 and the rescale is one
    `rdiv` at the end.
    """
    x = np.asarray(x, dtype=I64)
    w = np.asarray(w, dtype=I64)
    K, C = w.shape
    assert x.shape[1] == C
    T = x.shape[0]
    xp = np.concatenate([np.zeros((K - 1, C), dtype=I64), x], axis=0)
    acc = np.zeros((T, C), dtype=I64)
    for j in range(K):
        acc += w[j] * xp[K - 1 - j:K - 1 - j + T]
    return I.rdiv(acc, I.ONE)


def delta_rule(q, k, v, alpha, beta, state=None):
    """The gated delta rule over a sequence, per head.

    q, k: (T, k_heads, d_k) Q16. v: (T, v_heads, d_v) Q16.
    alpha, beta: (T, v_heads) Q16. state: (v_heads, d_v, d_k) Q16, zero if
    omitted (a training sequence starts fresh).

    v head h reads k head h / (v_heads / k_heads). Returns (o, state):
    o is (T, v_heads, d_v) and state is the state after the last token.

    The update is in place before the output is read, so o_t is S_t^T q_t,
    not S_{t-1}^T q_t.
    """
    q = np.asarray(q, dtype=I64)
    k = np.asarray(k, dtype=I64)
    v = np.asarray(v, dtype=I64)
    alpha = np.asarray(alpha, dtype=I64)
    beta = np.asarray(beta, dtype=I64)
    T, nk, dk = k.shape
    nv, dv = v.shape[1], v.shape[2]
    assert q.shape == (T, nk, dk) and v.shape == (T, nv, dv)
    assert alpha.shape == (T, nv) and beta.shape == (T, nv)
    assert nv % nk == 0
    r = nv // nk
    scale = I.attention_scale(dk)
    S = np.zeros((nv, dv, dk), dtype=I64) if state is None else np.array(state, dtype=I64, copy=True)
    assert S.shape == (nv, dv, dk)
    o = np.zeros((T, nv, dv), dtype=I64)
    for t in range(T):
        for h in range(nv):
            kh = h // r
            S[h] = I.rdiv(S[h] * alpha[t, h], I.ONE)
            kv = I.rdiv(S[h] @ k[t, kh], I.ONE)
            delta = I.rdiv((v[t, h] - kv) * beta[t, h], I.ONE)
            S[h] = S[h] + I.rdiv(np.outer(delta, k[t, kh]), I.ONE)
            o[t, h] = I.rdiv(I.rdiv(S[h] @ q[t, kh], I.ONE) * scale, I.ONE)
    return o, S


def gated_norm(o, z, gain):
    """The output norm: RMSNorm per v head over d_v, times silu(z).

    o, z: (T, v_heads, d_v) Q16. gain: (d_v,) Q16.
    """
    o = np.asarray(o, dtype=I64)
    z = np.asarray(z, dtype=I64)
    assert o.shape == z.shape and o.shape[2] == len(gain)
    T, H, D = o.shape
    y = np.zeros_like(o)
    for t in range(T):
        for h in range(H):
            row, _rms = I.rmsnorm_fwd(o[t, h], gain)
            y[t, h] = I.rdiv(row * I.silu(z[t, h]), I.ONE)
    return y


def delta_rule_bwd(q, k, v, alpha, beta, do, dstate, state=None):
    """The backward of delta_rule, in the profile's integer arithmetic.

    do: the gradient of the output, (T, v_heads, d_v). dstate: the gradient of
    the final state, (v_heads, d_v, d_k). Returns (dq, dk, dv, dalpha, dbeta,
    dstate0).

    The forward is replayed to keep every token's incoming state: the
    recurrence's backward needs S_{t-1}. The rounding of every `rdiv` is not
    differentiated (the same convention as the RMSNorm's shift), and each
    `rdiv(a, b)` with constant b contributes `rdiv(da, b)`.
    """
    q = np.asarray(q, dtype=I64)
    k = np.asarray(k, dtype=I64)
    v = np.asarray(v, dtype=I64)
    alpha = np.asarray(alpha, dtype=I64)
    beta = np.asarray(beta, dtype=I64)
    do = np.asarray(do, dtype=I64)
    T, nk, dk = k.shape
    nv, dv = v.shape[1], v.shape[2]
    assert q.shape == (T, nk, dk) and v.shape == (T, nv, dv) and do.shape == (T, nv, dv)
    assert alpha.shape == (T, nv) and beta.shape == (T, nv)
    assert dstate.shape == (nv, dv, dk) and nv % nk == 0
    r = nv // nk
    scale = I.attention_scale(dk)
    A = np.zeros((nv, dv, dk), dtype=I64) if state is None else np.array(state, dtype=I64, copy=True)
    starts = []
    for t in range(T):
        starts.append(A.copy())
        for h in range(nv):
            kh = h // r
            A[h] = I.rdiv(A[h] * alpha[t, h], I.ONE)
            kv = I.rdiv(A[h] @ k[t, kh], I.ONE)
            delta = I.rdiv((v[t, h] - kv) * beta[t, h], I.ONE)
            A[h] = A[h] + I.rdiv(np.outer(delta, k[t, kh]), I.ONE)
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)
    dalpha = np.zeros_like(alpha)
    dbeta = np.zeros_like(beta)
    dS = np.array(dstate, dtype=I64, copy=True)
    for t in reversed(range(T)):
        for h in range(nv):
            kh = h // r
            Aprev = starts[t][h]
            B = I.rdiv(Aprev * alpha[t, h], I.ONE)
            kv = I.rdiv(B @ k[t, kh], I.ONE)
            vm = v[t, h] - kv
            delta = I.rdiv(vm * beta[t, h], I.ONE)
            St = B + I.rdiv(np.outer(delta, k[t, kh]), I.ONE)
            # o = rdiv(rdiv(S q, ONE) * scale, ONE)
            dsq = I.rdiv(do[t, h] * scale, I.ONE)
            G = dS[h] + I.rdiv(np.outer(dsq, q[t, kh]), I.ONE)
            dq[t, kh] += I.rdiv(St.T @ dsq, I.ONE)
            # S = B + rdiv(delta k^T, ONE)
            dB = G.copy()
            ddelta = I.rdiv(G @ k[t, kh], I.ONE)
            dk[t, kh] += I.rdiv(G.T @ delta, I.ONE)
            # delta = rdiv(vm * beta, ONE)
            dvm = I.rdiv(ddelta * beta[t, h], I.ONE)
            dbeta[t, h] += np.sum(I.rdiv(ddelta * vm, I.ONE))
            dv[t, h] += dvm
            dkv = -dvm
            # kv = rdiv(B k, ONE)
            dB += I.rdiv(np.outer(dkv, k[t, kh]), I.ONE)
            dk[t, kh] += I.rdiv(B.T @ dkv, I.ONE)
            # B = rdiv(A * alpha, ONE)
            dS[h] = I.rdiv(dB * alpha[t, h], I.ONE)
            dalpha[t, h] += np.sum(I.rdiv(dB * Aprev, I.ONE))
    return dq, dk, dv, dalpha, dbeta, dS


def l2norm_bwd(x, den, dy):
    """The gradient of l2norm's input, given the input, its denominator and dL/dy.

    y = x / ||x||, so dy pulls back as (dy - y (y . dy)) / ||x||. A zero row has
    no direction, and its gradient is zero.
    """
    x = np.asarray(x, dtype=I64)
    dy = np.asarray(dy, dtype=I64)
    y = l2norm(x)
    rdot = I.rdiv(np.sum(y * dy, axis=-1, keepdims=True), I.ONE)
    t = I.rdiv(y * rdot, I.ONE)
    # The denominators are one per row; a single one covers the whole block.
    den = np.asarray(den, dtype=I64).reshape(-1)
    lead = np.shape(y)[:-1]
    if den.size == 1:
        den = np.full(lead, den[0])
    den = den.reshape(lead + (1,))
    safe = np.where(den == 0, 1, den)
    return np.where(den == 0, 0, I.rdiv((dy - t) * I.ONE, safe))


def conv1d_causal_bwd(x, w, dy, exponents):
    """The gradient of conv1d_causal's input, with the weight's exponents.

    The correlation with the int8 counts, then the forward's exponent applied
    the same way it was: the exponent's adjoint and the weight's own scale
    cancel in the Q16 gradient convention (the same cancellation as the
    matmul backward's `ws` and `m`), and the integer finite difference in
    test_deltanet.py is what pins it.
    """
    x = np.asarray(x, dtype=I64)
    w = np.asarray(w, dtype=I64)
    dy = np.asarray(dy, dtype=I64)
    K, C = w.shape
    T = x.shape[0]
    dx = np.zeros((T, C), dtype=I64)
    for j in range(K):
        dx[:T - j] += w[j] * dy[j:]
    for ch in range(C):
        e = int(exponents[ch])
        dx[:, ch] = (dx[:, ch] << e) if e >= 0 else (dx[:, ch] >> -e)
    return dx
