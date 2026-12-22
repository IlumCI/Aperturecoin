// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_DELTANET_H
#define BITCOIN_MODEL_DELTANET_H

#include <stddef.h>
#include <stdint.h>

#include <vector>

/**
 * Gated DeltaNet: the integer primitives of a hybrid decoder's linear
 * attention layer (doc/protocol-model-v3.md, "The Gated DeltaNet layer").
 *
 * The recurrence is (Yang, Kautz and Hatamizadeh, arXiv:2412.06464)
 *
 *     S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
 *     o_t = scale * S_t^T q_t
 *
 * with every value Q16 int64, every scale change `RDiv`, and every sum exact
 * in increasing index order. The Python twin is
 * contrib/aperture-model/aperture_model/deltanet.py; the golden vectors are
 * pinned in both tests and the two implementations must agree bit for bit.
 */
namespace deltanet {

/** Natural log in Q16, for y in [ONE, 2 * ONE], where ONE is 1 << 16. */
int64_t ILog(int64_t y);

/** ln(1 + exp(x)) in Q16. */
int64_t Softplus(int64_t x);

/**
 * L2-normalize one Q16 row in place, returning the denominator it divided
 * by (zero for a zero row), which the backward needs.
 */
int64_t L2Norm(std::vector<int64_t>& x);

/**
 * The gradient of L2Norm's input, given the input, its denominator and
 * dL/dy.
 *
 * y = x / ||x||, so dy pulls back as (dy - y (y . dy)) / ||x||. A zero row
 * has no direction, and its gradient is zero.
 */
void L2NormBwd(const std::vector<int64_t>& x, int64_t den, const std::vector<int64_t>& dy,
               std::vector<int64_t>& dx);

/**
 * Causal depthwise conv.
 *
 * x is rows x channels and w is taps x channels, both Q16, tap 0 being the
 * current row. Row t is sum_j w[j] * x[t - j], and a row before the first is
 * zero: the start of a sequence has no history. The result is Q16.
 */
std::vector<int64_t> Conv1dCausal(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                 const std::vector<int64_t>& w, size_t taps);

/**
 * The gated delta rule over a sequence.
 *
 * q, k: tokens x k_heads x dk. v: tokens x v_heads x dv. alpha, beta:
 * tokens x v_heads. state: v_heads x dv x dk, carried in and updated in
 * place. o: tokens x v_heads x dv.
 *
 * v head h reads k head h / (v_heads / k_heads), and every sequence of a
 * training batch starts from a zero state.
 */
void DeltaRule(const std::vector<int64_t>& q, const std::vector<int64_t>& k, const std::vector<int64_t>& v,
               const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
               size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv,
               std::vector<int64_t>& state, std::vector<int64_t>& o);

/**
 * The backward of DeltaRule, in the profile's integer arithmetic.
 *
 * d_o: the gradient of the output (tokens x v_heads x dv), d_state: the
 * gradient of the final state (v_heads x dv x dk), state0: the state the
 * sequence started from. The outputs are the gradients of q, k, v, alpha,
 * beta and the initial state, in the profile's Q16 gradient convention.
 *
 * The forward is replayed to keep every token's incoming state: the
 * recurrence's backward needs S_{t-1}. The rounding of every RDiv is not
 * differentiated (the same convention as the profile's other backward
 * passes), and each RDiv(a, b) with constant b contributes RDiv(da, b).
 */
void DeltaRuleBwd(const std::vector<int64_t>& q, const std::vector<int64_t>& k, const std::vector<int64_t>& v,
                  const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
                  const std::vector<int64_t>& d_o, const std::vector<int64_t>& d_state,
                  size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv,
                  const std::vector<int64_t>& state0,
                  std::vector<int64_t>& d_q, std::vector<int64_t>& d_k, std::vector<int64_t>& d_v,
                  std::vector<int64_t>& d_alpha, std::vector<int64_t>& d_beta,
                  std::vector<int64_t>& d_state0);

/**
 * The layer's causal conv: int8 weight counts with per-channel power-of-two
 * exponents, the profile's weight convention, and no rescale of the product -
 * a count times a Q16 activation is already in the activation's units.
 *
 * Row t is sum_j count_j * 2^exponent_c * x[t - j], the exponent applied
 * after the accumulation, exactly as the layer computes it.
 */
std::vector<int64_t> Conv1dCausalWeighted(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                         const std::vector<int64_t>& w_counts, size_t taps,
                                         const std::vector<int64_t>& exponents);

/**
 * The gradient of Conv1dCausal's input, with the weight's exponents.
 *
 * The correlation with the int8 counts, then the forward's exponent applied
 * the same way it was: the exponent's adjoint and the weight's own scale
 * cancel in the Q16 gradient convention (the same cancellation as the matmul
 * backward's `ws` and `m`).
 */
std::vector<int64_t> Conv1dCausalBwd(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                    const std::vector<int64_t>& w, size_t taps,
                                    const std::vector<int64_t>& dy,
                                    const std::vector<int64_t>& exponents);

} // namespace deltanet

#endif // BITCOIN_MODEL_DELTANET_H
