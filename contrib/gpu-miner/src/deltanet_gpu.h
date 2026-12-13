// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef APERTURE_DELTANET_GPU_H
#define APERTURE_DELTANET_GPU_H

#include <cstdint>
#include <string>
#include <vector>

/**
 * The Gated DeltaNet recurrence on the device (doc/protocol-model-v3.md).
 *
 * The CPU twin is deltanet::DeltaRule (src/model/deltanet.cpp). The recurrence
 * is sequential over tokens, but every v column of the state is independent:
 * delta_j depends on column j only, so one thread owns one column and the
 * device is parallel over (v head, column). That also makes the result
 * bit-identical to the node's - the per-thread arithmetic is the same
 * expression in the same order, with no cross-thread reduction at all.
 */
namespace deltanet_gpu {

/** Whether the device is there at all (the check exits 77 if it is not). */
bool Available();

/**
 * Run the recurrence on the device.
 *
 * q, k: tokens x k_heads x dk. v: tokens x v_heads x dv. alpha, beta:
 * tokens x v_heads. state: v_heads x dv x dk, carried in and out. o:
 * tokens x v_heads x dv.
 *
 * Returns false with a reason if the launch fails or there is no device.
 */
bool DeltaRule(const std::vector<int64_t>& q, const std::vector<int64_t>& k,
               const std::vector<int64_t>& v, const std::vector<int64_t>& alpha,
               const std::vector<int64_t>& beta, size_t tokens, size_t k_heads, size_t v_heads,
               size_t dk, size_t dv, std::vector<int64_t>& state, std::vector<int64_t>& o,
               std::string& error);

/**
 * The layer's conv on the device: int8 weight counts with per-channel
 * exponents, then the SiLU. One thread per channel.
 */
bool ConvSilu(const std::vector<int64_t>& x, size_t rows, size_t channels,
              const std::vector<int64_t>& w, size_t taps, const std::vector<int64_t>& exponents,
              std::vector<int64_t>& y, std::string& error,
              std::vector<int64_t>* pre_silu_out = nullptr);

/**
 * The z-gated output norm on the device: per (token, v head), the row's RMS
 * norm times silu(z). One thread per row.
 */
bool GatedNorm(const std::vector<int64_t>& o, const std::vector<int64_t>& z,
               const std::vector<int64_t>& gain, size_t tokens, size_t heads, size_t d,
               std::vector<int64_t>& y, std::string& error,
               std::vector<int64_t>* rms_out = nullptr);

/**
 * L2-normalize every row of x (rows x d) on the device, in place, filling
 * `den_out` (when given) with the denominator of each row - the backward
 * needs it.
 */
bool L2NormRows(std::vector<int64_t>& x, size_t rows, size_t d, std::string& error,
                std::vector<int64_t>* den_out = nullptr);

/**
 * The gates on the device: beta = sigmoid(b), and
 * alpha = exp(-A softplus(a + dt)) with A = -a_scale >= 0.
 */
bool Gates(const std::vector<int64_t>& b, const std::vector<int64_t>& a, const std::vector<int64_t>& dt,
           const std::vector<int64_t>& a_scale, size_t tokens, size_t v_heads,
           std::vector<int64_t>& beta, std::vector<int64_t>& alpha, std::string& error);

/** The linear-attention layer's tensors, for the chained device forward. */
struct HalfTensors {
    uint32_t hidden{0}, k_heads{0}, v_heads{0}, key_dim{0}, value_dim{0}, conv_kernel{0};
    std::vector<int8_t> w_q, w_k, w_v, w_z, w_b, w_a, w_o;
    std::vector<int64_t> ws_q, ws_k, ws_v, ws_z, ws_b, ws_a, ws_o; //!< the Q30 multipliers
    std::vector<int64_t> conv_counts, conv_exponents;
    std::vector<int64_t> dt_bias, a_scale, norm_gain, input_norm_gain;
};

/**
 * The linear-attention half in one device pass: the input norm, the seven
 * projections, the DeltaNet block and the output projection, chained on the
 * device with one copy in and one out (plus the weights, uploaded per call).
 */
bool LinearAttentionHalfChained(const HalfTensors& ts, const std::vector<int64_t>& x, size_t T,
                                std::vector<int64_t>& y, std::string& error);

/**
 * The backward of one weight matmul on the device: the input's gradient and
 * the weights'. `w` is the int8 weights (dout x din), `ws_exponents` their
 * per-output-channel exponents, `m` the forward's per-group activation
 * scales, `group` the profile's grouping and `ws_shift` the Q30 shift.
 */
bool LinearBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& m,
               const std::vector<int64_t>& x, const std::vector<int8_t>& w,
               const std::vector<int64_t>& ws_exponents, size_t T, size_t din, size_t dout,
               unsigned group, int64_t qmax, int64_t ws_shift, std::vector<int64_t>& dx,
               std::vector<int64_t>& dw, std::string& error);

/** The row norm's gradient on the device, given the forward's rms. */
bool NormRowsBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& x,
                 const std::vector<int64_t>& gain, const std::vector<int64_t>& rms, size_t rows,
                 size_t d, std::vector<int64_t>& dx, std::string& error);

/** The L2 norm's input gradient on the device, per row. */
bool L2NormBwdRows(const std::vector<int64_t>& x, const std::vector<int64_t>& den,
                   const std::vector<int64_t>& dy, size_t rows, size_t d,
                   std::vector<int64_t>& dx, std::string& error);

/** The conv's input gradient on the device: the SiLU's, then the conv's adjoint. */
bool ConvSiluBwd(const std::vector<int64_t>& w, const std::vector<int64_t>& exponents,
                 const std::vector<int64_t>& conv_pre, const std::vector<int64_t>& dy,
                 size_t tokens, size_t channels, size_t taps, std::vector<int64_t>& dx,
                 std::string& error);

/** The gates' gradients on the device, one thread per (token, v head). */
bool GatesBwd(const std::vector<int64_t>& dalpha, const std::vector<int64_t>& dbeta,
              const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
              const std::vector<int64_t>& a_arg, const std::vector<int64_t>& a_scale,
              size_t tokens, size_t v_heads, std::vector<int64_t>& da, std::vector<int64_t>& db,
              std::string& error);

/** The z-gated norm's gradients on the device: d(delta rule output) and d(z). */
bool GatedNormBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& o,
                  const std::vector<int64_t>& z, const std::vector<int64_t>& gain,
                  const std::vector<int64_t>& rms, size_t tokens, size_t heads, size_t d,
                  std::vector<int64_t>& d_o, std::vector<int64_t>& dz, std::string& error);

/**
 * Run the recurrence's backward on the device.
 *
 * d_o: the gradient of the output (tokens x v_heads x dv), d_state: the
 * gradient of the final state. state0 is the sequence's initial state (the
 * replay starts there). Returns the gradients of q, k, v, alpha, beta and the
 * initial state, in the node's Q16 gradient convention.
 *
 * The block replays the forward to keep the incoming state of every token: a
 * column's history is dk values per token, which is why the replay writes to
 * a scratch buffer of tokens x v_heads x dv x dk. A checkpointed replay is
 * the memory follow-up; the arithmetic is the node's.
 */
bool DeltaRuleBwd(const std::vector<int64_t>& q, const std::vector<int64_t>& k,
                  const std::vector<int64_t>& v, const std::vector<int64_t>& alpha,
                  const std::vector<int64_t>& beta, const std::vector<int64_t>& d_o,
                  const std::vector<int64_t>& d_state, size_t tokens, size_t k_heads,
                  size_t v_heads, size_t dk, size_t dv, const std::vector<int64_t>& state0,
                  std::vector<int64_t>& d_q, std::vector<int64_t>& d_k,
                  std::vector<int64_t>& d_v, std::vector<int64_t>& d_alpha,
                  std::vector<int64_t>& d_beta, std::vector<int64_t>& d_state0,
                  std::string& error);

} // namespace deltanet_gpu

#endif // APERTURE_DELTANET_GPU_H
