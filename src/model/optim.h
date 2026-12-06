// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_OPTIM_H
#define BITCOIN_MODEL_OPTIM_H

#include <stdint.h>

#include <vector>

/**
 * The fixed-point optimizer (doc/protocol-model-v3.md).
 *
 * The optimizer's state and its update rule are part of the profile: a
 * re-execution from the same spec has to reach the same weights, and the
 * optimizer is where two re-executions could differ. So everything here is
 * integers, and every rounding is `rdiv` - round half up,
 * floor((2a + b) / 2b) - or an arithmetic shift.
 *
 * The update is Adafactor's, without momentum:
 *
 *     m_t = b1 * m_{t-1} + (1 - b1) * mean(g_t^2)     second moment, per row
 *     v_t = b2 * v_{t-1} + (1 - b2) * (g_t^2 / m_t)     per row
 *     w   = w_t - lr * g_t * v_t^(1/3) / (m_t^(1/6) + eps)
 *
 * The learning rate, the betas and the epsilon are the *round's*
 * hyperparameters, not the profile's: the profile fixes the rule, and the
 * round commits the constants it runs with.
 *
 * This is a line-by-line port of contrib/aperture-model/aperture_model/optim.py
 * and the two must agree bit for bit (the golden vectors in
 * contrib/aperture-model/test/test_optimizer.py and in
 * src/test/protocolmodel_tests.cpp).
 */
namespace intmodel {

/** The optimizer's state, one entry per row of the weight matrix. */
struct OptimizerState {
    std::vector<int64_t> m_mant; //!< the second moment's mantissa
    std::vector<int64_t> m_exp;  //!< the second moment's exponent
    std::vector<int64_t> v_mant; //!< the first moment's mantissa
};

class FixedPointOptimizer {
public:
    FixedPointOptimizer(int64_t lr_q16, int64_t beta1_q16, int64_t beta2_q16, int64_t eps_q16);

    /** The state for a weight matrix with `rows` rows. */
    OptimizerState NewState(size_t rows) const;

    /**
     * One optimizer step.
     *
     * w_q and g_q are the int8 values, [rows, cols]; w_exp and g_exp are the
     * per-row exponents. The weights are int8 with a power-of-two scale, so
     * the row is requantized after the update: the scale is the smallest
     * power of two with max |w_new| <= 95 * scale, recomputed from the
     * update's own magnitude, so it does not depend on the order the updates
     * were applied in.
     *
     * The gradient arrives as the backward's quantization left it: int8 with
     * a per-row power-of-two exponent, where the value is q * 2^e / 95. The
     * factor of 95 is divided out here, so that the learning rate means what
     * it says.
     */
    void Step(const OptimizerState& in,
              const std::vector<int8_t>& w_q, const std::vector<int64_t>& w_exp,
              const std::vector<int8_t>& g_q, const std::vector<int64_t>& g_exp,
              std::vector<int8_t>& w_q_out, std::vector<int64_t>& w_exp_out,
              OptimizerState& out) const;

private:
    int64_t m_lr;
    int64_t m_beta1;
    int64_t m_beta2;
    int64_t m_eps;
    int64_t m_one_minus_beta1;
    int64_t m_one_minus_beta2;
};

} // namespace intmodel

#endif // BITCOIN_MODEL_OPTIM_H
