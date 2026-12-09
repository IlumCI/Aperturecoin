// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_OPTIM_H
#define BITCOIN_MODEL_OPTIM_H

#include <cstddef>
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
 * The update is *relative*: a step moves a row's weights by a fraction of
 * the row's own magnitude, so a row whose weights are tiny does not get a
 * step that dwarfs it, and the learning rate means "a fraction of the row's
 * scale" rather than an absolute amount.
 *
 * For each row r:
 *
 *     the row is canonicalised: the counts are shifted left until the
 *       largest is in (47.5, 95], which is the finest grid on which the
 *       values are exactly representable in int8
 *     m: the row's second moment, an exponential moving average of the
 *       row's mean squared gradient value, tracked as a mantissa and an
 *       exponent so that a row whose gradient is many orders of magnitude
 *       away from its neighbours keeps its own scale
 *     v: the ratio moment, an exponential moving average of the current
 *       energy over the moment, so the ratio is about 1 in the steady state
 *     the normaliser is sqrt(m) and the damping is 1/sqrt(max(v, 1))
 *     the step is lr * rms(w_row) * g / (normaliser * damping * (1 + eps))
 *     the row is requantized: the new values go on the finest power-of-two
 *       grid on which they fit in int8
 *
 * The learning rate, the betas and the epsilon are the *round's*
 * hyperparameters, not the profile's: the profile fixes the rule, and the
 * round commits the constants it runs with.
 *
 * This is a line-by-line port of contrib/aperture-model/aperture_model/optim.py
 * and the two must agree bit for bit (the golden vectors in
 * contrib/aperture-model/test/test_optimizer.py and in
 * src/test/modelprofile_tests.cpp).
 */
namespace intmodel {

/** The optimizer's state, one entry per row of the weight matrix. */
struct OptimizerState {
    std::vector<int64_t> m_mant; //!< the second moment's mantissa
    std::vector<int64_t> m_exp;  //!< the second moment's exponent
    std::vector<int64_t> v;       //!< the ratio moment, Q16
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
     * the row is requantized after the update: the new values go on the
     * finest power-of-two grid on which they fit in int8, so the scale is
     * recomputed from the update's own magnitude - through the new weights -
     * and it does not depend on the order the updates were applied in.
     *
     * The gradient arrives as the backward's quantization left it: int8
     * with a per-row power-of-two exponent, the value being q * 2^e / 95.
     * The factor of 95 cancels between the step and the normaliser, so the
     * update never sees it.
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
