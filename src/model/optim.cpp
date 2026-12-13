// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/optim.h>

#include <model/intmodel.h>

#include <algorithm>
#include <cstdint>

namespace intmodel {
namespace {

using intmodel::ONE;
using intmodel::FloorDiv;
using intmodel::ISqrt;
using intmodel::RDiv;
// The int8 range the profile uses for weights, and the weight scale
// exponent's range (doc/protocol-model-v3.md).
using intmodel::EXP_MAX;
using intmodel::EXP_MIN;
using intmodel::QMAX;

// The precision of the integer square roots: the root of a mantissa is
// taken with this many extra bits, so the relative error of the root is
// about 2^-SQRT_SHIFT.
constexpr int64_t SQRT_SHIFT = 10;

// The moment's mantissa is kept inside this range, and the exponent moves
// by this step when it does. The step is 6 so that the exponent stays
// 4 (mod 6), which keeps the root's exponent an integer.
constexpr int64_t MANT_MIN = int64_t{1} << 14;
constexpr int64_t MANT_MAX = int64_t{1} << 20;
constexpr int64_t EXP_STEP = 6;

/**
 * The left shift that puts the row's largest count in (47.5, 95].
 *
 * The shift is a left shift, so it is exact: the row's values do not
 * change, only the grid they are stored on. The exponent stays in the
 * profile's range, so a row at the bottom of the range is not shifted past
 * it.
 */
int64_t CanonicalShift(int64_t mx, int64_t we)
{
    if (mx <= 0) return 0;
    int64_t s = 0;
    while ((mx << (s + 1)) <= QMAX && (we - (s + 1)) >= EXP_MIN) ++s;
    return s;
}

/** The exponential moving average, in Q16. */
/**
 * RDiv in 128 bits: the mantissas reach 62 bits, so the products are wider
 * than int64 and a wrapped product would be a silently different update.
 */
int64_t WideRDiv(__int128 a, int64_t b)
{
    const __int128 n = 2 * a + b;
    const __int128 d = 2 * static_cast<__int128>(b);
    __int128 q = n / d;
    // C++ truncates toward zero; RDiv floors.
    if (n % d != 0 && n < 0) --q;
    return static_cast<int64_t>(q);
}

int64_t Ema(int64_t beta_q16, int64_t one_minus_beta, int64_t old_val, int64_t new_val)
{
    const __int128 sum = static_cast<__int128>(beta_q16) * old_val +
                         static_cast<__int128>(one_minus_beta) * new_val;
    return WideRDiv(sum, ONE);
}

/** The root mean square of a row, from the sum of its squares, in Q16. */
int64_t RmsQ16(int64_t sq_sum, int64_t n)
{
    const int64_t mean_q16 = RDiv(sq_sum * ONE, n);
    return ISqrt(mean_q16 << 16);
}

} // namespace

FixedPointOptimizer::FixedPointOptimizer(int64_t lr_q16, int64_t beta1_q16, int64_t beta2_q16, int64_t eps_q16)
    : m_lr(lr_q16), m_beta1(beta1_q16), m_beta2(beta2_q16), m_eps(eps_q16),
      m_one_minus_beta1(ONE - beta1_q16), m_one_minus_beta2(ONE - beta2_q16)
{
}

OptimizerState FixedPointOptimizer::NewState(size_t rows) const
{
    OptimizerState s;
    s.m_mant.assign(rows, 0);
    s.m_exp.assign(rows, 0);
    s.v.assign(rows, 0);
    return s;
}

void FixedPointOptimizer::Step(const OptimizerState& in,
                              const std::vector<int8_t>& w_q, const std::vector<int64_t>& w_exp,
                              const std::vector<int8_t>& g_q, const std::vector<int64_t>& g_exp,
                              std::vector<int8_t>& w_q_out, std::vector<int64_t>& w_exp_out,
                              OptimizerState& out) const
{
    const size_t rows = in.m_mant.size();
    const size_t cols = rows ? w_q.size() / rows : 0;
    // The state is read from `in` and written to `out`, and the two may be
    // the same object: a caller that keeps one state and passes it for both
    // is the natural thing to do, and the moments have to survive it. So
    // the outputs are built aside and copied over at the end.
    std::vector<int64_t> m_mant_out(rows, 0);
    std::vector<int64_t> m_exp_out(rows, 0);
    std::vector<int64_t> v_out(rows, 0);
    w_q_out.assign(rows * cols, 0);
    w_exp_out.assign(rows, 0);

    for (size_t r = 0; r < rows; ++r) {
        const int64_t we = w_exp[r];
        const int64_t ge = g_exp[r];

        // The row's canonical form: the counts shifted left until the
        // largest is in (47.5, 95], on the exponent that goes with it.
        int64_t mx = 0;
        for (size_t k = 0; k < cols; ++k) {
            const int64_t v = w_q[r * cols + k];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        const int64_t shift = CanonicalShift(mx, we);
        const int64_t we_c = we - shift;

        // The row's mean squared gradient count, in Q16.
        int64_t sq = 0;
        for (size_t k = 0; k < cols; ++k) {
            const int64_t v = g_q[r * cols + k];
            sq += v * v;
        }
        sq = RDiv(sq * ONE, static_cast<int64_t>(cols));

        // The second moment. On the first step there is no running average
        // to blend with, so the exponent is set from the gradient's own
        // scale and the moment is the contribution.
        const bool first = in.m_mant[r] == 0 && in.m_exp[r] == 0;
        int64_t e;
        if (first) {
            e = 4 + EXP_STEP * FloorDiv(2 * ge - 4, EXP_STEP);
        } else {
            e = in.m_exp[r];
        }

        // The contribution, shifted into the moment's exponent. The shift
        // is bounded so that it cannot overflow.
        int64_t shift_g = 2 * ge - e;
        if (shift_g > 0) {
            int64_t bits = 0;
            for (int64_t t = sq; t > 0; t >>= 1) ++bits;
            const int64_t limit = 62 - bits;
            if (shift_g > limit) shift_g = limit;
        }
        const int64_t s_mant = shift_g > 0 ? (sq << shift_g) : (sq >> (-shift_g));

        int64_t m_new = s_mant;
        if (!first) m_new = Ema(m_beta1, m_one_minus_beta1, in.m_mant[r], s_mant);
        if (m_new <= 0) m_new = 1;

        // The ratio moment: the current energy over the moment, both in the
        // moment's exponent, so the ratio is dimensionless.
        const int64_t ratio = WideRDiv(static_cast<__int128>(s_mant) * ONE, m_new);
        int64_t v = ratio;
        if (!first) v = Ema(m_beta2, m_one_minus_beta2, in.v[r], ratio);

        // The moment's mantissa is renormalized into its range, and the
        // exponent moves with it. The step of 6 keeps the exponent 4
        // (mod 6), so the root's exponent stays an integer.
        while (m_new >= MANT_MAX) {
            m_new >>= EXP_STEP;
            e += EXP_STEP;
        }
        while (m_new < MANT_MIN) {
            m_new <<= EXP_STEP;
            e -= EXP_STEP;
        }

        // The normaliser: the row's gradient RMS, sqrt(m), where m is the
        // moment's value m_mant * 2^(m_exp - 16).
        const int64_t root_exp = FloorDiv(e - 16, 2) - SQRT_SHIFT;
        const int64_t s_mant_root = ISqrt(m_new << (2 * SQRT_SHIFT));
        // The damping: 1 / sqrt(max(v, 1)).
        const int64_t v_eff = std::max<int64_t>(v, ONE);
        const int64_t v_root = ISqrt(v_eff << 16);

        // The row's weight RMS, in Q16 counts.
        int64_t sum_c2 = 0;
        for (size_t k = 0; k < cols; ++k) {
            const int64_t v = static_cast<int64_t>(w_q[r * cols + k]) << shift;
            sum_c2 += v * v;
        }
        const int64_t rms = RmsQ16(sum_c2, static_cast<int64_t>(cols));

        if (rms == 0 || s_mant_root == 0) {
            // Nothing to move, or nothing to move it with.
            m_mant_out[r] = m_new;
            m_exp_out[r] = e;
            v_out[r] = v;
            for (size_t k = 0; k < cols; ++k) {
                const int64_t c = w_q[r * cols + k];
                w_q_out[r * cols + k] = static_cast<int8_t>(std::max<int64_t>(std::min<int64_t>(c, QMAX), -QMAX));
            }
            w_exp_out[r] = we;
            continue;
        }

        // The step. It is computed in three stages so that no intermediate
        // overflows: the scale, then the damping, then the epsilon.
        //
        // The gradient's value is q * 2^ge / 95 and the normaliser is the
        // RMS of the same values, so the factor of 95 cancels between them
        // and the update never sees it.
        int64_t num = RDiv(m_lr * rms, s_mant_root);
        num = RDiv(num * ONE, v_root);
        num = RDiv(num * ONE, ONE + m_eps);
        // num is Q16 of lr * rms / (normaliser * damping * (1 + eps)), and
        // the exponent carries the gradient's scale.
        const int64_t shift_step = ge - root_exp - 16;

        // The new row, in counts, Q16.
        int64_t mx2 = 0;
        for (size_t k = 0; k < cols; ++k) {
            const int64_t c = static_cast<int64_t>(w_q[r * cols + k]) << shift;
            int64_t step = num * static_cast<int64_t>(g_q[r * cols + k]);
            if (shift_step >= 0) {
                step <<= shift_step;
            } else {
                step = RDiv(step, int64_t{1} << (-shift_step));
            }
            const int64_t row = (c << 16) - step;
            if (row < 0) {
                mx2 = std::max(mx2, -row);
            } else {
                mx2 = std::max(mx2, row);
            }
        }

        // The row's requantization: the finest power-of-two grid on which
        // the new values fit in int8.
        int64_t d = 0;
        while ((mx2 >> d) > (QMAX << 16) && (we_c + d + 1) <= EXP_MAX) ++d;
        int64_t ne = we_c + d;
        if (ne > EXP_MAX) ne = EXP_MAX;
        if (ne < EXP_MIN) ne = EXP_MIN;

        for (size_t k = 0; k < cols; ++k) {
            const int64_t c = static_cast<int64_t>(w_q[r * cols + k]) << shift;
            int64_t step = num * static_cast<int64_t>(g_q[r * cols + k]);
            if (shift_step >= 0) {
                step <<= shift_step;
            } else {
                step = RDiv(step, int64_t{1} << (-shift_step));
            }
            const int64_t row = (c << 16) - step;
            int64_t q = RDiv(row, int64_t{1} << (16 + d));
            q = std::max<int64_t>(q, -QMAX);
            q = std::min<int64_t>(q, QMAX);
            w_q_out[r * cols + k] = static_cast<int8_t>(q);
        }
        w_exp_out[r] = ne;

        m_mant_out[r] = m_new;
        m_exp_out[r] = e;
        v_out[r] = v;
    }

    out.m_mant = std::move(m_mant_out);
    out.m_exp = std::move(m_exp_out);
    out.v = std::move(v_out);
}

} // namespace intmodel
