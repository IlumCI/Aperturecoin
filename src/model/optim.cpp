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
using intmodel::QMAX;
using intmodel::FloorDiv;
using intmodel::RDiv;

// The shifts that buy the integer roots their precision. The relative error of
// an integer root of an N is about 1/N, and the shift buys the bits of it.
// They are also what keeps the shifted mantissa inside int64.
constexpr int CUBE_SHIFT = 10;
constexpr int SIXTH_SHIFT = 7;

// The moment's mantissa is kept inside this range; a mantissa that leaves it
// is shifted and the exponent adjusted, which is exact. The shift is a
// multiple of 6 so that the exponent stays 4 (mod 6).
constexpr int64_t MANT_MIN = int64_t{1} << 14;
constexpr int64_t MANT_MAX = int64_t{1} << 20;

// The first moment's exponent. It is fixed, and it is 1 (mod 3) so that
// (exponent - 16) / 3 is an integer.
constexpr int64_t V_EXP = -14;

// The largest shift the gradient's contribution may be moved by. A shift past
// it means the gradient and the moment differ by more than the int64 can
// hold, and the smaller of the two is the one that is negligible.
constexpr int MAX_SHIFT = 40;

/** The floor cube root of a non-negative int64. */
int64_t ICbrt(int64_t n)
{
    if (n <= 0) return 0;
    int64_t x = int64_t{1} << ((64 - __builtin_clzll(static_cast<uint64_t>(n)) + 2) / 3);
    while (true) {
        const int64_t y = (2 * x + n / (x * x)) / 3;
        if (y >= x) return x;
        x = y;
    }
}

/** An arithmetic shift right, floor. A negative shift moves left. */
int64_t Shift(int64_t value, int k)
{
    if (k > 0) return value >> k;
    if (k < 0) return value << (-k);
    return value;
}

/** Whether `mx <= 95 * 2^e`, for an exponent that may be negative. */
bool Fits(int64_t mx, int64_t e)
{
    if (e >= 0) return mx <= 95 * (int64_t{1} << e);
    return (mx << (-e)) <= 95;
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
    s.v_mant.assign(rows, 0);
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
    out.m_mant.assign(rows, 0);
    out.m_exp.assign(rows, 0);
    out.v_mant.assign(rows, 0);
    w_q_out.assign(rows * cols, 0);
    w_exp_out.assign(rows, 0);

    // The moments are worked on in a copy: the state's exponents are stable,
    // but the first step sets one.
    std::vector<int64_t> m_mant = in.m_mant;
    std::vector<int64_t> m_exp = in.m_exp;
    std::vector<int64_t> v_mant = in.v_mant;

    for (size_t r = 0; r < rows; ++r) {
        const int64_t e = g_exp[r];
        const int64_t n = static_cast<int64_t>(cols);

        // The row's mean of q^2, in Q16.
        int64_t sum_q2 = 0;
        for (size_t k = 0; k < cols; ++k) {
            const int64_t v = g_q[r * cols + k];
            sum_q2 += v * v;
        }
        const int64_t sq = RDiv(sum_q2 * ONE, n);

        // The moment's exponent: 4 (mod 6), and stable - it is only set when
        // the moment has no exponent yet.
        int64_t E = m_exp[r];
        if (m_mant[r] == 0 && E == 0) {
            E = 4 + 6 * FloorDiv(2 * e - 4, 6);
            m_exp[r] = E;
        }
        E = m_exp[r];

        // The gradient's contribution, shifted into the moment's exponent.
        // The value is (sq / 2^16) * 2^(2e) before the shift and
        // s_mant * 2^(E - 16) after it, so the shift is 2e - E: sq is already
        // Q16 and the 2^16 is in its own scale.
        int shift = static_cast<int>(2 * e - E);
        if (shift > MAX_SHIFT) shift = MAX_SHIFT;
        const int64_t s_mant = Shift(sq, -shift);

        // The second moment.
        int64_t m_new = RDiv(m_beta1 * m_mant[r] + m_one_minus_beta1 * s_mant, ONE);
        if (m_new <= 0) m_new = 1;
        // The ratio below is between the gradient's contribution and the
        // moment, so it has to use the moment *before* the renormalization
        // moves it into the mantissa's range - the two are in the same
        // domain only there.
        const int64_t m_pre = m_new;
        // Renormalize: the shift is a multiple of 6 so that the exponent
        // stays 4 (mod 6).
        while (m_new >= MANT_MAX) {
            m_new >>= 6;
            E += 6;
        }
        while (m_new < MANT_MIN) {
            m_new <<= 6;
            E -= 6;
        }
        m_exp[r] = E;

        // The first moment: (g / sqrt(m))^2 = g^2 / m, which is the
        // gradient's contribution over the moment, both in the moment's
        // exponent, so the ratio is dimensionless.
        const int64_t ratio = RDiv(s_mant * ONE, m_pre);
        // The first moment lives in the domain 2^(V_EXP - 16), so the ratio's
        // contribution is scaled into it.
        int64_t v_new = RDiv(m_beta2 * v_mant[r], ONE) + RDiv(m_one_minus_beta2 * ratio, 4);
        if (v_new <= 0) v_new = 1;

        // The update. The fractional powers are integer roots of scaled
        // integers, and the exponents are 4 (mod 6) and -14, so that the
        // powers of two are exact shifts. The update uses this step's
        // moments, not the previous step's: Adafactor's update is a function
        // of m_t and v_t.
        const int64_t V = ICbrt(v_new << (3 * CUBE_SHIFT));
        const int64_t M = ICbrt(ISqrt(m_new << (6 * SIXTH_SHIFT)));
        // v^(1/3) = V * 2^((v_exp - 16) / 3 - CUBE_SHIFT)
        // m^(1/6) = M * 2^((m_exp - 16) / 6 - SIXTH_SHIFT)
        const int64_t av = FloorDiv(V_EXP - 16, 3) - CUBE_SHIFT;
        const int64_t am = FloorDiv(E - 16, 6) - SIXTH_SHIFT;
        // The ratio v^(1/3) / m^(1/6) = (V / M) * 2^(av - am). The epsilon
        // is relative to m, so that it means the same thing however large
        // the row's gradient is.
        constexpr int k = 16;
        int64_t r_scaled = RDiv(Shift(V, k), M);
        r_scaled = RDiv(r_scaled * ONE, ONE + m_eps);
        // The gradient arrives as the backward's quantization left it:
        // q * 2^e / 95. The factor of 95 is divided out here, so that the
        // learning rate means what it says.
        r_scaled = RDiv(r_scaled * ONE, 95 * ONE);

        // The row's update scale: lr * ratio. It is kept as a numerator and
        // a shift rather than as a number: it is usually smaller than one,
        // and rounding it to an integer first would throw the whole update
        // away.
        const int64_t num = m_lr * r_scaled;
        const int64_t we = std::max<int64_t>(w_exp[r], 0);
        const int64_t e_delta = static_cast<int>(av - am - k - 16 + e - we);

        // The element's update: the row's scale times the element's own
        // gradient, in the weight's value units.
        std::vector<int64_t> row(cols);
        for (size_t kk = 0; kk < cols; ++kk) {
            int64_t d = num * g_q[r * cols + kk];
            if (e_delta > 0) {
                d <<= e_delta;
            } else if (e_delta > -62) {
                d = RDiv(d, int64_t{1} << (-e_delta));
            } else {
                // The update is smaller than the weight's own granularity:
                // it would be lost in the requantization anyway.
                d = 0;
            }
            row[kk] = static_cast<int64_t>(w_q[r * cols + kk]) * (int64_t{1} << we) - d;
        }

        // The row's requantization. The scale is the smallest power of two
        // with max |w_new| <= 95 * scale, and it is at least one, so the
        // weights' values stay integers.
        int64_t mx = 0;
        for (size_t kk = 0; kk < cols; ++kk) mx = std::max(mx, row[kk] < 0 ? -row[kk] : row[kk]);
        int64_t ne = we;
        while (ne < 40 && !Fits(mx, ne)) ++ne;
        while (ne > 0 && Fits(mx, ne - 1)) --ne;
        w_exp_out[r] = ne;
        const int64_t new_scale = int64_t{1} << ne;
        for (size_t kk = 0; kk < cols; ++kk) {
            int64_t q = RDiv(row[kk], new_scale);
            q = std::max<int64_t>(q, -QMAX);
            q = std::min<int64_t>(q, QMAX);
            w_q_out[r * cols + kk] = static_cast<int8_t>(q);
        }

        out.m_mant[r] = m_new;
        out.m_exp[r] = E;
        out.v_mant[r] = v_new;
    }
}

} // namespace intmodel
