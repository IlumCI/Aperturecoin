// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/deltanet.h>

#include <model/intmodel.h>

#include <algorithm>
#include <cassert>

namespace deltanet {

namespace {

constexpr int64_t ONE = int64_t{1} << 16;

/** The odd powers of the log series: 3, 5, ..., 13. */
constexpr int LOG_TERMS[] = {3, 5, 7, 9, 11, 13};

} // namespace

int64_t ILog(int64_t y)
{
    assert(y >= ONE && y <= 2 * ONE);
    // log(y) = 2 atanh((y - 1) / (y + 1)) = 2 (z + z^3/3 + z^5/5 + ...) with
    // z = (y - 1) / (y + 1), and 0 <= z <= 1/3 on [1, 2], so the first
    // omitted term is below 2^-25 in Q16.
    const int64_t z = intmodel::RDiv((y - ONE) * ONE, y + ONE);
    const int64_t z2 = intmodel::RDiv(z * z, ONE);
    int64_t total = z;
    int64_t term = z;
    for (const int n : LOG_TERMS) {
        term = intmodel::RDiv(term * z2, ONE);
        total += intmodel::RDiv(term, n);
    }
    return 2 * total;
}

int64_t Softplus(int64_t x)
{
    const int64_t ax = x < 0 ? -x : x;
    const int64_t e = intmodel::IExpNeg(-ax);
    // The profile's exp overshoots 1 slightly at 0 (it is a polynomial), so
    // the argument is clamped into ILog's domain; the clamp moves the result
    // by less than a few Q16 units.
    const int64_t ln = ILog(std::min(ONE + e, 2 * ONE));
    return x >= 0 ? x + ln : ln;
}

int64_t L2Norm(std::vector<int64_t>& x)
{
    int64_t mx = 0;
    for (const int64_t v : x) mx = std::max(mx, v < 0 ? -v : v);
    // The same shift trick as the profile's RMSNorm: keep the sum of squares
    // exact in int64 by shifting the row down first.
    const int shift = std::max(intmodel::BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (const int64_t v : x) {
        const int64_t vs = v >> shift;
        ss += vs * vs;
    }
    const int64_t n = intmodel::ISqrt(ss);
    if (n == 0) {
        std::fill(x.begin(), x.end(), 0);
        return 0;
    }
    const int64_t den = n << shift;
    for (int64_t& v : x) v = intmodel::RDiv(v * ONE, den);
    return den;
}

std::vector<int64_t> Conv1dCausal(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                 const std::vector<int64_t>& w, size_t taps)
{
    assert(x.size() == rows * channels && w.size() == taps * channels);
    std::vector<int64_t> acc(rows * channels, 0);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t j = 0; j < taps; ++j) {
            if (t < j) continue;
            for (size_t c = 0; c < channels; ++c) {
                acc[t * channels + c] += w[j * channels + c] * x[(t - j) * channels + c];
            }
        }
    }
    std::vector<int64_t> out(rows * channels);
    for (size_t i = 0; i < out.size(); ++i) out[i] = intmodel::RDiv(acc[i], ONE);
    return out;
}

void DeltaRule(const std::vector<int64_t>& q, const std::vector<int64_t>& k, const std::vector<int64_t>& v,
               const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
               size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv,
               std::vector<int64_t>& state, std::vector<int64_t>& o)
{
    assert(q.size() == tokens * k_heads * dk);
    assert(k.size() == tokens * k_heads * dk);
    assert(v.size() == tokens * v_heads * dv);
    assert(alpha.size() == tokens * v_heads && beta.size() == tokens * v_heads);
    assert(v_heads % k_heads == 0);
    assert(state.size() == v_heads * dv * dk);
    o.assign(tokens * v_heads * dv, 0);
    const size_t repeat = v_heads / k_heads;
    const int64_t scale = intmodel::AttentionScale(static_cast<uint32_t>(dk));
    std::vector<int64_t> kv(dv), delta(dv);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t h = 0; h < v_heads; ++h) {
            const size_t kh = h / repeat;
            const int64_t a = alpha[t * v_heads + h];
            const int64_t b = beta[t * v_heads + h];
            int64_t* const S = &state[(h * dv) * dk];
            for (size_t i = 0; i < dv * dk; ++i) S[i] = intmodel::RDiv(S[i] * a, ONE);
            for (size_t j = 0; j < dv; ++j) {
                int64_t acc = 0;
                for (size_t i = 0; i < dk; ++i) acc += S[j * dk + i] * k[(t * k_heads + kh) * dk + i];
                kv[j] = intmodel::RDiv(acc, ONE);
            }
            for (size_t j = 0; j < dv; ++j) {
                delta[j] = intmodel::RDiv((v[(t * v_heads + h) * dv + j] - kv[j]) * b, ONE);
            }
            for (size_t j = 0; j < dv; ++j) {
                for (size_t i = 0; i < dk; ++i) {
                    S[j * dk + i] += intmodel::RDiv(delta[j] * k[(t * k_heads + kh) * dk + i], ONE);
                }
            }
            for (size_t j = 0; j < dv; ++j) {
                int64_t acc = 0;
                for (size_t i = 0; i < dk; ++i) acc += S[j * dk + i] * q[(t * k_heads + kh) * dk + i];
                o[(t * v_heads + h) * dv + j] = intmodel::RDiv(intmodel::RDiv(acc, ONE) * scale, ONE);
            }
        }
    }
}

} // namespace deltanet
