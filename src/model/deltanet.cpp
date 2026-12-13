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

void L2NormBwd(const std::vector<int64_t>& x, int64_t den, const std::vector<int64_t>& dy,
               std::vector<int64_t>& dx)
{
    dx.assign(x.size(), 0);
    if (den == 0) return;
    std::vector<int64_t> y = x;
    L2Norm(y);
    int64_t dot = 0;
    for (size_t i = 0; i < y.size(); ++i) dot += y[i] * dy[i];
    const int64_t rdot = intmodel::RDiv(dot, ONE);
    for (size_t i = 0; i < y.size(); ++i) {
        dx[i] = intmodel::RDiv((dy[i] - intmodel::RDiv(y[i] * rdot, ONE)) * ONE, den);
    }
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

void DeltaRuleBwd(const std::vector<int64_t>& q, const std::vector<int64_t>& k, const std::vector<int64_t>& v,
                  const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
                  const std::vector<int64_t>& d_o, const std::vector<int64_t>& d_state,
                  size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv,
                  const std::vector<int64_t>& state0,
                  std::vector<int64_t>& d_q, std::vector<int64_t>& d_k, std::vector<int64_t>& d_v,
                  std::vector<int64_t>& d_alpha, std::vector<int64_t>& d_beta,
                  std::vector<int64_t>& d_state0)
{
    assert(q.size() == tokens * k_heads * dk && k.size() == tokens * k_heads * dk);
    assert(v.size() == tokens * v_heads * dv && d_o.size() == tokens * v_heads * dv);
    assert(alpha.size() == tokens * v_heads && beta.size() == tokens * v_heads);
    assert(d_state.size() == v_heads * dv * dk && state0.size() == v_heads * dv * dk);
    assert(v_heads % k_heads == 0);
    const size_t repeat = v_heads / k_heads;
    const int64_t scale = intmodel::AttentionScale(static_cast<uint32_t>(dk));
    const size_t SD = dv * dk;

    // The replay: the state at the start of every token.
    std::vector<std::vector<int64_t>> starts(tokens);
    std::vector<int64_t> A = state0;
    for (size_t t = 0; t < tokens; ++t) {
        starts[t] = A;
        for (size_t h = 0; h < v_heads; ++h) {
            const size_t kh = h / repeat;
            int64_t* const S = &A[h * SD];
            for (size_t i = 0; i < SD; ++i) S[i] = intmodel::RDiv(S[i] * alpha[t * v_heads + h], ONE);
            for (size_t j = 0; j < dv; ++j) {
                int64_t acc = 0;
                for (size_t i = 0; i < dk; ++i) acc += S[j * dk + i] * k[(t * k_heads + kh) * dk + i];
                const int64_t kv = intmodel::RDiv(acc, ONE);
                const int64_t delta = intmodel::RDiv((v[(t * v_heads + h) * dv + j] - kv) * beta[t * v_heads + h], ONE);
                for (size_t i = 0; i < dk; ++i) S[j * dk + i] += intmodel::RDiv(delta * k[(t * k_heads + kh) * dk + i], ONE);
            }
        }
    }

    d_q.assign(q.size(), 0);
    d_k.assign(k.size(), 0);
    d_v.assign(v.size(), 0);
    d_alpha.assign(alpha.size(), 0);
    d_beta.assign(beta.size(), 0);
    std::vector<int64_t> dS = d_state;
    std::vector<int64_t> B(SD), St(SD), G(SD), dB(SD), vm(dv), delta(dv), dsq(dv), ddelta(dv), dvm(dv);
    for (size_t t = tokens; t-- > 0;) {
        for (size_t h = 0; h < v_heads; ++h) {
            const size_t kh = h / repeat;
            const int64_t a = alpha[t * v_heads + h];
            const int64_t b = beta[t * v_heads + h];
            const int64_t* const Aprev = &starts[t][h * SD];
            int64_t* const dSh = &dS[h * SD];
            for (size_t i = 0; i < SD; ++i) B[i] = intmodel::RDiv(Aprev[i] * a, ONE);
            for (size_t j = 0; j < dv; ++j) {
                int64_t acc = 0;
                for (size_t i = 0; i < dk; ++i) acc += B[j * dk + i] * k[(t * k_heads + kh) * dk + i];
                vm[j] = v[(t * v_heads + h) * dv + j] - intmodel::RDiv(acc, ONE);
                delta[j] = intmodel::RDiv(vm[j] * b, ONE);
            }
            // S = B + RDiv(delta k^T, ONE)
            for (size_t j = 0; j < dv; ++j) {
                for (size_t i = 0; i < dk; ++i) {
                    St[j * dk + i] = B[j * dk + i] +
                        intmodel::RDiv(delta[j] * k[(t * k_heads + kh) * dk + i], ONE);
                }
            }
            // o = RDiv(RDiv(S q, ONE) * scale, ONE)
            for (size_t j = 0; j < dv; ++j) dsq[j] = intmodel::RDiv(d_o[(t * v_heads + h) * dv + j] * scale, ONE);
            for (size_t j = 0; j < dv; ++j) {
                for (size_t i = 0; i < dk; ++i) {
                    G[j * dk + i] = dSh[j * dk + i] +
                        intmodel::RDiv(dsq[j] * q[(t * k_heads + kh) * dk + i], ONE);
                }
            }
            for (size_t i = 0; i < dk; ++i) {
                int64_t acc = 0;
                for (size_t j = 0; j < dv; ++j) acc += St[j * dk + i] * dsq[j];
                d_q[(t * k_heads + kh) * dk + i] += intmodel::RDiv(acc, ONE);
            }
            for (size_t j = 0; j < dv; ++j) {
                int64_t acc = 0;
                for (size_t i = 0; i < dk; ++i) acc += G[j * dk + i] * k[(t * k_heads + kh) * dk + i];
                ddelta[j] = intmodel::RDiv(acc, ONE);
            }
            for (size_t i = 0; i < dk; ++i) {
                int64_t acc = 0;
                for (size_t j = 0; j < dv; ++j) acc += G[j * dk + i] * delta[j];
                d_k[(t * k_heads + kh) * dk + i] += intmodel::RDiv(acc, ONE);
            }
            // delta = RDiv(vm * beta, ONE)
            for (size_t j = 0; j < dv; ++j) {
                dvm[j] = intmodel::RDiv(ddelta[j] * b, ONE);
                d_beta[t * v_heads + h] += intmodel::RDiv(ddelta[j] * vm[j], ONE);
                d_v[(t * v_heads + h) * dv + j] += dvm[j];
            }
            // kv = RDiv(B k, ONE)
            for (size_t j = 0; j < dv; ++j) {
                for (size_t i = 0; i < dk; ++i) {
                    dB[j * dk + i] = G[j * dk + i] +
                        intmodel::RDiv(-dvm[j] * k[(t * k_heads + kh) * dk + i], ONE);
                }
            }
            for (size_t i = 0; i < dk; ++i) {
                int64_t acc = 0;
                for (size_t j = 0; j < dv; ++j) acc -= B[j * dk + i] * dvm[j];
                d_k[(t * k_heads + kh) * dk + i] += intmodel::RDiv(acc, ONE);
            }
            // B = RDiv(A * alpha, ONE)
            for (size_t i = 0; i < SD; ++i) {
                dSh[i] = intmodel::RDiv(dB[i] * a, ONE);
                d_alpha[t * v_heads + h] += intmodel::RDiv(dB[i] * Aprev[i], ONE);
            }
        }
    }
    d_state0 = dS;
}

std::vector<int64_t> Conv1dCausalWeighted(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                         const std::vector<int64_t>& w_counts, size_t taps,
                                         const std::vector<int64_t>& exponents)
{
    assert(x.size() == rows * channels && w_counts.size() == taps * channels);
    assert(exponents.size() == channels);
    std::vector<int64_t> acc(rows * channels, 0);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t j = 0; j < taps; ++j) {
            if (t < j) continue;
            for (size_t c = 0; c < channels; ++c) {
                acc[t * channels + c] += w_counts[j * channels + c] * x[(t - j) * channels + c];
            }
        }
    }
    for (size_t t = 0; t < rows; ++t) {
        for (size_t c = 0; c < channels; ++c) {
            const int64_t e = exponents[c];
            acc[t * channels + c] = e >= 0 ? (acc[t * channels + c] << e)
                                          : intmodel::RDiv(acc[t * channels + c], int64_t{1} << -e);
        }
    }
    return acc;
}

std::vector<int64_t> Conv1dCausalBwd(const std::vector<int64_t>& x, size_t rows, size_t channels,
                                    const std::vector<int64_t>& w, size_t taps,
                                    const std::vector<int64_t>& dy,
                                    const std::vector<int64_t>& exponents)
{
    assert(x.size() == rows * channels && w.size() == taps * channels && dy.size() == rows * channels);
    assert(exponents.size() == channels);
    std::vector<int64_t> dx(rows * channels, 0);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t j = 0; j < taps && t >= j; ++j) {
            for (size_t c = 0; c < channels; ++c) {
                dx[(t - j) * channels + c] += w[j * channels + c] * dy[t * channels + c];
            }
        }
    }
    for (size_t t = 0; t < rows; ++t) {
        for (size_t c = 0; c < channels; ++c) {
            const int64_t e = exponents[c];
            dx[t * channels + c] = e >= 0 ? (dx[t * channels + c] << e) : (dx[t * channels + c] >> -e);
        }
    }
    return dx;
}

} // namespace deltanet
