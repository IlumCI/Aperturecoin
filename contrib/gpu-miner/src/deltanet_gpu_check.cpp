// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The Gated DeltaNet device kernel against the node's golden values.
//
// The golden case is the node's own pinned vector (src/test/modelprofile_tests.cpp,
// deltanet_golden): the same inputs, the same expected output and state. So the
// device is checked against consensus, not against itself.
//
// The larger cases compare the device with the node's own reference,
// deltanet::DeltaRule (src/model/deltanet.cpp) - the function
// consensus runs - over several shapes, and with the state carried in and
// out.

#include "deltanet_gpu.h"
#include "deltanet_gpu_common.h"

#include <model/deltanet.h>
#include <model/intmodel.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using deltanet_gpu::ONE;
using deltanet_gpu::RDiv;

bool Check(const char* what, const std::vector<int64_t>& got, const std::vector<int64_t>& want)
{
    if (got == want) return true;
    std::fprintf(stderr, "%s: mismatch\n", what);
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "  at %zu: device %lld, node %lld\n", i,
                         static_cast<long long>(got[i]), static_cast<long long>(want[i]));
            break;
        }
    }
    return false;
}

/** Deterministic pseudo-random values, so the check needs no seed file. */
struct Xorshift {
    uint64_t s{88172645463325252ULL};
    int64_t Next(int64_t bound)
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<int64_t>(s % static_cast<uint64_t>(bound));
    }
};

bool RunCase(size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv, bool nonzero_state)
{
    Xorshift rng;
    std::vector<int64_t> q(tokens * k_heads * dk), k(tokens * k_heads * dk),
        v(tokens * v_heads * dv), alpha(tokens * v_heads), beta(tokens * v_heads),
        state(v_heads * dv * dk, 0);
    for (auto& x : q) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : k) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : v) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : alpha) x = ONE - rng.Next(ONE / 4);
    for (auto& x : beta) x = rng.Next(ONE);
    if (nonzero_state) for (auto& x : state) x = rng.Next(2 * ONE) - ONE;

    // The node's own reference, the function consensus runs.
    std::vector<int64_t> host_state = state;
    std::vector<int64_t> host_o(tokens * v_heads * dv, 0);
    deltanet::DeltaRule(q, k, v, alpha, beta, tokens, k_heads, v_heads, dk, dv,
                                  host_state, host_o);

    std::vector<int64_t> dev_state = state;
    std::vector<int64_t> dev_o(tokens * v_heads * dv, 0);
    std::string error;
    if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, tokens, k_heads, v_heads, dk, dv,
                                dev_state, dev_o, error)) {
        std::fprintf(stderr, "device run failed: %s\n", error.c_str());
        return false;
    }
    return Check("o", dev_o, host_o) && Check("state", dev_state, host_state);
}

bool RunBwdCase(size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv, bool nonzero_state)
{
    Xorshift rng;
    rng.s = 0x9e3779b97f4a7c15ULL;
    const size_t KD = tokens * k_heads * dk, VD = tokens * v_heads * dv, SD = v_heads * dv * dk;
    std::vector<int64_t> q(KD), k(KD), v(VD), alpha(tokens * v_heads), beta(tokens * v_heads),
        d_o(VD), d_state(SD), state0(SD, 0);
    for (auto& x : q) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : k) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : v) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : alpha) x = ONE - rng.Next(ONE / 4);
    for (auto& x : beta) x = rng.Next(ONE);
    for (auto& x : d_o) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : d_state) x = rng.Next(2 * ONE) - ONE;
    if (nonzero_state) for (auto& x : state0) x = rng.Next(2 * ONE) - ONE;

    std::vector<int64_t> h_dq, h_dk, h_dv, h_da, h_db, h_ds;
    deltanet::DeltaRuleBwd(q, k, v, alpha, beta, d_o, d_state, tokens, k_heads, v_heads, dk, dv,
                           state0, h_dq, h_dk, h_dv, h_da, h_db, h_ds);
    std::vector<int64_t> d_dq, d_dk, d_dv, d_da, d_db, d_ds;
    std::string error;
    if (!deltanet_gpu::DeltaRuleBwd(q, k, v, alpha, beta, d_o, d_state, tokens, k_heads, v_heads, dk, dv,
                                   state0, d_dq, d_dk, d_dv, d_da, d_db, d_ds, error)) {
        std::fprintf(stderr, "device backward failed: %s\n", error.c_str());
        return false;
    }
    return Check("dq", d_dq, h_dq) && Check("dk", d_dk, h_dk) && Check("dv", d_dv, h_dv) &&
           Check("dalpha", d_da, h_da) && Check("dbeta", d_db, h_db) && Check("dstate0", d_ds, h_ds);
}

bool RunNormCase(size_t rows, size_t d)
{
    Xorshift rng;
    rng.s = 0x2545f4914f6cdd1dULL;
    std::vector<int64_t> x(rows * d);
    // Spread the magnitudes: the shift in the norm is the range-dependent part.
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.Next(8 * ONE) - 4 * ONE;
    std::vector<int64_t> dev = x;
    std::string error;
    if (!deltanet_gpu::L2NormRows(dev, rows, d, error)) {
        std::fprintf(stderr, "device l2norm failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host = x;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<int64_t> row(host.begin() + r * d, host.begin() + (r + 1) * d);
        deltanet::L2Norm(row);
        std::copy(row.begin(), row.end(), host.begin() + r * d);
    }
    return Check("l2norm", dev, host);
}

bool RunGatesCase(size_t tokens, size_t v_heads)
{
    Xorshift rng;
    rng.s = 0x853c49e6748fea9bULL;
    const size_t n = tokens * v_heads;
    std::vector<int64_t> b(n), a(n), dt(v_heads), a_scale(v_heads);
    for (auto& x : b) x = rng.Next(4 * ONE) - 2 * ONE;
    for (auto& x : a) x = rng.Next(4 * ONE) - 2 * ONE;
    for (auto& x : dt) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : a_scale) x = -(ONE / 4 + rng.Next(ONE));
    std::vector<int64_t> dev_beta, dev_alpha;
    std::string error;
    if (!deltanet_gpu::Gates(b, a, dt, a_scale, tokens, v_heads, dev_beta, dev_alpha, error)) {
        std::fprintf(stderr, "device gates failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host_beta(n), host_alpha(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t h = i % v_heads;
        host_beta[i] = intmodel::Sigmoid(b[i]);
        const int64_t sp = deltanet::Softplus(a[i] + dt[h]);
        host_alpha[i] = intmodel::IExpNeg(intmodel::RDiv(a_scale[h] * sp, ONE));
    }
    return Check("beta", dev_beta, host_beta) && Check("alpha", dev_alpha, host_alpha);
}

apm::Tensor GainTensor(const std::vector<int64_t>& gain)
{
    apm::Tensor t;
    t.dtype = "int64";
    t.shape = {gain.size()};
    t.data = reinterpret_cast<const unsigned char*>(gain.data());
    t.nbytes = gain.size() * sizeof(int64_t);
    return t;
}

bool RunConvCase(size_t tokens, size_t channels, size_t taps)
{
    Xorshift rng;
    rng.s = 0x94d049bb133111ebULL;
    std::vector<int64_t> x(tokens * channels), w(taps * channels), exps(channels);
    for (auto& e : x) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : w) e = rng.Next(2 * 95 + 1) - 95;
    for (auto& e : exps) e = rng.Next(3) - 1;
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::ConvSilu(x, tokens, channels, w, taps, exps, dev, error)) {
        std::fprintf(stderr, "device conv failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host = deltanet::Conv1dCausalWeighted(x, tokens, channels, w, taps, exps);
    for (auto& e : host) e = intmodel::Silu(e);
    return Check("conv", dev, host);
}

bool RunGatedNormCase(size_t tokens, size_t heads, size_t d)
{
    Xorshift rng;
    rng.s = 0xd1b54a32d192ed03ULL;
    const size_t n = tokens * heads * d;
    std::vector<int64_t> o(n), z(n), gain(d);
    for (auto& e : o) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : z) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : gain) e = rng.Next(2 * ONE);
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::GatedNorm(o, z, gain, tokens, heads, d, dev, error)) {
        std::fprintf(stderr, "device gated norm failed: %s\n", error.c_str());
        return false;
    }
    // The node's row norm, over a tensor view of the gain, then silu(z).
    const apm::Tensor gain_t = GainTensor(gain);
    std::vector<int64_t> host(n);
    for (size_t i = 0; i < tokens * heads; ++i) {
        std::vector<int64_t> row(o.begin() + i * d, o.begin() + (i + 1) * d);
        int64_t rms = 0;
        intmodel::RmsNormRowFwd(row.data(), d, gain_t, rms);
        for (size_t c = 0; c < d; ++c) {
            host[i * d + c] = intmodel::RDiv(row[c] * intmodel::Silu(z[i * d + c]), ONE);
        }
    }
    return Check("gated norm", dev, host);
}

} // namespace

int main()
{
    if (!deltanet_gpu::Available()) {
        std::fprintf(stderr, "no GPU\n");
        return 77;
    }

    // The node's pinned golden: the same literals as deltanet_golden.
    {
        const std::vector<int64_t> q{65536, 0, 32768, -32768, 32768, 16384, 0, 65536};
        const std::vector<int64_t> k{58618, 29309, 0, 0, 0, 53511, 26755, -26755};
        const std::vector<int64_t> v{131072, -65536, 0, 32768, 65536, 65536, -131072, 0,
                                    0, 196608, 65536, -65536, -32768, 0, 131072, 65536};
        const std::vector<int64_t> alpha{65536, 57344, 32768, 49152};
        const std::vector<int64_t> beta{65536, 32768, 21845, 65536};
        const std::vector<int64_t> want_o{58618, -29309, 0, 14655, 14655, 14655, -29309, 0,
                                         19133, -16254, -2229, 7013, 11130, 7786, -28947, -6688};
        const std::vector<int64_t> want_s{58618, 22796, -3257, 3257, -29309, 42112, 28383, -28383,
                                         0, 17837, 8918, -8918, 14655, -12137, -9732, 9732,
                                         21982, -23092, -17041, 17041, 21982, 3664, -3664, 3664,
                                         -43963, 99696, 60838, -60838, 0, 53511, 26755, -26755};
        std::vector<int64_t> state(2 * 4 * 4, 0), o(16, 0);
        std::string error;
        if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, 2, 1, 2, 4, 4, state, o, error)) {
            std::fprintf(stderr, "golden case failed: %s\n", error.c_str());
            return 1;
        }
        if (!Check("golden o", o, want_o) || !Check("golden state", state, want_s)) return 1;
    }

    if (!RunCase(5, 2, 4, 8, 8, false)) return 1;
    if (!RunCase(3, 1, 3, 16, 16, true)) return 1;
    if (!RunCase(7, 4, 8, 4, 4, true)) return 1;

    if (!RunBwdCase(2, 1, 2, 4, 4, true)) return 1;
    if (!RunBwdCase(5, 2, 4, 8, 8, false)) return 1;
    if (!RunBwdCase(3, 1, 3, 16, 16, true)) return 1;

    if (!RunNormCase(5, 8)) return 1;
    if (!RunNormCase(3, 32)) return 1;
    if (!RunGatesCase(4, 2)) return 1;
    if (!RunGatesCase(3, 8)) return 1;
    if (!RunConvCase(6, 12, 4)) return 1;
    if (!RunConvCase(4, 8, 2)) return 1;
    if (!RunGatedNormCase(3, 2, 8)) return 1;
    if (!RunGatedNormCase(2, 3, 16)) return 1;

    std::printf("deltanet GPU: ok\n");
    return 0;
}
