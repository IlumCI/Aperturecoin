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

    std::printf("deltanet GPU: ok\n");
    return 0;
}
