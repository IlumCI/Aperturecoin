// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef APERTURE_DELTANET_GPU_COMMON_H
#define APERTURE_DELTANET_GPU_COMMON_H

// The integer primitives the Gated DeltaNet kernel and its host check share.
//
// They are the node's, copied exactly (src/model/intmodel.cpp: FloorDiv, RDiv,
// ISqrt, AttentionScale): the profile requires the device and the node to
// agree bit for bit, so the device runs the same arithmetic, not an
// approximation of it. The check also compares against the node's pinned
// golden values, which is what ties this copy to consensus.

#include <cstdint>

#ifdef __CUDACC__
#define DELTANET_HD __host__ __device__
#else
#define DELTANET_HD
#endif

namespace deltanet_gpu {

constexpr int64_t ONE = int64_t{1} << 16;
constexpr int64_t EPS_Q32 = 4295;

DELTANET_HD inline int64_t FloorDiv(int64_t a, int64_t b)
{
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

DELTANET_HD inline int64_t RDiv(int64_t a, int64_t b) { return FloorDiv(2 * a + b, 2 * b); }

/** The floor square root, by the digit-by-digit method (no floating point). */
DELTANET_HD inline int64_t ISqrt(int64_t n)
{
    if (n <= 0) return 0;
    uint64_t x = static_cast<uint64_t>(n);
    uint64_t r = 0;
    uint64_t bit = uint64_t{1} << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<int64_t>(r);
}

/** The number of significant bits (0 for 0), as the profile's BitLen. */
DELTANET_HD inline int BitLen(uint64_t x)
{
    int n = 0;
    while (x) {
        ++n;
        x >>= 1;
    }
    return n;
}

/** exp(z) in Q16 for z <= 0, the profile's IExpNeg polynomial. */
DELTANET_HD inline int64_t IExpNeg(int64_t z)
{
    constexpr int64_t LN2_Q16 = 45426, EXP_A_Q16 = 23495, EXP_B_Q16 = 88670, EXP_C_Q16 = 22544;
    const int64_t k = FloorDiv(-z, LN2_Q16);
    if (k >= 62) return 0;
    const int64_t p = z + k * LN2_Q16;
    const int64_t t = p + EXP_B_Q16;
    const int64_t poly = RDiv(EXP_A_Q16 * RDiv(t * t, ONE), ONE) + EXP_C_Q16;
    return poly >> k;
}

/** The gradient of the SiLU, given its input and dL/d(output). */
DELTANET_HD inline int64_t SiluBwd(int64_t dy, int64_t x)
{
    const int64_t e = IExpNeg(x < 0 ? x : -x);
    const int64_t sig = RDiv(ONE * ONE, ONE + e);
    const int64_t s = x >= 0 ? sig : ONE - sig;
    const int64_t xs = RDiv(x * s, ONE);
    const int64_t term = s + RDiv(xs * (ONE - s), ONE);
    return RDiv(dy * term, ONE);
}

/** The integer 1/sqrt(d) in Q16, as the profile computes it. */
DELTANET_HD inline int64_t AttentionScale(int64_t d)
{
    if (d <= 0) return 0;
    const int64_t r = ISqrt((ONE * ONE) / d);
    const int64_t twice = 2 * r + 1;
    if (d * twice * twice <= 4 * ONE * ONE) return r + 1;
    return r;
}

} // namespace deltanet_gpu

#endif // APERTURE_DELTANET_GPU_COMMON_H
