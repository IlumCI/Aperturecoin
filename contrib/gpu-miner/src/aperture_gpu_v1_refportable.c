// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// A C shim over the reference's portable BLAKE3 compression.
//
// The reference declares these two functions in a C header without an
// `extern "C"` wrapper (src/crypto/blake3/blake3_impl.h), so a C++ caller
// mangles the names and does not link against the C-compiled reference. This
// file is compiled as C and exposes them under names the host check can call.

#include <crypto/blake3/blake3_impl.h>

void aperture_gpu_v1_ref_compress_in_place(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter,
                                           uint8_t flags)
{
    blake3_compress_in_place_portable(cv, block, block_len, counter, flags);
}

void aperture_gpu_v1_ref_compress_xof(const uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter,
                                      uint8_t flags, uint8_t out[64])
{
    blake3_compress_xof_portable(cv, block, block_len, counter, flags, out);
}
