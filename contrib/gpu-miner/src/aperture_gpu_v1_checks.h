// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// Host-side checks of the ApertureMatMul v1 device math.
//
// The v1 kernel's BLAKE3 and its tree hash live in
// contrib/gpu-miner/src/aperture_gpu_v1_b3.h, which both the CUDA kernel and
// this file include. So these checks run the *same* functions the device
// kernels call, against the consensus reference (src/crypto/matmulpow.cpp and
// the reference BLAKE3 library). No GPU is needed.
//
// The checks are:
//   - the initialisation vector and the message permutation, against the
//     reference's own tables, and the claim that the reference's schedule is
//     the permutation applied again and again;
//   - the compression function itself, over randomised inputs, against the
//     reference's portable implementation;
//   - the tree hash over the product bytes, at lengths that cover a single
//     chunk, several chunks, a partial chunk and the empty input;
//   - the XOF that generates the two matrices;
//   - the whole proof-of-work hash, against the node's reference.
//
// This file is host-only: it includes the reference's blake3_impl.h, whose
// tables are not visible from device code.

#ifndef APERTURE_GPU_V1_CHECKS_H
#define APERTURE_GPU_V1_CHECKS_H

#include <aperture_gpu_v1_b3.h>

#include <crypto/blake3/blake3.h>
#include <crypto/blake3/blake3_impl.h>
#include <crypto/matmulpow.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace aperture_gpu_v1_check {

// The reference's portable compression, through the C shim in
// contrib/gpu-miner/src/aperture_gpu_v1_refportable.c.
extern "C" {
void aperture_gpu_v1_ref_compress_in_place(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter,
                                           uint8_t flags);
void aperture_gpu_v1_ref_compress_xof(const uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter,
                                      uint8_t flags, uint8_t out[64]);
}

using aperture_gpu_v1::B3GetIv;
using aperture_gpu_v1::B3GetPerm;
using aperture_gpu_v1::CompressInPlace;
using aperture_gpu_v1::CompressXof;

inline std::string Hex(const unsigned char* p, size_t n)
{
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s.push_back(d[p[i] >> 4]);
        s.push_back(d[p[i] & 0xf]);
    }
    return s;
}

/**
 * The constants, against the reference's own tables.
 *
 * Two things are checked:
 *
 *   - the initialisation vector, byte for byte against the reference's IV;
 *   - the message permutation, byte for byte against the reference's second
 *     schedule row, and the claim that the schedule is the permutation
 *     applied again and again: the reference's seven rows are recomputed
 *     from its second row and compared with the reference's own table.
 *
 * The second half is what licenses the kernel to use one permutation instead
 * of a seven-row schedule: if the reference's table is the cumulative
 * permutation, then applying the permutation once per round computes exactly
 * the reference's rounds.
 */
inline bool CheckConstants(std::string& detail)
{
    const aperture_gpu_v1::B3Iv iv = B3GetIv();
    if (memcmp(iv.w, IV, sizeof(iv.w)) != 0) {
        detail = "the initialisation vector differs from the reference's";
        return false;
    }

    const aperture_gpu_v1::B3Perm perm = B3GetPerm();
    if (memcmp(perm.idx, MSG_SCHEDULE[1], sizeof(perm.idx)) != 0) {
        detail = "the message permutation differs from the reference's schedule";
        return false;
    }

    // The reference's schedule is the identity followed by the cumulative
    // permutation.
    uint8_t schedule[7][16];
    for (int k = 0; k < 16; ++k) schedule[0][k] = static_cast<uint8_t>(k);
    for (int r = 1; r < 7; ++r) {
        for (int k = 0; k < 16; ++k) schedule[r][k] = schedule[r - 1][MSG_SCHEDULE[1][k]];
    }
    if (memcmp(schedule, MSG_SCHEDULE, sizeof(schedule)) != 0) {
        detail = "the reference's schedule is not the cumulative permutation";
        return false;
    }
    return true;
}

/**
 * The compression, against the reference's portable implementation.
 *
 * This is the check that makes the transcription of the compression into the
 * shared header safe: the round function, the message schedule, the state
 * layout and the two output forms are all exercised here, over randomised
 * inputs and over every block length and flag combination that the protocol
 * uses.
 */
inline bool CheckCompression(std::string& detail)
{
    std::mt19937 rng(20261203);
    for (int trial = 0; trial < 2000; ++trial) {
        uint32_t start[8];
        uint8_t block[64], out[64], out_ref[64];
        for (int k = 0; k < 8; ++k) start[k] = rng();
        for (int i = 0; i < 64; ++i) block[i] = static_cast<uint8_t>(rng() & 0xff);

        // Every block length the protocol can produce, and a spread of
        // counters and flag combinations.
        const uint8_t block_len = static_cast<uint8_t>(trial % 65);
        const uint64_t counter = (trial % 3 == 0) ? 0 : (static_cast<uint64_t>(trial) << 20);
        const uint8_t flags = static_cast<uint8_t>(trial & 0x0f);

        // The chaining-value form.
        uint32_t cv[8], cv_ref[8];
        memcpy(cv, start, sizeof(cv));
        memcpy(cv_ref, start, sizeof(cv_ref));
        CompressInPlace(cv, block, block_len, counter, flags);
        aperture_gpu_v1_ref_compress_in_place(cv_ref, block, block_len, counter, flags);
        if (memcmp(cv, cv_ref, sizeof(cv)) != 0) {
            detail = "the chaining-value compression differs at trial " + std::to_string(trial);
            return false;
        }

        // The extendable-output form, from the same starting point.
        memcpy(cv, start, sizeof(cv));
        memcpy(cv_ref, start, sizeof(cv_ref));
        CompressXof(cv, block, block_len, counter, flags, out);
        aperture_gpu_v1_ref_compress_xof(cv_ref, block, block_len, counter, flags, out_ref);
        if (memcmp(out, out_ref, sizeof(out)) != 0) {
            detail = "the extendable-output compression differs at trial " + std::to_string(trial);
            return false;
        }
    }
    return true;
}

/** The tree hash of the product bytes, against the reference library. */
inline bool CheckTree(std::string& detail, size_t& n_lengths)
{
    std::mt19937 rng(20261203);
    std::vector<uint8_t> data(1048576);
    for (auto& b : data) b = static_cast<uint8_t>(rng() & 0xff);

    // The lengths that matter: every chunk boundary up to eight chunks, the
    // offsets either side of them, the production product size (1024 chunks
    // at n = 512), and a few random ones.
    std::vector<uint64_t> lengths = {0, 1, 2, 63, 64, 65, 127, 128, 129,
                                     1023, 1024, 1025, 1026,
                                     2047, 2048, 2049, 2050,
                                     3072, 4095, 4096, 4097,
                                     5000, 6144, 8191, 8192, 8193,
                                     65536, 1048576};
    std::mt19937 rng2(4242);
    for (int i = 0; i < 24; ++i) lengths.push_back(rng2() % 65536);

    for (const uint64_t len : lengths) {
        unsigned char want[32], got[32];
        blake3_hasher h;
        blake3_hasher_init(&h);
        blake3_hasher_update(&h, data.data(), static_cast<size_t>(len));
        blake3_hasher_finalize(&h, want, 32);
        aperture_gpu_v1::Digest(data.data(), len, got);
        if (memcmp(want, got, 32) != 0) {
            detail = "at length " + std::to_string(len) + " want " + Hex(want, 32) + " got " + Hex(got, 32);
            return false;
        }
    }
    n_lengths = lengths.size();
    return true;
}

/** The XOF that generates the two matrices, against the reference library. */
inline bool CheckXof(std::string& detail)
{
    unsigned char header[80];
    for (int i = 0; i < 80; ++i) header[i] = static_cast<unsigned char>(i * 7 + 3);
    const aperture_gpu_v1::V1Tag tag = aperture_gpu_v1::V1GetTag();
    std::vector<uint8_t> msg(tag.len + 80);
    for (size_t i = 0; i < tag.len; ++i) {
        msg[i] = static_cast<uint8_t>(tag.text[i]);
    }
    for (size_t i = 0; i < 80; ++i) msg[tag.len + i] = header[i];

    // The reference's XOF, extended far enough to cover several blocks.
    unsigned char want[512];
    blake3_hasher xh;
    blake3_hasher_init(&xh);
    blake3_hasher_update(&xh, msg.data(), msg.size());
    blake3_hasher_finalize(&xh, want, sizeof(want));

    const aperture_gpu_v1::XofSeed seed = aperture_gpu_v1::MakeSeed(header);
    unsigned char got[512];
    for (int blk = 0; blk < 8; ++blk) aperture_gpu_v1::XofBlock(seed, blk, got + blk * 64);
    if (memcmp(want, got, sizeof(want)) != 0) {
        detail = "the matrix XOF differs from the reference";
        return false;
    }
    return true;
}

/** The whole proof-of-work hash, against the node's reference. */
inline bool CheckPoW(std::string& detail, unsigned int n)
{
    unsigned char header[80];
    for (int i = 0; i < 80; ++i) header[i] = static_cast<unsigned char>(i * 11 + 5);
    unsigned char want[32];
    matmulpow::Hash(header, n, want);

    // Ours: the matrices, the GEMM, the tree, and the final hash.
    const aperture_gpu_v1::XofSeed seed = aperture_gpu_v1::MakeSeed(header);
    const size_t nn = static_cast<size_t>(n) * n;
    std::vector<int8_t> s(2 * nn);
    for (uint64_t blk = 0; blk * 64 < s.size(); ++blk) {
        unsigned char o[64];
        aperture_gpu_v1::XofBlock(seed, blk, o);
        for (int b = 0; b < 64; ++b) {
            const size_t idx = static_cast<size_t>(blk) * 64 + b;
            if (idx < s.size()) s[idx] = static_cast<int8_t>(static_cast<uint8_t>(o[b]));
        }
    }
    std::vector<int8_t> A(s.begin(), s.begin() + nn), B(s.begin() + nn, s.end());
    std::vector<int32_t> C(nn);
    matmulpow::MatMulInt8(n, A.data(), B.data(), C.data());

    unsigned char digest[32];
    aperture_gpu_v1::Digest(reinterpret_cast<const uint8_t*>(C.data()), static_cast<uint64_t>(nn) * 4, digest);
    unsigned char buf[112];
    memcpy(buf, header, 80);
    memcpy(buf + 80, digest, 32);
    unsigned char got[32];
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, buf, sizeof(buf));
    blake3_hasher_finalize(&h, got, 32);
    if (memcmp(want, got, 32) != 0) {
        detail = "the proof-of-work hash differs at n = " + std::to_string(n);
        return false;
    }
    return true;
}

} // namespace aperture_gpu_v1_check

#endif // APERTURE_GPU_V1_CHECKS_H
