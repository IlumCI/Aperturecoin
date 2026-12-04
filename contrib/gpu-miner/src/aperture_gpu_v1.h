// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef APERTURE_GPU_V1_H
#define APERTURE_GPU_V1_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * GPU backend for ApertureMatMul v1 mining (doc/matmulpow.md).
 *
 * The v1 proof of work is:
 *
 *   S      = BLAKE3-XOF("ApertureMatMul/v1" || header, 2*n*n bytes)
 *   A, B   = S[0:n*n], S[n*n:2*n*n] as row-major int8 n x n matrices
 *   C      = A * B, exact integer product with int32 accumulation
 *   digest = BLAKE3(C serialized row-major as int32 little-endian)
 *   pow    = BLAKE3(header || digest)
 *
 * One nonce runs entirely on the device: the XOF, the GEMM, the tree hash of
 * the product, and the final hash.
 *
 * Why this is bit-exact with the CPU reference
 * ---------------------------------------------
 * Every entry of C is at most n * 128 * 128 in absolute value. At the
 * production dimension n = 512 that is 2^23, which is 256 times below the
 * int32 maximum, so no partial sum can overflow. Integer addition is
 * associative and commutative, so the reduction order cannot change the
 * result: the product is bit-identical for any tiling, any split-K and any
 * instruction mix. A GPU kernel therefore agrees with the CPU reference in
 * src/crypto/matmulpow.cpp without a reduction order to pin.
 *
 * That is the property a floating-point GEMM does not have, and it is why a
 * v1 device kernel is tractable.
 *
 * The BLAKE3 side has the same property, but it is established rather than
 * assumed: the tree hash and the compression live in
 * contrib/gpu-miner/src/aperture_gpu_v1_b3.h, which the host check includes
 * too, and the host check compares them against the reference BLAKE3
 * implementation byte for byte.
 */
namespace aperture_gpu_v1 {

struct DeviceInfo {
    int index{0};
    std::string name;
    int compute_major{0}, compute_minor{0};
};

/** Devices visible to the runtime (empty if none or no driver). */
std::vector<DeviceInfo> Devices(std::string* error = nullptr);

class Miner
{
public:
    /** Prepares the device buffers for a matrix dimension n. Throws on failure. */
    Miner(int device, unsigned int n);
    ~Miner();
    Miner(const Miner&) = delete;
    Miner& operator=(const Miner&) = delete;

    /**
     * Enables the int8 tensor-core path for the product.
     *
     * It needs sm_75+ and a dimension that is a multiple of 64 (the
     * production dimension, 512, is); with anything else the portable dp4a
     * path is used, and the result is the same either way.
     */
    void SetTensorCores(bool enabled);

    /**
     * Runs one nonce's hash on the device.
     *
     * out_pow receives the 32-byte proof-of-work hash, which is what the node
     * compares against the target.
     */
    bool Hash(const unsigned char header[80], unsigned char out_pow[32]);

    /**
     * Runs one nonce and compares the proof-of-work hash with the target.
     *
     * The target is the 32-byte little-endian form the node compares against,
     * that is arith_uint256's own byte order (see ArithToUint256).
     *
     * found is set when the hash is at or below the target.
     */
    bool HashAndCheck(const unsigned char header[80], const unsigned char target[32], bool& found);

    /** The proof-of-work hash of the last HashAndCheck call. */
    const unsigned char* LastPoWHash() const { return m_last_pow; }

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    unsigned char m_last_pow[32]{};

    /** Runs one nonce on the device; see Hash. */
    bool RunNonce(const unsigned char header[80], const unsigned char* target, bool have_target);
};

/**
 * Reports where the device math is checked against the consensus reference.
 *
 * The comparison itself lives in contrib/gpu-miner/src/aperture_gpu_v1_checks.h
 * and is run by the aperture_gpu_v1_hostcheck binary, which needs no GPU.
 */
bool DeviceMathCheck(std::string& report);

} // namespace aperture_gpu_v1

#endif // APERTURE_GPU_V1_H
