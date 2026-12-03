// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// Host-side check of the ApertureMatMul v1 device math.
//
// The v1 kernel's BLAKE3 and its tree hash live in
// contrib/gpu-miner/src/aperture_gpu_v1_b3.h, which this file includes
// through contrib/gpu-miner/src/aperture_gpu_v1_checks.h. So this check runs
// the *same* functions the device kernels call, against the consensus
// reference (src/crypto/matmulpow.cpp and the reference BLAKE3 library).
// No GPU is needed.
//
// The checks are:
//   - the initialisation vector and the message schedule, byte for byte
//     against the reference's own tables;
//   - the compression function itself, over randomised inputs, against the
//     reference's portable implementation;
//   - the tree hash over the product bytes, at lengths that cover a single
//     chunk, several chunks, a partial chunk and the empty input;
//   - the XOF that generates the two matrices;
//   - the whole proof-of-work hash, against the node's reference.

#include <aperture_gpu_v1_checks.h>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what)
{
    if (ok) {
        std::printf("  ok: %s\n", what.c_str());
    } else {
        std::printf("  FAIL: %s\n", what.c_str());
        failures++;
    }
}

} // namespace

int main()
{
    std::printf("aperture_gpu_v1 host check\n");

    {
        std::string detail;
        Check(aperture_gpu_v1_check::CheckConstants(detail),
              "the initialisation vector and the message permutation match the reference" +
                  (detail.empty() ? "" : " (" + detail + ")"));
    }

    {
        std::string detail;
        Check(aperture_gpu_v1_check::CheckCompression(detail),
              "the compression matches the reference's portable implementation" +
                  (detail.empty() ? "" : " (" + detail + ")"));
    }

    {
        std::string detail;
        size_t n = 0;
        const bool ok = aperture_gpu_v1_check::CheckTree(detail, n);
        Check(ok, "the tree hash matches the reference at " + std::to_string(n) + " lengths" +
                      (ok ? "" : " (" + detail + ")"));
    }

    {
        std::string detail;
        Check(aperture_gpu_v1_check::CheckXof(detail),
              "the matrix XOF matches the reference" + (detail.empty() ? "" : " (" + detail + ")"));
    }

    for (const unsigned int n : {32u, 512u}) {
        std::string detail;
        const bool ok = aperture_gpu_v1_check::CheckPoW(detail, n);
        Check(ok, "the whole v1 proof-of-work hash matches the node's reference at n = " + std::to_string(n) +
                      (ok ? "" : " (" + detail + ")"));
    }

    if (failures) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASSED\n");
    return 0;
}
