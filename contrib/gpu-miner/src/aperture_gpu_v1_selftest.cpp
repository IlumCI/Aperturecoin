// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

// Validates the ApertureMatMul v1 GPU kernel against the node's own CPU
// reference (src/crypto/matmulpow.cpp), hash for hash, and measures the
// throughput against it.
//
// Exit codes: 0 all checks passed, 1 mismatch or error, 77 no GPU device.

#include "aperture_gpu_v1.h"

#include <crypto/matmulpow.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

int main()
{
    std::string error;
    const auto devices = aperture_gpu_v1::Devices(&error);
    if (devices.empty()) {
        std::printf("no GPU device available (%s): skipped\n", error.empty() ? "none found" : error.c_str());
        return 77;
    }
    for (const auto& d : devices) {
        std::printf("device %d: %s (sm_%d%d)\n", d.index, d.name.c_str(), d.compute_major, d.compute_minor);
    }

    int failures = 0;
    std::mt19937 rng(7);

    // The proof-of-work hash must be the node's, byte for byte.
    for (const unsigned int n : {16u, 32u, 64u, 128u, 512u}) {
        unsigned char header[80];
        for (auto& b : header) b = static_cast<unsigned char>(rng() & 0xff);
        unsigned char want[32], got[32];
        matmulpow::Hash(header, n, want);
        aperture_gpu_v1::Miner miner(devices[0].index, n);
        miner.Hash(header, got);
        const bool ok = memcmp(want, got, 32) == 0;
        std::printf("n=%4u: %s\n", n, ok ? "bit-identical to the node's reference" : "MISMATCH");
        failures += !ok;
    }

    // Both product paths must give the same hash: the int8 tensor cores and
    // the portable dp4a path, where the device supports them.
    {
        unsigned char header[80];
        for (auto& b : header) b = static_cast<unsigned char>(rng() & 0xff);
        unsigned char want[32], portable[32], tensor[32];
        matmulpow::Hash(header, 512, want);
        aperture_gpu_v1::Miner miner(devices[0].index, 512);
        miner.SetTensorCores(false);
        miner.Hash(header, portable);
        miner.SetTensorCores(true);
        miner.Hash(header, tensor);
        const bool ok = memcmp(want, portable, 32) == 0 && memcmp(want, tensor, 32) == 0;
        std::printf("n= 512 both product paths: %s\n", ok ? "bit-identical to the node's reference" : "MISMATCH");
        failures += !ok;
    }

    // The target comparison: the same hash must be found and not found in the
    // same places as on the CPU.
    {
        const unsigned int n = 512;
        unsigned char header[80];
        for (auto& b : header) b = static_cast<unsigned char>(rng() & 0xff);
        unsigned char pow[32];
        matmulpow::Hash(header, n, pow);

        // A target just above the hash: the hash is below it, so it is found.
        unsigned char target[32];
        memcpy(target, pow, 32);
        {
            // The target is compared as a little-endian number, so the byte
            // order runs from the last byte down.
            int k = 31;
            while (k >= 0 && target[k] == 0xff) --k;
            if (k < 0) {
                target[31] = 0x7f;
            } else {
                ++target[k];
                for (int j = k + 1; j < 32; ++j) target[j] = 0x00;
            }
        }
        aperture_gpu_v1::Miner miner(devices[0].index, n);
        bool found = false;
        miner.HashAndCheck(header, target, found);
        const bool ok = found && memcmp(miner.LastPoWHash(), pow, 32) == 0;
        std::printf("target above the hash: %s\n", ok ? "found, as on the CPU" : "NOT FOUND");
        failures += !ok;

        // A target below the hash: it is not found.
        memcpy(target, pow, 32);
        {
            int k = 31;
            while (k >= 0 && target[k] == 0x00) --k;
            if (k >= 0) {
                --target[k];
                for (int j = k + 1; j < 32; ++j) target[j] = 0xff;
            }
        }
        miner.HashAndCheck(header, target, found);
        std::printf("target below the hash: %s\n", !found ? "not found, as on the CPU" : "FOUND");
        failures += found;
    }

    // Throughput at the production dimension, against the CPU.
    {
        const unsigned int n = 512;
        const int rounds = 20;
        unsigned char header[80] = {0};
        unsigned char out[32];

        aperture_gpu_v1::Miner miner(devices[0].index, n);
        miner.Hash(header, out); // warm up
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            header[0] = static_cast<unsigned char>(i);
            miner.Hash(header, out);
        }
        const double gpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // The same with the int8 tensor cores, where the device has them.
        double tensor_s = 0;
        {
            aperture_gpu_v1::Miner tc(devices[0].index, n);
            tc.SetTensorCores(true);
            tc.Hash(header, out);
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < rounds; ++i) {
                header[0] = static_cast<unsigned char>(i);
                tc.Hash(header, out);
            }
            tensor_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        }

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            header[0] = static_cast<unsigned char>(i);
            matmulpow::Hash(header, n, out);
        }
        const double cpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::printf("n=%u: GPU %.1f hashes/s (%.3f ms/nonce), CPU %.1f hashes/s (%.3f ms/nonce), speedup %.1fx\n", n,
                    rounds / gpu_s, 1000.0 * gpu_s / rounds, rounds / cpu_s, 1000.0 * cpu_s / rounds, cpu_s / gpu_s);
        std::printf("       tensor cores: %.1f hashes/s (%.3f ms/nonce)\n", rounds / tensor_s, 1000.0 * tensor_s / rounds);
    }

    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
