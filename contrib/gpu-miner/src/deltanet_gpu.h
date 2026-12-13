// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef APERTURE_DELTANET_GPU_H
#define APERTURE_DELTANET_GPU_H

#include <cstdint>
#include <string>
#include <vector>

/**
 * The Gated DeltaNet recurrence on the device (doc/protocol-model-v3.md).
 *
 * The CPU twin is deltanet::DeltaRule (src/model/deltanet.cpp). The recurrence
 * is sequential over tokens, but every v column of the state is independent:
 * delta_j depends on column j only, so one thread owns one column and the
 * device is parallel over (v head, column). That also makes the result
 * bit-identical to the node's - the per-thread arithmetic is the same
 * expression in the same order, with no cross-thread reduction at all.
 */
namespace deltanet_gpu {

/** Whether the device is there at all (the check exits 77 if it is not). */
bool Available();

/**
 * Run the recurrence on the device.
 *
 * q, k: tokens x k_heads x dk. v: tokens x v_heads x dv. alpha, beta:
 * tokens x v_heads. state: v_heads x dv x dk, carried in and out. o:
 * tokens x v_heads x dv.
 *
 * Returns false with a reason if the launch fails or there is no device.
 */
bool DeltaRule(const std::vector<int64_t>& q, const std::vector<int64_t>& k,
               const std::vector<int64_t>& v, const std::vector<int64_t>& alpha,
               const std::vector<int64_t>& beta, size_t tokens, size_t k_heads, size_t v_heads,
               size_t dk, size_t dv, std::vector<int64_t>& state, std::vector<int64_t>& o,
               std::string& error);

} // namespace deltanet_gpu

#endif // APERTURE_DELTANET_GPU_H
