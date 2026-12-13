// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The Gated DeltaNet recurrence on the device.
//
// One thread owns one column j of the state - the whole dk vector S[j][:] in
// global memory - and runs the token loop for it. The columns are independent
// (the delta of column j is S[j] . k, which reads column j only), so this is
// parallel over (v head, j) with no reduction across threads, and every
// per-thread sum is in increasing i order, exactly like the node's
// deltanet::DeltaRule. The result is therefore bit-identical by construction,
// and the check compares it to the node's pinned golden values.
//
// The state is kept in the caller's global buffer rather than registers or
// shared memory: dk is a runtime value and a 128-column state is 128 KiB per
// block, more than a block may hold. A register-resident version with dk as a
// template parameter is the throughput follow-up; this one is the exact one.

#include "deltanet_gpu.h"

#include "deltanet_gpu_common.h"

#include <cstring>
#include <stdexcept>

#ifdef APERTURE_HIP
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuGetErrorString hipGetErrorString
#define gpuDeviceSynchronize hipDeviceSynchronize
#else
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuGetErrorString cudaGetErrorString
#define gpuDeviceSynchronize cudaDeviceSynchronize
#endif

namespace deltanet_gpu {

namespace {

__global__ void delta_rule_kernel(const int64_t* q, const int64_t* k, const int64_t* v,
                                 const int64_t* alpha, const int64_t* beta,
                                 int64_t* state, int64_t* o,
                                 int tokens, int k_heads, int v_heads, int dk, int dv)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= dv) return;
    const int repeat = v_heads / k_heads;
    const int kh = h / repeat;
    const int64_t scale = AttentionScale(dk);
    int64_t* const S = state + (static_cast<size_t>(h) * dv + j) * dk;
    for (int t = 0; t < tokens; ++t) {
        const int64_t a = alpha[t * v_heads + h];
        for (int i = 0; i < dk; ++i) S[i] = RDiv(S[i] * a, ONE);
        int64_t acc = 0;
        for (int i = 0; i < dk; ++i) acc += S[i] * k[(t * k_heads + kh) * dk + i];
        const int64_t kv = RDiv(acc, ONE);
        const int64_t b = beta[t * v_heads + h];
        const int64_t delta = RDiv((v[(t * v_heads + h) * dv + j] - kv) * b, ONE);
        for (int i = 0; i < dk; ++i) S[i] += RDiv(delta * k[(t * k_heads + kh) * dk + i], ONE);
        int64_t acc2 = 0;
        for (int i = 0; i < dk; ++i) acc2 += S[i] * q[(t * k_heads + kh) * dk + i];
        o[(t * v_heads + h) * dv + j] = RDiv(RDiv(acc2, ONE) * scale, ONE);
    }
}

bool Upload(int64_t*& dst, const std::vector<int64_t>& src, std::string& error)
{
    if (gpuMalloc(reinterpret_cast<void**>(&dst), src.size() * sizeof(int64_t)) != gpuSuccess) {
        error = "device allocation failed";
        return false;
    }
    if (gpuMemcpy(dst, src.data(), src.size() * sizeof(int64_t), gpuMemcpyHostToDevice) != gpuSuccess) {
        error = "device upload failed";
        return false;
    }
    return true;
}

} // namespace

bool Available()
{
    int count = 0;
#ifdef APERTURE_HIP
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
#else
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
#endif
    return count > 0;
}

bool DeltaRule(const std::vector<int64_t>& q, const std::vector<int64_t>& k,
               const std::vector<int64_t>& v, const std::vector<int64_t>& alpha,
               const std::vector<int64_t>& beta, size_t tokens, size_t k_heads, size_t v_heads,
               size_t dk, size_t dv, std::vector<int64_t>& state, std::vector<int64_t>& o,
               std::string& error)
{
    if (q.size() != tokens * k_heads * dk || k.size() != q.size() ||
        v.size() != tokens * v_heads * dv || alpha.size() != tokens * v_heads ||
        beta.size() != tokens * v_heads || state.size() != v_heads * dv * dk) {
        error = "the recurrence's inputs have the wrong shape";
        return false;
    }
    if (dv > 1024) {
        // One thread per v column, so a block has to hold them all. Not a
        // limit the profile's shapes reach; the launch would fail silently
        // otherwise.
        error = "dv exceeds the kernel's block size";
        return false;
    }
    int64_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_alpha = nullptr, *d_beta = nullptr,
            *d_state = nullptr, *d_o = nullptr;
    bool ok = Upload(d_q, q, error) && Upload(d_k, k, error) && Upload(d_v, v, error) &&
              Upload(d_alpha, alpha, error) && Upload(d_beta, beta, error) &&
              Upload(d_state, state, error);
    if (ok && gpuMalloc(reinterpret_cast<void**>(&d_o), o.size() * sizeof(int64_t)) != gpuSuccess) {
        error = "device allocation failed";
        ok = false;
    }
    if (ok) {
        delta_rule_kernel<<<static_cast<unsigned int>(v_heads), static_cast<unsigned int>(dv)>>>(
            d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
            static_cast<int>(tokens), static_cast<int>(k_heads), static_cast<int>(v_heads),
            static_cast<int>(dk), static_cast<int>(dv));
        const gpuError_t err = gpuDeviceSynchronize();
        if (err != gpuSuccess) {
            error = std::string("the kernel failed: ") + gpuGetErrorString(err);
            ok = false;
        }
    }
    if (ok) {
        ok = gpuMemcpy(state.data(), d_state, state.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             gpuMemcpy(o.data(), d_o, o.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "device download failed";
    }
    gpuFree(d_q);
    gpuFree(d_k);
    gpuFree(d_v);
    gpuFree(d_alpha);
    gpuFree(d_beta);
    gpuFree(d_state);
    gpuFree(d_o);
    return ok;
}

} // namespace deltanet_gpu
