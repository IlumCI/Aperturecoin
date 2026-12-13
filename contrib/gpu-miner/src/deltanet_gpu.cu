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

namespace aperture_gpu_forward {
// The device-side weight matmul, from aperture_gpu_forward.cu: a chain of ops
// keeps its buffers on the device, so it calls the device form directly.
void LinearOpDevice(const int64_t* d_in, const int8_t* d_w, const int64_t* d_wscale, size_t T, size_t din,
                    size_t dout, unsigned group, int64_t qmax, int64_t ws_shift, int64_t* d_out,
                    int8_t* d_q, int64_t* d_m, int32_t* d_acc);
} // namespace aperture_gpu_forward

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

/**
 * The recurrence's backward.
 *
 * The block replays the forward first, writing every token's incoming state
 * to a global scratch (a column's history is dk values per token). Then, in
 * reverse, each thread owns one column: G, delta, dvm, dB and the column's
 * dS update are column-local, and the terms that sum over columns (dq, dk,
 * dalpha, dbeta) go through shared-memory atomics. Integer addition is
 * exact, so the atomic order does not matter; the one RDiv the node applies
 * to each dq/dk sum is applied once, by thread 0, after a barrier - which is
 * where the node applies it too.
 */
__global__ void delta_rule_bwd_kernel(
    const int64_t* q, const int64_t* k, const int64_t* v,
    const int64_t* alpha, const int64_t* beta,
    const int64_t* d_o, const int64_t* d_state,
    const int64_t* state0,
    int64_t* starts, int64_t* d_q, int64_t* d_k, int64_t* d_v,
    int64_t* d_alpha, int64_t* d_beta, int64_t* d_state0,
    int tokens, int k_heads, int v_heads, int dk, int dv)
{
    extern __shared__ int64_t sh[];
    int64_t* const sh_dq = sh;                 // dk
    int64_t* const sh_dk = sh + dk;            // dk, the G term
    int64_t* const sh_dkb = sh + 2 * dk;       // dk, the B term (rounded apart)
    int64_t* sh_dalpha = sh + 3 * dk;          // 1
    int64_t* sh_dbeta = sh + 3 * dk + 1;       // 1

    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= dv) return;
    const int repeat = v_heads / k_heads;
    const int kh = h / repeat;
    const int64_t scale = AttentionScale(dk);
    const size_t HV = static_cast<size_t>(v_heads) * dv * dk;
    int64_t* const S = d_state0 + (static_cast<size_t>(h) * dv + j) * dk;
    int64_t* const hist = starts + (static_cast<size_t>(h) * dv + j) * dk;

    // The replay: the incoming state of every token, from state0.
    for (int i = 0; i < dk; ++i) S[i] = state0[(static_cast<size_t>(h) * dv + j) * dk + i];
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < dk; ++i) hist[static_cast<size_t>(t) * HV + i] = S[i];
        const int64_t a = alpha[t * v_heads + h];
        for (int i = 0; i < dk; ++i) S[i] = RDiv(S[i] * a, ONE);
        int64_t acc = 0;
        for (int i = 0; i < dk; ++i) acc += S[i] * k[(t * k_heads + kh) * dk + i];
        const int64_t kv = RDiv(acc, ONE);
        const int64_t b = beta[t * v_heads + h];
        const int64_t delta = RDiv((v[(t * v_heads + h) * dv + j] - kv) * b, ONE);
        for (int i = 0; i < dk; ++i) S[i] += RDiv(delta * k[(t * k_heads + kh) * dk + i], ONE);
    }

    // The state gradient after the last token is the caller's; the working
    // column lives in d_state0 and ends as the initial state's gradient.
    for (int i = 0; i < dk; ++i) S[i] = d_state[(static_cast<size_t>(h) * dv + j) * dk + i];

    for (int t = tokens - 1; t >= 0; --t) {
        for (int i = j; i < dk; i += dv) {
            sh_dq[i] = 0;
            sh_dk[i] = 0;
            sh_dkb[i] = 0;
        }
        if (j == 0) {
            sh_dalpha[0] = 0;
            sh_dbeta[0] = 0;
        }
        __syncthreads();

        const int64_t* const Aprev = hist + static_cast<size_t>(t) * HV;
        const int64_t a = alpha[t * v_heads + h];
        const int64_t b = beta[t * v_heads + h];
        const int64_t* const kt = k + (t * k_heads + kh) * dk;
        const int64_t* const qt = q + (t * k_heads + kh) * dk;

        // B = the decayed incoming state, kv = B . k, delta = (v - kv) beta.
        int64_t kv = 0;
        for (int i = 0; i < dk; ++i) kv += RDiv(Aprev[i] * a, ONE) * kt[i];
        kv = RDiv(kv, ONE);
        const int64_t vm = v[(t * v_heads + h) * dv + j] - kv;
        const int64_t delta = RDiv(vm * b, ONE);
        const int64_t dsq = RDiv(d_o[(t * v_heads + h) * dv + j] * scale, ONE);

        // G = dS + dsq q.
        // ddelta = G . k, and the dq and dk terms the node sums over columns.
        int64_t ddelta = 0;
        for (int i = 0; i < dk; ++i) {
            const int64_t G = S[i] + RDiv(dsq * qt[i], ONE);
            ddelta += G * kt[i];
        }
        ddelta = RDiv(ddelta, ONE);
        const int64_t dvm = RDiv(ddelta * b, ONE);
        atomicAdd(reinterpret_cast<unsigned long long*>(sh_dbeta),
                  static_cast<unsigned long long>(RDiv(ddelta * vm, ONE)));

        int64_t dalpha_local = 0;
        for (int i = 0; i < dk; ++i) {
            const int64_t B = RDiv(Aprev[i] * a, ONE);
            const int64_t G = S[i] + RDiv(dsq * qt[i], ONE);
            const int64_t St = B + RDiv(delta * kt[i], ONE);
            atomicAdd(reinterpret_cast<unsigned long long*>(&sh_dq[i]), static_cast<unsigned long long>(St * dsq));
            atomicAdd(reinterpret_cast<unsigned long long*>(&sh_dk[i]), static_cast<unsigned long long>(G * delta));
            const int64_t dB = G + RDiv(-dvm * kt[i], ONE);
            atomicAdd(reinterpret_cast<unsigned long long*>(&sh_dkb[i]),
                      static_cast<unsigned long long>(B * (-dvm)));
            dalpha_local += RDiv(dB * Aprev[i], ONE);
            S[i] = RDiv(dB * a, ONE);
        }
        d_v[(t * v_heads + h) * dv + j] += dvm;
        atomicAdd(reinterpret_cast<unsigned long long*>(sh_dalpha),
                  static_cast<unsigned long long>(dalpha_local));
        __syncthreads();

        if (j == 0) {
            const size_t kbase = (static_cast<size_t>(t) * k_heads + kh) * dk;
            for (int i = 0; i < dk; ++i) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_q[kbase + i]),
                          static_cast<unsigned long long>(RDiv(sh_dq[i], ONE)));
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_k[kbase + i]),
                          static_cast<unsigned long long>(RDiv(sh_dk[i], ONE)));
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_k[kbase + i]),
                          static_cast<unsigned long long>(RDiv(sh_dkb[i], ONE)));
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_alpha[t * v_heads + h]),
                      static_cast<unsigned long long>(sh_dalpha[0]));
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_beta[t * v_heads + h]),
                      static_cast<unsigned long long>(sh_dbeta[0]));
        }
        __syncthreads();
    }
}

__device__ int64_t Sigmoid(int64_t x)
{
    const int64_t e = IExpNeg(x < 0 ? x : -x);
    const int64_t s = RDiv(ONE * ONE, ONE + e);
    return x >= 0 ? s : ONE - s;
}

__device__ int64_t Silu(int64_t x) { return RDiv(x * Sigmoid(x), ONE); }

/**
 * The layer's conv, the weight's exponent, and the SiLU: one thread per
 * channel, sequential over the tokens, so the accumulation order is the
 * node's.
 */
__global__ void conv_silu_kernel(const int64_t* x, const int64_t* w, const int64_t* exps,
                                int64_t* y, int64_t* pre_silu, int tokens, int channels, int taps)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    for (int t = 0; t < tokens; ++t) {
        int64_t acc = 0;
        for (int j = 0; j < taps; ++j) {
            if (t < j) continue;
            acc += w[j * channels + ch] * x[(t - j) * channels + ch];
        }
        const int64_t e = exps[ch];
        acc = e >= 0 ? (acc << e) : RDiv(acc, int64_t{1} << -e);
        if (pre_silu) pre_silu[t * channels + ch] = acc;
        y[t * channels + ch] = Silu(acc);
    }
}

/**
 * The z-gated output norm: one thread per (token, v head) row, the row
 * processed sequentially, exactly the node's RmsNormRowFwd times silu(z).
 */
__global__ void gated_norm_kernel(const int64_t* o, const int64_t* z, const int64_t* gain,
                                 int64_t* y, int64_t* rms_out, int tokens, int heads, int d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads) return;
    const int64_t* const orow = o + static_cast<size_t>(i) * d;
    const int64_t* const zrow = z + static_cast<size_t>(i) * d;
    int64_t mx = 0;
    for (int c = 0; c < d; ++c) mx = max(mx, orow[c] < 0 ? -orow[c] : orow[c]);
    const int shift = max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (int c = 0; c < d; ++c) {
        const int64_t xs = orow[c] >> shift;
        ss += xs * xs;
    }
    const int64_t mean = ss / d;
    int64_t rms = ISqrt(mean + (EPS_Q32 >> min(2 * shift, 62)));
    rms = max(rms, int64_t{1}) << shift;
    if (rms_out) rms_out[i] = rms;
    for (int c = 0; c < d; ++c) {
        const int64_t n = RDiv(orow[c] * gain[c], rms);
        y[static_cast<size_t>(i) * d + c] = RDiv(n * Silu(zrow[c]), ONE);
    }
}

/**
 * The recurrence with the state in registers: dk is a compile-time constant,
 * so each thread's column is an array the compiler keeps in registers (or
 * spills to local memory when dk is large), not a global buffer re-read every
 * token. Same arithmetic, same order, so the result is identical by
 * construction.
 */
template <int DK>
__global__ void delta_rule_kernel_reg(const int64_t* q, const int64_t* k, const int64_t* v,
                                     const int64_t* alpha, const int64_t* beta,
                                     int64_t* state, int64_t* o,
                                     int tokens, int k_heads, int v_heads, int dv)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= dv) return;
    const int repeat = v_heads / k_heads;
    const int kh = h / repeat;
    const int64_t scale = AttentionScale(DK);
    int64_t* const Sg = state + (static_cast<size_t>(h) * dv + j) * DK;
    int64_t S[DK];
    for (int i = 0; i < DK; ++i) S[i] = Sg[i];
    // The token's k and q rows are the same for every thread of the block, so
    // they are staged once in shared memory instead of read from global three
    // times each per thread.
    __shared__ int64_t sh_k[DK], sh_q[DK];
    for (int t = 0; t < tokens; ++t) {
        if (j < DK) {
            sh_k[j] = k[(t * k_heads + kh) * DK + j];
            sh_q[j] = q[(t * k_heads + kh) * DK + j];
        }
        __syncthreads();
        const int64_t a = alpha[t * v_heads + h];
        for (int i = 0; i < DK; ++i) S[i] = RDiv(S[i] * a, ONE);
        int64_t acc = 0;
        for (int i = 0; i < DK; ++i) acc += S[i] * sh_k[i];
        const int64_t kv = RDiv(acc, ONE);
        const int64_t b = beta[t * v_heads + h];
        const int64_t delta = RDiv((v[(t * v_heads + h) * dv + j] - kv) * b, ONE);
        for (int i = 0; i < DK; ++i) S[i] += RDiv(delta * sh_k[i], ONE);
        int64_t acc2 = 0;
        for (int i = 0; i < DK; ++i) acc2 += S[i] * sh_q[i];
        o[(t * v_heads + h) * dv + j] = RDiv(RDiv(acc2, ONE) * scale, ONE);
        __syncthreads();
    }
    for (int i = 0; i < DK; ++i) Sg[i] = S[i];
}

/**
 * L2-normalize every row of x, one thread per row.
 *
 * The row is a sequential sum and a sequential division, exactly the
 * node's L2Norm (src/model/deltanet.cpp), so one thread per row keeps the
 * arithmetic order and the result exact.
 */
/** The row norm forward, exactly the node's RmsNormRowFwd. */
__global__ void norm_rows_kernel(const int64_t* x, const int64_t* gain, int64_t* y, int64_t* rms_out,
                                int rows, int d)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int64_t* const xr = x + static_cast<size_t>(r) * d;
    int64_t* const yr = y + static_cast<size_t>(r) * d;
    int64_t mx = 0;
    for (int c = 0; c < d; ++c) mx = max(mx, xr[c] < 0 ? -xr[c] : xr[c]);
    const int shift = max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (int c = 0; c < d; ++c) {
        const int64_t xs = xr[c] >> shift;
        ss += xs * xs;
    }
    const int64_t mean = ss / d;
    int64_t rms = ISqrt(mean + (EPS_Q32 >> min(2 * shift, 62)));
    rms = max(rms, int64_t{1}) << shift;
    if (rms_out) rms_out[r] = rms;
    for (int c = 0; c < d; ++c) yr[c] = RDiv(xr[c] * gain[c], rms);
}

/** The conv's input: [q | k | v] per token, from the three projections. */
__global__ void concat_qkv_kernel(const int64_t* qp, const int64_t* kp, const int64_t* vp, int64_t* mixed,
                                 int tokens, int KD, int VD)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int CH = 2 * KD + VD;
    if (idx >= tokens * CH) return;
    const int t = idx / CH;
    const int ch = idx % CH;
    mixed[idx] = ch < KD ? qp[t * KD + ch]
               : ch < 2 * KD ? kp[t * KD + ch - KD]
                             : vp[t * VD + ch - 2 * KD];
}

/** The conv's output split back into q, k and v. */
__global__ void split_qkv_kernel(const int64_t* conv, int64_t* q, int64_t* k, int64_t* v,
                                int tokens, int KD, int VD)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int CH = 2 * KD + VD;
    if (idx >= tokens * CH) return;
    const int t = idx / CH;
    const int ch = idx % CH;
    if (ch < KD) q[t * KD + ch] = conv[idx];
    else if (ch < 2 * KD) k[t * KD + ch - KD] = conv[idx];
    else v[t * VD + ch - 2 * KD] = conv[idx];
}

__global__ void l2norm_rows_kernel(int64_t* x, int64_t* den_out, int rows, int d)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int64_t* const row = x + static_cast<size_t>(r) * d;
    int64_t mx = 0;
    for (int i = 0; i < d; ++i) mx = max(mx, row[i] < 0 ? -row[i] : row[i]);
    const int shift = max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (int i = 0; i < d; ++i) {
        const int64_t v = row[i] >> shift;
        ss += v * v;
    }
    const int64_t n = ISqrt(ss);
    const int64_t den = n << shift;
    if (den_out) den_out[r] = den;
    if (n == 0) {
        for (int i = 0; i < d; ++i) row[i] = 0;
        return;
    }
    for (int i = 0; i < d; ++i) row[i] = RDiv(row[i] * ONE, den);
}

/** ln(y) in Q16 for y in [ONE, 2 * ONE], the node's ILog series. */
__device__ int64_t ILog(int64_t y)
{
    constexpr int TERMS[] = {3, 5, 7, 9, 11, 13};
    const int64_t z = RDiv((y - ONE) * ONE, y + ONE);
    const int64_t z2 = RDiv(z * z, ONE);
    int64_t total = z, term = z;
    for (const int n : TERMS) {
        term = RDiv(term * z2, ONE);
        total += RDiv(term, n);
    }
    return 2 * total;
}

/**
 * The gates, one thread per (token, v head): beta = sigmoid(b), and
 * alpha = exp(-A softplus(a + dt)) with A >= 0.
 */
__global__ void gates_kernel(const int64_t* b, const int64_t* a, const int64_t* dt,
                             const int64_t* a_scale, int64_t* beta, int64_t* alpha,
                             int tokens, int v_heads)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * v_heads) return;
    const int h = i % v_heads;
    const int64_t bv = b[i];
    const int64_t e = IExpNeg(bv < 0 ? bv : -bv);
    const int64_t sig = RDiv(ONE * ONE, ONE + e);
    beta[i] = bv >= 0 ? sig : ONE - sig;
    const int64_t x = a[i] + dt[h];
    const int64_t ax = x < 0 ? -x : x;
    const int64_t ee = IExpNeg(-ax);
    const int64_t ln = ILog(min(ONE + ee, 2 * ONE));
    const int64_t sp = x >= 0 ? x + ln : ln;
    alpha[i] = IExpNeg(RDiv(a_scale[h] * sp, ONE));
}

__global__ void l2norm_bwd_rows_kernel(const int64_t* x, const int64_t* den, const int64_t* dy,
                                      int64_t* dx, int rows, int d)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int64_t* const xr = x + static_cast<size_t>(r) * d;
    const int64_t* const yr = dy + static_cast<size_t>(r) * d;
    int64_t* const dr = dx + static_cast<size_t>(r) * d;
    const int64_t dn = den[r];
    if (dn == 0) {
        for (int i = 0; i < d; ++i) dr[i] = 0;
        return;
    }
    int64_t mx = 0;
    for (int i = 0; i < d; ++i) mx = max(mx, xr[i] < 0 ? -xr[i] : xr[i]);
    const int shift = max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (int i = 0; i < d; ++i) {
        const int64_t v = xr[i] >> shift;
        ss += v * v;
    }
    const int64_t den2 = ISqrt(ss) << shift;
    int64_t dot = 0;
    for (int i = 0; i < d; ++i) dot += RDiv(xr[i] * ONE, den2) * yr[i];
    const int64_t rdot = RDiv(dot, ONE);
    for (int i = 0; i < d; ++i) {
        const int64_t y = RDiv(xr[i] * ONE, den2);
        dr[i] = RDiv((yr[i] - RDiv(y * rdot, ONE)) * ONE, dn);
    }
}

/**
 * The conv's input gradient: the SiLU's, then the conv's adjoint with the
 * weight's exponent applied the way Conv1dCausalBwd applies it.
 */
__global__ void conv_silu_bwd_kernel(const int64_t* w, const int64_t* exps, const int64_t* conv_pre,
                                    const int64_t* dy, int64_t* dx, int tokens, int channels, int taps)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    const int64_t e = exps[ch];
    for (int t = 0; t < tokens; ++t) {
        int64_t acc = 0;
        for (int j = 0; j < taps && t + j < tokens; ++j) {
            acc += w[j * channels + ch] * SiluBwd(dy[(t + j) * channels + ch], conv_pre[(t + j) * channels + ch]);
        }
        dx[t * channels + ch] = e >= 0 ? (acc << e) : (acc >> -e);
    }
}

/** The gates' gradients, one thread per (token, v head). */
__global__ void gates_bwd_kernel(const int64_t* dalpha, const int64_t* dbeta, const int64_t* alpha,
                                const int64_t* beta, const int64_t* a_arg, const int64_t* a_scale,
                                int64_t* da, int64_t* db, int tokens, int v_heads)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * v_heads) return;
    const int h = i % v_heads;
    const int64_t sg = beta[i];
    db[i] = RDiv(dbeta[i] * RDiv(sg * (ONE - sg), ONE), ONE);
    const int64_t dgate = RDiv(dalpha[i] * alpha[i], ONE);
    const int64_t dsp = RDiv(dgate * a_scale[h], ONE);
    const int64_t e = IExpNeg(a_arg[i] < 0 ? a_arg[i] : -a_arg[i]);
    const int64_t sig = RDiv(ONE * ONE, ONE + e);
    const int64_t s = a_arg[i] >= 0 ? sig : ONE - sig;
    da[i] = RDiv(dsp * s, ONE);
}

/**
 * The z-gated norm's gradient: one thread per row, the row sequential. The
 * rms is the forward's, as the node's cache keeps it.
 */
__global__ void gated_norm_bwd_kernel(const int64_t* dy, const int64_t* o, const int64_t* z,
                                     const int64_t* gain, const int64_t* rms_in,
                                     int64_t* d_o, int64_t* dz, int tokens, int heads, int d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads) return;
    const size_t base = static_cast<size_t>(i) * d;
    const int64_t rms = rms_in[i];
    // The row norm's S, exactly the node's: each product is rounded to Q16
    // before the gain and the sum.
    int64_t S = 0;
    for (int c = 0; c < d; ++c) {
        const int64_t dn = RDiv(dy[base + c] * Silu(z[base + c]), ONE);
        S += RDiv(dn * o[base + c], ONE) * gain[c];
    }
    const int64_t bcoef = RDiv(S, rms * d);
    for (int c = 0; c < d; ++c) {
        const int64_t n = RDiv(o[base + c] * gain[c], rms);
        const int64_t dn = RDiv(dy[base + c] * Silu(z[base + c]), ONE);
        dz[base + c] = SiluBwd(RDiv(dy[base + c] * n, ONE), z[base + c]);
        const int64_t term1 = RDiv(dn * gain[c], rms);
        const int64_t a = RDiv(RDiv(o[base + c] * gain[c], rms) * ONE, rms);
        d_o[base + c] = term1 - RDiv(a * bcoef, ONE);
    }
}

__device__ int64_t WeightScaleDev(const int64_t* ws, int o, int ws_shift)
{
    const int64_t e = ws[o] + ws_shift;
    return (e < 0 || e > 62) ? 0 : (int64_t{1} << e);
}

/** dacc[t][o][g] = rdiv(rdiv(dy * s, 2^shift) * m_g, qmax), one thread each. */
__global__ void linear_bwd_dacc_kernel(const int64_t* dy, const int64_t* m, const int64_t* ws,
                                      int64_t* dacc, int T, int dout, int ng, int qmax, int ws_shift)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * dout * ng) return;
    const int g = idx % ng;
    const int o = (idx / ng) % dout;
    const int t = idx / (ng * dout);
    const int64_t s = WeightScaleDev(ws, o, ws_shift);
    dacc[idx] = RDiv(RDiv(dy[t * dout + o] * s, int64_t{1} << ws_shift) * m[t * ng + g], qmax);
}

/** dx[t][k] = rdiv(sum_o dacc * w, m_g), one thread per (t, k). */
__global__ void linear_bwd_dx_kernel(const int64_t* dacc, const int8_t* w, const int64_t* m,
                                    int64_t* dx, int T, int din, int dout, int ng, int group, int qmax)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * din) return;
    const int t = idx / din;
    const int kk = idx % din;
    const int g = kk / group;
    int64_t acc = 0;
    for (int o = 0; o < dout; ++o) acc += dacc[(t * dout + o) * ng + g] * w[o * din + kk];
    dx[idx] = RDiv(acc * qmax, m[t * ng + g]);
}

/** dw[o][k] = sum_t dy[t][o] * x[t][k], one thread per (o, k). */
__global__ void linear_bwd_dw_kernel(const int64_t* dy, const int64_t* x, int64_t* dw,
                                    int T, int din, int dout)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dout * din) return;
    const int o = idx / din;
    const int kk = idx % din;
    int64_t acc = 0;
    for (int t = 0; t < T; ++t) acc += dy[t * dout + o] * x[t * din + kk];
    dw[idx] = acc;
}

/** The row norm's gradient, exactly the node's RmsNormRowBwd. */
__global__ void norm_rows_bwd_kernel(const int64_t* dy, const int64_t* x, const int64_t* gain,
                                    const int64_t* rms_in, int64_t* dx, int rows, int d)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int64_t* const xr = x + static_cast<size_t>(r) * d;
    const int64_t* const yr = dy + static_cast<size_t>(r) * d;
    int64_t* const dr = dx + static_cast<size_t>(r) * d;
    const int64_t rms = rms_in[r];
    int64_t s = 0;
    for (int i = 0; i < d; ++i) s += RDiv(yr[i] * xr[i], ONE) * gain[i];
    const int64_t b = RDiv(s, rms * d);
    for (int i = 0; i < d; ++i) {
        const int64_t gi = gain[i];
        const int64_t term1 = RDiv(yr[i] * gi, rms);
        const int64_t a = RDiv(RDiv(xr[i] * gi, rms) * ONE, rms);
        dr[i] = term1 - RDiv(a * b, ONE);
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
    o.assign(tokens * v_heads * dv, 0);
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
        const unsigned int blocks = static_cast<unsigned int>(v_heads);
        const unsigned int threads = static_cast<unsigned int>(dv);
        switch (dk) {
        case 32:
            delta_rule_kernel_reg<32><<<blocks, threads>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(tokens), static_cast<int>(k_heads), static_cast<int>(v_heads), static_cast<int>(dv));
            break;
        case 64:
            delta_rule_kernel_reg<64><<<blocks, threads>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(tokens), static_cast<int>(k_heads), static_cast<int>(v_heads), static_cast<int>(dv));
            break;
        case 128:
            delta_rule_kernel_reg<128><<<blocks, threads>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(tokens), static_cast<int>(k_heads), static_cast<int>(v_heads), static_cast<int>(dv));
            break;
        default:
            delta_rule_kernel<<<blocks, threads>>>(
                d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(tokens), static_cast<int>(k_heads), static_cast<int>(v_heads),
                static_cast<int>(dk), static_cast<int>(dv));
            break;
        }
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

bool ConvSilu(const std::vector<int64_t>& x, size_t rows, size_t channels,
              const std::vector<int64_t>& w, size_t taps, const std::vector<int64_t>& exponents,
              std::vector<int64_t>& y, std::string& error, std::vector<int64_t>* pre_silu_out)
{
    if (x.size() != rows * channels || w.size() != taps * channels || exponents.size() != channels) {
        error = "the conv's inputs have the wrong shape";
        return false;
    }
    y.assign(rows * channels, 0);
    int64_t *d_x = nullptr, *d_w = nullptr, *d_e = nullptr, *d_y = nullptr, *d_pre = nullptr;
    if (pre_silu_out) {
        pre_silu_out->assign(rows * channels, 0);
        if (gpuMalloc(reinterpret_cast<void**>(&d_pre), pre_silu_out->size() * sizeof(int64_t)) != gpuSuccess) {
            error = "device allocation failed";
            return false;
        }
    }
    bool ok = Upload(d_x, x, error) && Upload(d_w, w, error) && Upload(d_e, exponents, error) &&
              Upload(d_y, y, error);
    if (ok) {
        const int threads = 128;
        const int blocks = (static_cast<int>(channels) + threads - 1) / threads;
        conv_silu_kernel<<<blocks, threads>>>(d_x, d_w, d_e, d_y, d_pre, static_cast<int>(rows),
                                             static_cast<int>(channels), static_cast<int>(taps));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(y.data(), d_y, y.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             (!pre_silu_out || gpuMemcpy(pre_silu_out->data(), d_pre, pre_silu_out->size() * sizeof(int64_t),
                                        gpuMemcpyDeviceToHost) == gpuSuccess);
        if (!ok) error = "the conv kernel failed";
    }
    gpuFree(d_x);
    gpuFree(d_w);
    gpuFree(d_e);
    gpuFree(d_y);
    gpuFree(d_pre);
    return ok;
}

bool GatedNorm(const std::vector<int64_t>& o, const std::vector<int64_t>& z,
               const std::vector<int64_t>& gain, size_t tokens, size_t heads, size_t d,
               std::vector<int64_t>& y, std::string& error, std::vector<int64_t>* rms_out)
{
    if (z.size() != o.size() || o.size() != tokens * heads * d || gain.size() != d) {
        error = "the gated norm's inputs have the wrong shape";
        return false;
    }
    y.assign(o.size(), 0);
    int64_t *d_o = nullptr, *d_z = nullptr, *d_g = nullptr, *d_y = nullptr, *d_rms = nullptr;
    if (rms_out) {
        rms_out->assign(tokens * heads, 0);
        if (gpuMalloc(reinterpret_cast<void**>(&d_rms), tokens * heads * sizeof(int64_t)) != gpuSuccess) {
            error = "device allocation failed";
            return false;
        }
    }
    std::vector<int64_t> zeros(o.size(), 0);
    bool ok = Upload(d_o, o, error) && Upload(d_z, z, error) && Upload(d_g, gain, error) &&
              Upload(d_y, zeros, error);
    if (ok) {
        const int threads = 64;
        const int n = static_cast<int>(tokens * heads);
        const int blocks = (n + threads - 1) / threads;
        gated_norm_kernel<<<blocks, threads>>>(d_o, d_z, d_g, d_y, d_rms, static_cast<int>(tokens),
                                              static_cast<int>(heads), static_cast<int>(d));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(y.data(), d_y, y.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             (!rms_out || gpuMemcpy(rms_out->data(), d_rms, tokens * heads * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess);
        if (!ok) error = "the gated norm kernel failed";
    }
    gpuFree(d_o);
    gpuFree(d_z);
    gpuFree(d_g);
    gpuFree(d_y);
    gpuFree(d_rms);
    return ok;
}

bool L2NormRows(std::vector<int64_t>& x, size_t rows, size_t d, std::string& error,
                std::vector<int64_t>* den_out)
{
    if (x.size() != rows * d) {
        error = "the rows have the wrong shape";
        return false;
    }
    int64_t* d_x = nullptr;
    if (!Upload(d_x, x, error)) return false;
    int64_t* d_den = nullptr;
    if (den_out) {
        den_out->assign(rows, 0);
        if (gpuMalloc(reinterpret_cast<void**>(&d_den), rows * sizeof(int64_t)) != gpuSuccess) {
            error = "device allocation failed";
            gpuFree(d_x);
            return false;
        }
    }
    const int threads = 64;
    const int blocks = (static_cast<int>(rows) + threads - 1) / threads;
    l2norm_rows_kernel<<<blocks, threads>>>(d_x, d_den, static_cast<int>(rows), static_cast<int>(d));
    bool ok = gpuDeviceSynchronize() == gpuSuccess &&
              gpuMemcpy(x.data(), d_x, x.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
              (!den_out || gpuMemcpy(den_out->data(), d_den, rows * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess);
    if (!ok) error = "the l2norm kernel failed";
    gpuFree(d_x);
    gpuFree(d_den);
    return ok;
}

bool Gates(const std::vector<int64_t>& b, const std::vector<int64_t>& a, const std::vector<int64_t>& dt,
           const std::vector<int64_t>& a_scale, size_t tokens, size_t v_heads,
           std::vector<int64_t>& beta, std::vector<int64_t>& alpha, std::string& error)
{
    const size_t n = tokens * v_heads;
    if (b.size() != n || a.size() != n || dt.size() != v_heads || a_scale.size() != v_heads) {
        error = "the gates have the wrong shape";
        return false;
    }
    beta.assign(n, 0);
    alpha.assign(n, 0);
    int64_t *d_b = nullptr, *d_a = nullptr, *d_dt = nullptr, *d_as = nullptr, *d_beta = nullptr, *d_alpha = nullptr;
    bool ok = Upload(d_b, b, error) && Upload(d_a, a, error) && Upload(d_dt, dt, error) &&
              Upload(d_as, a_scale, error) && Upload(d_beta, beta, error) && Upload(d_alpha, alpha, error);
    if (ok) {
        const int threads = 64;
        const int blocks = (static_cast<int>(n) + threads - 1) / threads;
        gates_kernel<<<blocks, threads>>>(d_b, d_a, d_dt, d_as, d_beta, d_alpha,
                                         static_cast<int>(tokens), static_cast<int>(v_heads));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(beta.data(), d_beta, n * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             gpuMemcpy(alpha.data(), d_alpha, n * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the gates kernel failed";
    }
    gpuFree(d_b);
    gpuFree(d_a);
    gpuFree(d_dt);
    gpuFree(d_as);
    gpuFree(d_beta);
    gpuFree(d_alpha);
    return ok;
}

bool LinearAttentionHalfChained(const HalfTensors& ts, const std::vector<int64_t>& x, size_t T,
                                std::vector<int64_t>& y, std::string& error)
{
    const size_t H = ts.hidden, NK = ts.k_heads, NV = ts.v_heads;
    const size_t DK = ts.key_dim, DV = ts.value_dim, KW = ts.conv_kernel;
    const size_t KD = NK * DK, VD = NV * DV, CH = 2 * KD + VD;
    const size_t ng = H / 256;
    if (x.size() != T * H || ts.w_q.size() != H * KD || ts.w_v.size() != H * VD ||
        ts.w_o.size() != H * VD || ts.conv_counts.size() != KW * CH ||
        ts.conv_exponents.size() != CH || ts.norm_gain.size() != DV ||
        ts.input_norm_gain.size() != H || ts.ws_q.size() != KD || ts.ws_v.size() != VD) {
        error = "the chained half's inputs have the wrong shape";
        return false;
    }
    // One workspace for the whole chain: nothing round-trips through the
    // host between the kernels.
    const size_t W = ts.w_q.size() + ts.w_k.size() + ts.w_v.size() + ts.w_z.size() + ts.w_b.size() +
                     ts.w_a.size() + ts.w_o.size();
    const size_t n_i64 = 2 * T * H + 2 * T * KD + 2 * T * VD + 2 * T * NV + T * CH * 3 + 2 * T * KD +
                         T * VD + 2 * T * NK + 3 * T * NV + 2 * T * VD + T * NV + T * H + NV * DV * DK +
                         ts.ws_q.size() + ts.ws_k.size() + ts.ws_v.size() + ts.ws_z.size() +
                         ts.ws_b.size() + ts.ws_a.size() + ts.ws_o.size() + ts.conv_counts.size() +
                         ts.conv_exponents.size() + ts.dt_bias.size() + ts.a_scale.size() +
                         ts.norm_gain.size() + ts.input_norm_gain.size() + (W + 7) / 8;
    int64_t* base = nullptr;
    if (gpuMalloc(reinterpret_cast<void**>(&base), n_i64 * sizeof(int64_t)) != gpuSuccess) {
        error = "device allocation failed";
        return false;
    }
    int64_t* cur = base;
    auto take = [&](size_t n) { int64_t* p = cur; cur += n; return p; };
    auto put = [&](int64_t* dst, const std::vector<int64_t>& src) {
        gpuMemcpy(dst, src.data(), src.size() * sizeof(int64_t), gpuMemcpyHostToDevice);
    };
    auto put_i8 = [&](int8_t* dst, const std::vector<int8_t>& src) {
        gpuMemcpy(dst, src.data(), src.size() * sizeof(int8_t), gpuMemcpyHostToDevice);
    };
    int64_t* d_x = take(T * H);
    int64_t* d_h = take(T * H);
    int64_t* d_qp = take(T * KD);
    int64_t* d_kp = take(T * KD);
    int64_t* d_vp = take(T * VD);
    int64_t* d_zp = take(T * VD);
    int64_t* d_bp = take(T * NV);
    int64_t* d_ap = take(T * NV);
    int64_t* d_mixed = take(T * CH);
    int64_t* d_conv = take(T * CH);
    int64_t* d_conv_pre = take(T * CH);
    int64_t* d_q = take(T * KD);
    int64_t* d_k = take(T * KD);
    int64_t* d_v = take(T * VD);
    int64_t* d_q_den = take(T * NK);
    int64_t* d_k_den = take(T * NK);
    int64_t* d_beta = take(T * NV);
    int64_t* d_alpha = take(T * NV);
    int64_t* d_o = take(T * VD);
    int64_t* d_on = take(T * VD);
    int64_t* d_on_rms = take(T * NV);
    int64_t* d_y = take(T * H);
    int64_t* d_state = take(NV * DV * DK);
    int8_t* d_wq = reinterpret_cast<int8_t*>(take((ts.w_q.size() + 7) / 8));
    int8_t* d_wk = reinterpret_cast<int8_t*>(take((ts.w_k.size() + 7) / 8));
    int8_t* d_wv = reinterpret_cast<int8_t*>(take((ts.w_v.size() + 7) / 8));
    int8_t* d_wz = reinterpret_cast<int8_t*>(take((ts.w_z.size() + 7) / 8));
    int8_t* d_wb = reinterpret_cast<int8_t*>(take((ts.w_b.size() + 7) / 8));
    int8_t* d_wa = reinterpret_cast<int8_t*>(take((ts.w_a.size() + 7) / 8));
    int8_t* d_wo = reinterpret_cast<int8_t*>(take((ts.w_o.size() + 7) / 8));
    int64_t* d_sq = take(ts.ws_q.size());
    int64_t* d_sk = take(ts.ws_k.size());
    int64_t* d_sv = take(ts.ws_v.size());
    int64_t* d_sz = take(ts.ws_z.size());
    int64_t* d_sb = take(ts.ws_b.size());
    int64_t* d_sa = take(ts.ws_a.size());
    int64_t* d_so = take(ts.ws_o.size());
    int64_t* d_cw = take(ts.conv_counts.size());
    int64_t* d_ce = take(ts.conv_exponents.size());
    int64_t* d_dt = take(ts.dt_bias.size());
    int64_t* d_as = take(ts.a_scale.size());
    int64_t* d_ng = take(ts.norm_gain.size());
    int64_t* d_ig = take(ts.input_norm_gain.size());
    put(d_x, x);
    put_i8(d_wq, ts.w_q); put_i8(d_wk, ts.w_k); put_i8(d_wv, ts.w_v); put_i8(d_wz, ts.w_z);
    put_i8(d_wb, ts.w_b); put_i8(d_wa, ts.w_a); put_i8(d_wo, ts.w_o);
    put(d_sq, ts.ws_q); put(d_sk, ts.ws_k); put(d_sv, ts.ws_v); put(d_sz, ts.ws_z);
    put(d_sb, ts.ws_b); put(d_sa, ts.ws_a); put(d_so, ts.ws_o);
    put(d_cw, ts.conv_counts); put(d_ce, ts.conv_exponents);
    put(d_dt, ts.dt_bias); put(d_as, ts.a_scale); put(d_ng, ts.norm_gain); put(d_ig, ts.input_norm_gain);
    {
        const std::vector<int64_t> zeros(NV * DV * DK, 0);
        put(d_state, zeros);
    }

    // The matmul scratch, reused by every projection.
    const size_t max_dout = std::max(std::max(KD, VD), std::max(NV, H));
    int8_t* d_qq = nullptr;
    int64_t* d_m = nullptr;
    int32_t* d_acc = nullptr;
    bool ok = gpuMalloc(reinterpret_cast<void**>(&d_qq), T * H * sizeof(int8_t)) == gpuSuccess &&
              gpuMalloc(reinterpret_cast<void**>(&d_m), T * ng * sizeof(int64_t)) == gpuSuccess &&
              gpuMalloc(reinterpret_cast<void**>(&d_acc), T * max_dout * ng * sizeof(int32_t)) == gpuSuccess;
    if (!ok) {
        error = "device allocation failed";
        gpuFree(base);
        return false;
    }
    const unsigned threads = 256;
    const auto blocks_for = [](size_t n, unsigned th) { return static_cast<unsigned>((n + th - 1) / th); };
    const auto blocks = [&](size_t n) { return blocks_for(n, 256); };
    auto mm = [&](const int64_t* in, const int8_t* w, const int64_t* ws, size_t din, size_t dout, int64_t* out) {
        aperture_gpu_forward::LinearOpDevice(in, w, ws, T, din, dout, 256, 95, 30, out, d_qq, d_m, d_acc);
    };
    norm_rows_kernel<<<blocks(T), threads>>>(d_x, d_ig, d_h, nullptr, static_cast<int>(T), static_cast<int>(H));
    mm(d_h, d_wq, d_sq, H, KD, d_qp);
    mm(d_h, d_wk, d_sk, H, KD, d_kp);
    mm(d_h, d_wv, d_sv, H, VD, d_vp);
    mm(d_h, d_wz, d_sz, H, VD, d_zp);
    mm(d_h, d_wb, d_sb, H, NV, d_bp);
    mm(d_h, d_wa, d_sa, H, NV, d_ap);
    concat_qkv_kernel<<<blocks(T * CH), threads>>>(d_qp, d_kp, d_vp, d_mixed, static_cast<int>(T),
                                                   static_cast<int>(KD), static_cast<int>(VD));
    conv_silu_kernel<<<blocks_for(CH, 128), 128>>>(d_mixed, d_cw, d_ce, d_conv, d_conv_pre, static_cast<int>(T),
                                         static_cast<int>(CH), static_cast<int>(KW));
    split_qkv_kernel<<<blocks(T * CH), threads>>>(d_conv, d_q, d_k, d_v, static_cast<int>(T),
                                                  static_cast<int>(KD), static_cast<int>(VD));
    l2norm_rows_kernel<<<blocks_for(T * NK, 64), 64>>>(d_q, d_q_den, static_cast<int>(T * NK), static_cast<int>(DK));
    l2norm_rows_kernel<<<blocks_for(T * NK, 64), 64>>>(d_k, d_k_den, static_cast<int>(T * NK), static_cast<int>(DK));
    gates_kernel<<<blocks_for(T * NV, 64), 64>>>(d_bp, d_ap, d_dt, d_as, d_beta, d_alpha,
                                        static_cast<int>(T), static_cast<int>(NV));
    {
        const unsigned b = static_cast<unsigned>(NV), th = static_cast<unsigned>(DV);
        switch (DK) {
        case 32:
            delta_rule_kernel_reg<32><<<b, th>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(T), static_cast<int>(NK), static_cast<int>(NV), static_cast<int>(DV));
            break;
        case 64:
            delta_rule_kernel_reg<64><<<b, th>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(T), static_cast<int>(NK), static_cast<int>(NV), static_cast<int>(DV));
            break;
        case 128:
            delta_rule_kernel_reg<128><<<b, th>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(T), static_cast<int>(NK), static_cast<int>(NV), static_cast<int>(DV));
            break;
        default:
            delta_rule_kernel<<<b, th>>>(d_q, d_k, d_v, d_alpha, d_beta, d_state, d_o,
                static_cast<int>(T), static_cast<int>(NK), static_cast<int>(NV),
                static_cast<int>(DK), static_cast<int>(DV));
            break;
        }
    }
    gated_norm_kernel<<<blocks_for(T * NV, 64), 64>>>(d_o, d_zp, d_ng, d_on, d_on_rms, static_cast<int>(T),
                                             static_cast<int>(NV), static_cast<int>(DV));
    mm(d_on, d_wo, d_so, VD, H, d_y);
    const gpuError_t err = gpuDeviceSynchronize();
    if (err != gpuSuccess) {
        error = std::string("the chained kernel failed: ") + gpuGetErrorString(err);
        ok = false;
    }
    if (ok) {
        y.assign(T * H, 0);
        ok = gpuMemcpy(y.data(), d_y, T * H * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "device download failed";
        // The residual, added on the host: exact integer addition.
        for (size_t i = 0; i < y.size(); ++i) y[i] += x[i];
    }
    gpuFree(d_qq);
    gpuFree(d_m);
    gpuFree(d_acc);
    gpuFree(base);
    return ok;
}

bool LinearBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& m,
               const std::vector<int64_t>& x, const std::vector<int8_t>& w,
               const std::vector<int64_t>& ws_exponents, size_t T, size_t din, size_t dout,
               unsigned group, int64_t qmax, int64_t ws_shift, std::vector<int64_t>& dx,
               std::vector<int64_t>& dw, std::string& error)
{
    const size_t ng = din / group;
    if (dy.size() != T * dout || m.size() != T * ng || x.size() != T * din ||
        w.size() != dout * din || ws_exponents.size() != dout) {
        error = "the matmul backward's inputs have the wrong shape";
        return false;
    }
    dx.assign(T * din, 0);
    dw.assign(dout * din, 0);
    std::vector<int64_t> dacc(T * dout * ng, 0);
    int64_t *d_dy = nullptr, *d_m = nullptr, *d_x = nullptr, *d_ws = nullptr, *d_dacc = nullptr,
            *d_dx = nullptr, *d_dw = nullptr;
    int8_t* d_w = nullptr;
    bool ok = Upload(d_dy, dy, error) && Upload(d_m, m, error) && Upload(d_x, x, error) &&
              Upload(d_ws, ws_exponents, error) && Upload(d_dacc, dacc, error) &&
              Upload(d_dx, dx, error) && Upload(d_dw, dw, error);
    if (ok &&
        gpuMalloc(reinterpret_cast<void**>(&d_w), w.size() * sizeof(int8_t)) == gpuSuccess &&
        gpuMemcpy(d_w, w.data(), w.size() * sizeof(int8_t), gpuMemcpyHostToDevice) == gpuSuccess) {
        const int threads = 256;
        {
            const int n = static_cast<int>(T * dout * ng);
            linear_bwd_dacc_kernel<<<(n + threads - 1) / threads, threads>>>(
                d_dy, d_m, d_ws, d_dacc, static_cast<int>(T), static_cast<int>(dout),
                static_cast<int>(ng), static_cast<int>(qmax), static_cast<int>(ws_shift));
        }
        {
            const int n = static_cast<int>(T * din);
            linear_bwd_dx_kernel<<<(n + threads - 1) / threads, threads>>>(
                d_dacc, d_w, d_m, d_dx, static_cast<int>(T), static_cast<int>(din),
                static_cast<int>(dout), static_cast<int>(ng), static_cast<int>(group),
                static_cast<int>(qmax));
        }
        {
            const int n = static_cast<int>(dout * din);
            linear_bwd_dw_kernel<<<(n + threads - 1) / threads, threads>>>(
                d_dy, d_x, d_dw, static_cast<int>(T), static_cast<int>(din), static_cast<int>(dout));
        }
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(dx.data(), d_dx, dx.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             gpuMemcpy(dw.data(), d_dw, dw.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the matmul backward kernel failed";
    } else if (ok) {
        error = "device allocation failed";
        ok = false;
    }
    gpuFree(d_dy);
    gpuFree(d_m);
    gpuFree(d_x);
    gpuFree(d_w);
    gpuFree(d_ws);
    gpuFree(d_dacc);
    gpuFree(d_dx);
    gpuFree(d_dw);
    return ok;
}

bool NormRowsBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& x,
                 const std::vector<int64_t>& gain, const std::vector<int64_t>& rms, size_t rows,
                 size_t d, std::vector<int64_t>& dx, std::string& error)
{
    if (dy.size() != rows * d || x.size() != rows * d || gain.size() != d || rms.size() != rows) {
        error = "the norm backward's inputs have the wrong shape";
        return false;
    }
    dx.assign(rows * d, 0);
    int64_t *d_dy = nullptr, *d_x = nullptr, *d_g = nullptr, *d_r = nullptr, *d_dx = nullptr;
    bool ok = Upload(d_dy, dy, error) && Upload(d_x, x, error) && Upload(d_g, gain, error) &&
              Upload(d_r, rms, error) && Upload(d_dx, dx, error);
    if (ok) {
        const int threads = 64;
        const int blocks = (static_cast<int>(rows) + threads - 1) / threads;
        norm_rows_bwd_kernel<<<blocks, threads>>>(d_dy, d_x, d_g, d_r, d_dx, static_cast<int>(rows),
                                                 static_cast<int>(d));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(dx.data(), d_dx, dx.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the norm backward kernel failed";
    }
    gpuFree(d_dy);
    gpuFree(d_x);
    gpuFree(d_g);
    gpuFree(d_r);
    gpuFree(d_dx);
    return ok;
}

bool L2NormBwdRows(const std::vector<int64_t>& x, const std::vector<int64_t>& den,
                   const std::vector<int64_t>& dy, size_t rows, size_t d,
                   std::vector<int64_t>& dx, std::string& error)
{
    if (x.size() != rows * d || dy.size() != rows * d || den.size() != rows) {
        error = "the l2norm's inputs have the wrong shape";
        return false;
    }
    dx.assign(rows * d, 0);
    int64_t *d_x = nullptr, *d_den = nullptr, *d_dy = nullptr, *d_dx = nullptr;
    bool ok = Upload(d_x, x, error) && Upload(d_den, den, error) && Upload(d_dy, dy, error) &&
              Upload(d_dx, dx, error);
    if (ok) {
        const int threads = 64;
        const int blocks = (static_cast<int>(rows) + threads - 1) / threads;
        l2norm_bwd_rows_kernel<<<blocks, threads>>>(d_x, d_den, d_dy, d_dx,
                                                   static_cast<int>(rows), static_cast<int>(d));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(dx.data(), d_dx, dx.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the l2norm backward kernel failed";
    }
    gpuFree(d_x);
    gpuFree(d_den);
    gpuFree(d_dy);
    gpuFree(d_dx);
    return ok;
}

bool ConvSiluBwd(const std::vector<int64_t>& w, const std::vector<int64_t>& exponents,
                 const std::vector<int64_t>& conv_pre, const std::vector<int64_t>& dy,
                 size_t tokens, size_t channels, size_t taps, std::vector<int64_t>& dx,
                 std::string& error)
{
    if (w.size() != taps * channels || exponents.size() != channels ||
        conv_pre.size() != tokens * channels || dy.size() != tokens * channels) {
        error = "the conv backward's inputs have the wrong shape";
        return false;
    }
    dx.assign(tokens * channels, 0);
    int64_t *d_w = nullptr, *d_e = nullptr, *d_cp = nullptr, *d_dy = nullptr, *d_dx = nullptr;
    bool ok = Upload(d_w, w, error) && Upload(d_e, exponents, error) && Upload(d_cp, conv_pre, error) &&
              Upload(d_dy, dy, error) && Upload(d_dx, dx, error);
    if (ok) {
        const int threads = 128;
        const int blocks = (static_cast<int>(channels) + threads - 1) / threads;
        conv_silu_bwd_kernel<<<blocks, threads>>>(d_w, d_e, d_cp, d_dy, d_dx, static_cast<int>(tokens),
                                                 static_cast<int>(channels), static_cast<int>(taps));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(dx.data(), d_dx, dx.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the conv backward kernel failed";
    }
    gpuFree(d_w);
    gpuFree(d_e);
    gpuFree(d_cp);
    gpuFree(d_dy);
    gpuFree(d_dx);
    return ok;
}

bool GatesBwd(const std::vector<int64_t>& dalpha, const std::vector<int64_t>& dbeta,
              const std::vector<int64_t>& alpha, const std::vector<int64_t>& beta,
              const std::vector<int64_t>& a_arg, const std::vector<int64_t>& a_scale,
              size_t tokens, size_t v_heads, std::vector<int64_t>& da, std::vector<int64_t>& db,
              std::string& error)
{
    const size_t n = tokens * v_heads;
    if (dalpha.size() != n || dbeta.size() != n || alpha.size() != n || beta.size() != n ||
        a_arg.size() != n || a_scale.size() != v_heads) {
        error = "the gates backward's inputs have the wrong shape";
        return false;
    }
    da.assign(n, 0);
    db.assign(n, 0);
    int64_t *d_da_in = nullptr, *d_db_in = nullptr, *d_al = nullptr, *d_be = nullptr, *d_arg = nullptr,
            *d_as = nullptr, *d_da = nullptr, *d_db = nullptr;
    bool ok = Upload(d_da_in, dalpha, error) && Upload(d_db_in, dbeta, error) && Upload(d_al, alpha, error) &&
              Upload(d_be, beta, error) && Upload(d_arg, a_arg, error) && Upload(d_as, a_scale, error) &&
              Upload(d_da, da, error) && Upload(d_db, db, error);
    if (ok) {
        const int threads = 64;
        const int blocks = (static_cast<int>(n) + threads - 1) / threads;
        gates_bwd_kernel<<<blocks, threads>>>(d_da_in, d_db_in, d_al, d_be, d_arg, d_as, d_da, d_db,
                                             static_cast<int>(tokens), static_cast<int>(v_heads));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(da.data(), d_da, n * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             gpuMemcpy(db.data(), d_db, n * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the gates backward kernel failed";
    }
    gpuFree(d_da_in);
    gpuFree(d_db_in);
    gpuFree(d_al);
    gpuFree(d_be);
    gpuFree(d_arg);
    gpuFree(d_as);
    gpuFree(d_da);
    gpuFree(d_db);
    return ok;
}

bool GatedNormBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& o,
                  const std::vector<int64_t>& z, const std::vector<int64_t>& gain,
                  const std::vector<int64_t>& rms, size_t tokens, size_t heads, size_t d,
                  std::vector<int64_t>& d_o, std::vector<int64_t>& dz, std::string& error)
{
    if (dy.size() != tokens * heads * d || o.size() != dy.size() || z.size() != dy.size() ||
        gain.size() != d || rms.size() != tokens * heads) {
        error = "the gated norm backward's inputs have the wrong shape";
        return false;
    }
    d_o.assign(dy.size(), 0);
    dz.assign(dy.size(), 0);
    int64_t *d_dy = nullptr, *d_o_in = nullptr, *d_z_in = nullptr, *d_g = nullptr, *d_r = nullptr,
            *d_do = nullptr, *d_dz = nullptr;
    bool ok = Upload(d_dy, dy, error) && Upload(d_o_in, o, error) && Upload(d_z_in, z, error) &&
              Upload(d_g, gain, error) && Upload(d_r, rms, error) && Upload(d_do, d_o, error) &&
              Upload(d_dz, dz, error);
    if (ok) {
        const int threads = 64;
        const int n = static_cast<int>(tokens * heads);
        const int blocks = (n + threads - 1) / threads;
        gated_norm_bwd_kernel<<<blocks, threads>>>(d_dy, d_o_in, d_z_in, d_g, d_r, d_do, d_dz,
                                                  static_cast<int>(tokens), static_cast<int>(heads),
                                                  static_cast<int>(d));
        ok = gpuDeviceSynchronize() == gpuSuccess &&
             gpuMemcpy(d_o.data(), d_do, d_o.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
             gpuMemcpy(dz.data(), d_dz, dz.size() * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
        if (!ok) error = "the gated norm backward kernel failed";
    }
    gpuFree(d_dy);
    gpuFree(d_o_in);
    gpuFree(d_z_in);
    gpuFree(d_g);
    gpuFree(d_r);
    gpuFree(d_do);
    gpuFree(d_dz);
    return ok;
}

bool DeltaRuleBwd(const std::vector<int64_t>& q, const std::vector<int64_t>& k,
                  const std::vector<int64_t>& v, const std::vector<int64_t>& alpha,
                  const std::vector<int64_t>& beta, const std::vector<int64_t>& d_o,
                  const std::vector<int64_t>& d_state, size_t tokens, size_t k_heads,
                  size_t v_heads, size_t dk, size_t dv, const std::vector<int64_t>& state0,
                  std::vector<int64_t>& d_q, std::vector<int64_t>& d_k,
                  std::vector<int64_t>& d_v, std::vector<int64_t>& d_alpha,
                  std::vector<int64_t>& d_beta, std::vector<int64_t>& d_state0,
                  std::string& error)
{
    const size_t KD = tokens * k_heads * dk;
    const size_t VD = tokens * v_heads * dv;
    const size_t SD = v_heads * dv * dk;
    if (q.size() != KD || k.size() != KD || v.size() != VD || d_o.size() != VD ||
        alpha.size() != tokens * v_heads || beta.size() != tokens * v_heads ||
        d_state.size() != SD || state0.size() != SD) {
        error = "the backward's inputs have the wrong shape";
        return false;
    }
    if (dv > 1024) {
        error = "dv exceeds the kernel's block size";
        return false;
    }
    int64_t *d_qq = nullptr, *d_kk = nullptr, *d_vv = nullptr, *d_aa = nullptr, *d_bb = nullptr,
            *d_st = nullptr, *d_s0 = nullptr, *d_starts = nullptr, *o_s = nullptr;
    bool ok = Upload(d_qq, q, error) && Upload(d_kk, k, error) && Upload(d_vv, v, error) &&
              Upload(d_aa, alpha, error) && Upload(d_bb, beta, error) && Upload(d_st, d_o, error);
    if (ok) ok = Upload(d_s0, state0, error);
    int64_t* d_ds = nullptr;
    if (ok) ok = Upload(d_ds, d_state, error);
    std::vector<int64_t> state0_zeros(SD, 0);
    if (ok) ok = Upload(o_s, state0_zeros, error);
    if (ok && gpuMalloc(reinterpret_cast<void**>(&d_starts), tokens * v_heads * dv * dk * sizeof(int64_t)) != gpuSuccess) {
        error = "device allocation failed";
        ok = false;
    }
    if (ok) {
        // The output tensors: zeroed, then accumulated (the sums are exact, so
        // the atomic order does not matter).
        d_q.assign(KD, 0);
        d_k.assign(KD, 0);
        d_v.assign(VD, 0);
        d_alpha.assign(tokens * v_heads, 0);
        d_beta.assign(tokens * v_heads, 0);
        d_state0.assign(SD, 0);
        int64_t *o_q = nullptr, *o_k = nullptr, *o_v = nullptr, *o_a = nullptr, *o_b = nullptr;
        ok = Upload(o_q, d_q, error) && Upload(o_k, d_k, error) && Upload(o_v, d_v, error) &&
             Upload(o_a, d_alpha, error) && Upload(o_b, d_beta, error);
        if (ok) {
            const size_t shared = (3 * dk + 2) * sizeof(int64_t);
            delta_rule_bwd_kernel<<<static_cast<unsigned int>(v_heads), static_cast<unsigned int>(dv),
                                   shared>>>(d_qq, d_kk, d_vv, d_aa, d_bb, d_st, d_ds, d_s0, d_starts,
                                             o_q, o_k, o_v, o_a, o_b, o_s,
                                             static_cast<int>(tokens), static_cast<int>(k_heads),
                                             static_cast<int>(v_heads), static_cast<int>(dk),
                                             static_cast<int>(dv));
            const gpuError_t err = gpuDeviceSynchronize();
            if (err != gpuSuccess) {
                error = std::string("the kernel failed: ") + gpuGetErrorString(err);
                ok = false;
            }
        }
        if (ok) {
            ok = gpuMemcpy(d_q.data(), o_q, KD * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
                 gpuMemcpy(d_k.data(), o_k, KD * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
                 gpuMemcpy(d_v.data(), o_v, VD * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
                 gpuMemcpy(d_alpha.data(), o_a, tokens * v_heads * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
                 gpuMemcpy(d_beta.data(), o_b, tokens * v_heads * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess &&
                 gpuMemcpy(d_state0.data(), o_s, SD * sizeof(int64_t), gpuMemcpyDeviceToHost) == gpuSuccess;
            if (!ok) error = "device download failed";
        }
        gpuFree(o_q);
        gpuFree(o_k);
        gpuFree(o_v);
        gpuFree(o_a);
        gpuFree(o_b);
        gpuFree(o_s);
    }
    gpuFree(d_qq);
    gpuFree(d_kk);
    gpuFree(d_vv);
    gpuFree(d_aa);
    gpuFree(d_bb);
    gpuFree(d_st);
    gpuFree(d_ds);
    gpuFree(d_s0);
    gpuFree(d_starts);
    return ok;
}

} // namespace deltanet_gpu
