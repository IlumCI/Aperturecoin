// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The protocol model's weight matmul, on the device.
//
// This is the piece of the forward pass where the hardware can differ: the
// products are int8 x int8 accumulated into int32, and the dequantization
// is integer arithmetic on the accumulator. Everything else in the forward
// pass is scalar integer arithmetic, which any implementation of the
// profile reproduces exactly - but this part is where a GPU's int8 tensor
// cores and a CPU's VNNI could disagree, so it is the part that has to be
// compared byte for byte.
//
// Why the comparison is exact at all
// ---------------------------------
// The accumulator is exact: a group's sum is at most GROUP * QMAX^2, which
// is 256 * 95 * 95 = 2,310,400 - far inside int32. Integer addition is
// associative and commutative, so the sum does not depend on the order the
// products are added in, and a GPU may tile it however it likes.
//
// The dequantization is *not* a single rounding: the profile rounds once
// per group, on the accumulator of that group, and only then adds the
// groups' contributions. So the group boundaries are part of the answer,
// and the device has to keep them - which is why the kernel computes the
// groups' accumulators separately and dequantizes each of them on its own.
//
// The rounding itself is the profile's: round half up, floor((2a + b) / 2b).

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef APERTURE_HIP
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemset hipMemset
#define gpuGetErrorString hipGetErrorString
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetLastError hipGetLastError
__device__ inline int Dp4a(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#else
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemset cudaMemset
#define gpuGetErrorString cudaGetErrorString
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetLastError cudaGetLastError
__device__ inline int Dp4a(int a, int b, int c) { return __dp4a(a, b, c); }
#endif

namespace aperture_gpu_forward {
namespace {

/** The activation scale group of the integer profile. */
constexpr unsigned GROUP = 256;

#define GPU_CHECK(call)                                                                                        \
    do {                                                                                                       \
        const gpuError_t err_ = (call);                                                                         \
        if (err_ != gpuSuccess)                                                                                  \
            throw std::runtime_error(std::string(#call) + ": " + gpuGetErrorString(err_));                       \
    } while (0)

/** The profile's rounding: round half up, floor((2a + b) / 2b), b > 0. */
__device__ inline int64_t RDiv(int64_t a, int64_t b)
{
    // The numerator is 2a + b and the denominator 2b, and the division is a
    // floor: a negative numerator has to round down, not towards zero.
    const int64_t num = 2 * a + b;
    const int64_t den = 2 * b;
    int64_t q = num / den;
    const int64_t r = num % den;
    if (r != 0 && r < 0) --q;
    return q;
}

/**
 * The quantized input of one weight matmul: the int8 panel and the scale.
 *
 * Under the v1 profile the activation scale is per tensor - one scale for
 * the whole input row - while the accumulator is still per group of 256
 * channels, because the ticket geometry requires it. The scale that
 * dequantizes the groups is the row's one scale, so the result does not
 * depend on how the matmul was dispatched.
 */
__global__ void KQuantize(const int64_t* in, int8_t* q, int64_t* m, unsigned T, unsigned din, unsigned ng, int64_t qmax)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const int64_t* row = in + static_cast<size_t>(t) * din;
    int64_t mx = 0;
    for (unsigned k = 0; k < din; ++k) {
        const int64_t v = row[k];
        const int64_t a = v < 0 ? -v : v;
        if (a > mx) mx = a;
    }
    const int64_t safe = mx == 0 ? 1 : mx;
    int8_t* qrow = q + static_cast<size_t>(t) * din;
    for (unsigned k = 0; k < din; ++k) {
        qrow[k] = static_cast<int8_t>(RDiv(row[k] * qmax, safe));
    }
    // The row's one scale, in every group.
    for (unsigned g = 0; g < ng; ++g) m[static_cast<size_t>(t) * ng + g] = mx;
}

/**
 * The exact per-group products: acc[(t * dout + o) * ng + g] is the sum of
 * q[t][k] * w[o][k] over the group g.
 *
 * The products are int8 and the accumulator int32, and the sum is exact, so
 * the order of the additions does not matter - which is what lets the
 * device use its int8 units. One thread per (t, o, g).
 */
__global__ void KGemmGroups(const int8_t* q, const int8_t* w, int32_t* acc, unsigned T, unsigned din, unsigned dout, unsigned ng, unsigned group)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = T * dout * ng;
    if (idx >= total) return;
    const unsigned g = idx % ng;
    const unsigned o = (idx / ng) % dout;
    const unsigned t = idx / (ng * dout);
    const int8_t* qrow = q + static_cast<size_t>(t) * din + static_cast<size_t>(g) * group;
    const int8_t* wrow = w + static_cast<size_t>(o) * din + static_cast<size_t>(g) * group;
    int32_t sum = 0;
    // Four products at a time: the int8 units add them exactly, and the
    // accumulator cannot overflow, so the tiling does not change the answer.
    for (unsigned k = 0; k < group; k += 4) {
        const int a = *reinterpret_cast<const int32_t*>(qrow + k);
        const int b = *reinterpret_cast<const int32_t*>(wrow + k);
        sum = Dp4a(a, b, sum);
    }
    acc[idx] = sum;
}

/**
 * The dequantization, group by group.
 *
 * The profile rounds once per group and then adds the groups' contributions,
 * so the group boundaries are part of the answer. The weight scale is the
 * profile's multiplier and the activation scale is the row's.
 */
__global__ void KDequantize(const int32_t* acc, const int64_t* m, const int64_t* wscale, int64_t* out,
                            unsigned T, unsigned dout, unsigned ng, int64_t qmax, int64_t ws_shift)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = T * dout;
    if (idx >= total) return;
    const unsigned o = idx % dout;
    const unsigned t = idx / dout;
    const int64_t s = wscale[o];
    int64_t y = 0;
    for (unsigned g = 0; g < ng; ++g) {
        const int64_t tt = RDiv(static_cast<int64_t>(acc[(static_cast<size_t>(t) * dout + o) * ng + g]) * s, int64_t{1} << ws_shift);
        y += RDiv(tt * m[static_cast<size_t>(t) * ng + g], qmax);
    }
    out[idx] = y;
}

} // namespace

/**
 * The device's products: the per-group accumulators, in the CPU's layout.
 *
 * The accumulator is acc[(t * dout + o) * ng + g], the sum of q[t][k] * w[o][k]
 * over the group g. It is exact: a group's sum is at most
 * GROUP * QMAX^2 = 256 * 95 * 95, far inside int32, and integer addition
 * does not care about the order - so the device may tile the products
 * however it likes.
 *
 * The dequantization is deliberately *not* here: it rounds once per group,
 * on that group's accumulator, and the host does it in the profile's
 * arithmetic, so the two sides differ only in the products.
 */
void Products(const int8_t* q, const int8_t* w, size_t T, size_t din, size_t dout, int32_t* accs)
{
    const unsigned ng = static_cast<unsigned>(din / GROUP);
    int8_t* d_q = nullptr;
    int8_t* d_w = nullptr;
    int32_t* d_acc = nullptr;
    GPU_CHECK(gpuMalloc(&d_q, T * din * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&d_w, static_cast<size_t>(dout) * din * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&d_acc, T * dout * ng * sizeof(int32_t)));
    GPU_CHECK(gpuMemcpy(d_q, q, T * din * sizeof(int8_t), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(d_w, w, static_cast<size_t>(dout) * din * sizeof(int8_t), gpuMemcpyHostToDevice));

    const unsigned threads = 256;
    const unsigned total = static_cast<unsigned>(T) * dout * ng;
    KGemmGroups<<<(total + threads - 1) / threads, threads>>>(d_q, d_w, d_acc, static_cast<unsigned>(T),
                                                              static_cast<unsigned>(din), static_cast<unsigned>(dout), ng, GROUP);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuGetLastError());

    GPU_CHECK(gpuMemcpy(accs, d_acc, T * dout * ng * sizeof(int32_t), gpuMemcpyDeviceToHost));
    gpuFree(d_q);
    gpuFree(d_w);
    gpuFree(d_acc);
}

/**
 * One weight matmul of the forward pass, on the device.
 *
 * `in` is T x d_in of Q16 activations, `w` is d_out x d_in of int8 weights,
 * and `wscale` is d_out of the profile's weight multipliers. The result is
 * T x d_out of Q16, byte for byte what the node computes.
 */
void LinearOpDevice(const int64_t* d_in, const int8_t* d_w, const int64_t* d_wscale, size_t T, size_t din,
                    size_t dout, unsigned group, int64_t qmax, int64_t ws_shift, int64_t* d_out,
                    int8_t* d_q, int64_t* d_m, int32_t* d_acc)
{
    const unsigned ng = static_cast<unsigned>(din / group);
    const unsigned threads = 256;
    KQuantize<<<(static_cast<unsigned>(T) + threads - 1) / threads, threads>>>(
        d_in, d_q, d_m, static_cast<unsigned>(T), static_cast<unsigned>(din), ng, qmax);
    const unsigned total = static_cast<unsigned>(T) * dout * ng;
    KGemmGroups<<<(total + threads - 1) / threads, threads>>>(
        d_q, d_w, d_acc, static_cast<unsigned>(T), static_cast<unsigned>(din), static_cast<unsigned>(dout), ng, group);
    KDequantize<<<(static_cast<unsigned>(T * dout) + threads - 1) / threads, threads>>>(
        d_acc, d_m, d_wscale, d_out, static_cast<unsigned>(T), static_cast<unsigned>(dout), ng, qmax, ws_shift);
}

void LinearOp(const int64_t* in, const int8_t* w, const int64_t* wscale, size_t T, size_t din, size_t dout,
              unsigned group, int64_t qmax, int64_t ws_shift, int64_t* out)
{
    const unsigned ng = static_cast<unsigned>(din / group);
    int64_t* d_in = nullptr;
    int8_t* d_q = nullptr;
    int64_t* d_m = nullptr;
    int32_t* d_acc = nullptr;
    int64_t* d_scale = nullptr;
    int64_t* d_out = nullptr;
    GPU_CHECK(gpuMalloc(&d_in, T * din * sizeof(int64_t)));
    GPU_CHECK(gpuMalloc(&d_q, T * din * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&d_m, T * ng * sizeof(int64_t)));
    GPU_CHECK(gpuMalloc(&d_acc, T * dout * ng * sizeof(int32_t)));
    GPU_CHECK(gpuMalloc(&d_scale, dout * sizeof(int64_t)));
    GPU_CHECK(gpuMalloc(&d_out, T * dout * sizeof(int64_t)));
    GPU_CHECK(gpuMemcpy(d_in, in, T * din * sizeof(int64_t), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(d_scale, wscale, dout * sizeof(int64_t), gpuMemcpyHostToDevice));

    LinearOpDevice(d_in, w, d_scale, T, din, dout, group, qmax, ws_shift, d_out, d_q, d_m, d_acc);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuGetLastError());

    GPU_CHECK(gpuMemcpy(out, d_out, T * dout * sizeof(int64_t), gpuMemcpyDeviceToHost));

    gpuFree(d_in);
    gpuFree(d_q);
    gpuFree(d_m);
    gpuFree(d_acc);
    gpuFree(d_scale);
    gpuFree(d_out);
}

/** The weight multiplier of every output channel, from the stored exponents. */
std::vector<int64_t> WeightScales(const std::vector<int64_t>& exponents, int64_t ws_shift)
{
    std::vector<int64_t> out(exponents.size());
    for (size_t o = 0; o < exponents.size(); ++o) {
        const int64_t e = exponents[o] + ws_shift;
        // The shift is never by a negative number: `1 << -20` is undefined
        // behaviour in C++, and on the hardware it shifts the other way,
        // which is how a negative exponent used to turn into a zero
        // multiplier and silently zero out the channels that had one.
        out[o] = (e < 0 || e > 62) ? 0 : (int64_t{1} << e);
    }
    return out;
}

} // namespace aperture_gpu_forward
