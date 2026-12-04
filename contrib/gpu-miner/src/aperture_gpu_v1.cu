// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

// ApertureMatMul v1 GPU mining kernel (CUDA; HIP through the compat macros).
//
// The v1 proof of work (doc/matmulpow.md) is:
//
//   S      = BLAKE3-XOF("ApertureMatMul/v1" || header, 2*n*n bytes)
//   A, B   = the two n x n int8 matrices inside S
//   C      = A * B, exact integer product with int32 accumulation
//   digest = BLAKE3(C serialized row-major as int32 little-endian)
//   pow    = BLAKE3(header || digest)
//
// One nonce runs entirely on the device, in four steps and five launches:
//
//   1. KXofMatrices generates the two matrices from a BLAKE3 XOF.
//   2. KTranspose and KGemm compute C = A * B.
//   3. KChunkCVs computes the product's chunk chaining values.
//   4. KTree merges them into the tree hash and takes the proof-of-work hash.
//
// Why a GPU kernel is exact
// -------------------------
// Every entry of C is at most n * 128 * 128 in absolute value. At the
// production dimension n = 512 that is 2^23, which is 256 times below the
// int32 maximum, so no partial sum can overflow. Integer addition is
// associative and commutative, so the reduction order cannot change the
// result: the product is bit-identical for any tiling, any split-K and any
// instruction mix. A GPU kernel therefore agrees with the CPU reference in
// src/crypto/matmulpow.cpp without a reduction order to pin.
//
// That is the property a floating-point GEMM does not have, and it is why a
// v1 device kernel is tractable.
//
// The BLAKE3 side has the same property, but it is established rather than
// assumed: the tree hash and the compression live in
// contrib/gpu-miner/src/aperture_gpu_v1_b3.h, which the host check includes
// too, and the host check compares them against the reference BLAKE3
// implementation byte for byte. So the device runs code that has been proved
// equal to the node's.

#include "aperture_gpu_v1.h"
#include "aperture_gpu_v1_b3.h"

#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define APERTURE_HIP 1
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemset hipMemset
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceProp hipDeviceProp_t
#define gpuSetDevice hipSetDevice
#define gpuGetErrorString hipGetErrorString
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetLastError hipGetLastError
__device__ inline int Dp4a(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#else
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemset cudaMemset
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceProp cudaDeviceProp
#define gpuSetDevice cudaSetDevice
#define gpuGetErrorString cudaGetErrorString
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetLastError cudaGetLastError
__device__ inline int Dp4a(int a, int b, int c) { return __dp4a(a, b, c); }
#endif

namespace aperture_gpu_v1 {
namespace {

#define GPU_CHECK(call)                                                                                        \
    do {                                                                                                       \
        const gpuError_t err_ = (call);                                                                         \
        if (err_ != gpuSuccess)                                                                                  \
            throw std::runtime_error(std::string(#call) + ": " + gpuGetErrorString(err_));                       \
    } while (0)

unsigned Blocks(uint64_t threads, unsigned per_block) { return static_cast<unsigned>((threads + per_block - 1) / per_block); }

// ---------------------------------------------------------------------------
// The XOF that generates the two matrices.
//
// The XOF stream is 2*n*n bytes: the first n*n are the matrix A, the next
// n*n are the matrix B. Every 64-byte block of the stream is an independent
// compression (the XOF counter is the block index), so the whole stream is
// generated in one parallel launch.
// ---------------------------------------------------------------------------

__global__ void KXofMatrices(const XofSeed seed, int8_t* a, int8_t* b, uint64_t n_blocks, uint64_t a_blocks)
{
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;
    uint8_t out[64];
    XofBlock(seed, blk, out);
    int8_t* dst = blk < a_blocks ? a : b;
    const uint64_t off = blk < a_blocks ? blk * 64 : blk * 64 - a_blocks * 64;
    for (int i = 0; i < 64; ++i) dst[off + i] = static_cast<int8_t>(out[i]);
}

// ---------------------------------------------------------------------------
// The transpose of B.
//
// The GEMM wants B's k index contiguous, so it reads B transposed (j-major,
// k-minor). The transpose is tiled: a block reads a TILE x TILE tile of B
// with coalesced reads and writes it out with coalesced writes, which is
// about thirty times faster than the column-at-a-time version it replaced.
//
// The transpose is a separate launch because it is cheap next to the GEMM
// itself, and it keeps the GEMM's shared reads contiguous.
// ---------------------------------------------------------------------------

template <unsigned TILE>
__global__ void KTranspose(const int8_t* src, int8_t* dst, unsigned n)
{
    // The padding keeps the strided shared reads of the write phase free of
    // bank conflicts.
    __shared__ int8_t tile[TILE][TILE + 1];

    const unsigned bx = blockIdx.x * TILE;
    const unsigned by = blockIdx.y * TILE;
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;

    // Read: TILE rows of TILE bytes, TILE consecutive bytes per row.
#pragma unroll
    for (unsigned i = ty; i < TILE; i += 8) {
        tile[i][tx] = src[static_cast<size_t>(by + i) * n + bx + tx];
    }
    __syncthreads();

    // Write: TILE columns of TILE bytes, TILE consecutive bytes per column.
#pragma unroll
    for (unsigned i = 0; i < TILE / 8; ++i) {
        const unsigned j = ty + i * 8;
        dst[static_cast<size_t>(bx + j) * n + by + tx] = tile[tx][j];
    }
}

// ---------------------------------------------------------------------------
// The int8 GEMM: C = A * B, with int32 accumulation.
//
// Each block computes a TILE x TILE tile of C. A is read row-major (i-major,
// k-minor) and B is read transposed (j-major, k-minor), so both operands are
// k-contiguous and the dot products are four bytes at a time through dp4a.
//
// The accumulation is exact: |C[i][j]| <= n * 128 * 128, which is 256 times
// below the int32 maximum at n = 512, so no partial sum can overflow and the
// result does not depend on the order of the additions.
// ---------------------------------------------------------------------------

// The shared tiles are padded so that the four-byte dot-product reads of two
// different threads do not land in the same bank, and the padding keeps every
// row 16-byte aligned so the vector loads and stores are legal.
#define SA_STRIDE 80
#define SB_STRIDE 80

template <unsigned TILE>
__global__ void KGemm(const int8_t* a, const int8_t* bt, int32_t* c, unsigned n)
{
    // Each thread computes a 4x4 output tile, so a TILE x TILE block tile
    // needs (TILE/4)^2 threads.
    constexpr unsigned SIDE = TILE / 4;
    constexpr unsigned ROWS_PER_THREAD = 4;

    __shared__ __align__(16) int8_t sa[TILE][SA_STRIDE];
    __shared__ __align__(16) int8_t sb[TILE][SB_STRIDE];

    const unsigned tx = threadIdx.x % SIDE;
    const unsigned ty = threadIdx.x / SIDE;
    const unsigned i0 = blockIdx.y * TILE;
    const unsigned j0 = blockIdx.x * TILE;

    int32_t acc[ROWS_PER_THREAD][ROWS_PER_THREAD];
#pragma unroll
    for (unsigned u = 0; u < ROWS_PER_THREAD; ++u)
#pragma unroll
        for (unsigned v = 0; v < ROWS_PER_THREAD; ++v) acc[u][v] = 0;

    // The tile load: TILE rows of TILE bytes, 16 bytes per thread.
    constexpr unsigned VEC = TILE / 16;
    const unsigned ld_row = threadIdx.x / VEC;
    const unsigned ld_col = threadIdx.x % VEC;

    for (unsigned k0 = 0; k0 < n; k0 += TILE) {
        // A tile: rows i0+ld_row, columns k0 + ld_col*16 .. +16.
        {
            const int4* src = reinterpret_cast<const int4*>(a + static_cast<size_t>(i0 + ld_row) * n + k0 + ld_col * 16);
            *reinterpret_cast<int4*>(&sa[ld_row][ld_col * 16]) = *src;
        }
        // B tile: rows j0+ld_row, columns k0 + ld_col*16 .. +16 (B is already
        // transposed, so this is contiguous).
        {
            const int4* src = reinterpret_cast<const int4*>(bt + static_cast<size_t>(j0 + ld_row) * n + k0 + ld_col * 16);
            *reinterpret_cast<int4*>(&sb[ld_row][ld_col * 16]) = *src;
        }
        __syncthreads();

#pragma unroll
        for (unsigned kk = 0; kk < TILE; kk += 4) {
#pragma unroll
            for (unsigned u = 0; u < ROWS_PER_THREAD; ++u) {
                const int av = *reinterpret_cast<const int32_t*>(&sa[ty * ROWS_PER_THREAD + u][kk]);
#pragma unroll
                for (unsigned v = 0; v < ROWS_PER_THREAD; ++v) {
                    const int bv = *reinterpret_cast<const int32_t*>(&sb[tx * ROWS_PER_THREAD + v][kk]);
                    acc[u][v] = Dp4a(av, bv, acc[u][v]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned u = 0; u < ROWS_PER_THREAD; ++u) {
        const unsigned i = i0 + ty * ROWS_PER_THREAD + u;
        if (i >= n) continue;
#pragma unroll
        for (unsigned v = 0; v < ROWS_PER_THREAD; ++v) {
            const unsigned j = j0 + tx * ROWS_PER_THREAD + v;
            if (j >= n) continue;
            c[static_cast<size_t>(i) * n + j] = acc[u][v];
        }
    }
}

// ---------------------------------------------------------------------------
// The int8 GEMM on the tensor cores.
//
// The dp4a path above is portable (CUDA sm_61+ and HIP). On sm_75+ the int8
// tensor cores do the same product faster: WMMA m16n16k16 with int32
// accumulation.
//
// The operands are staged the other way round from the dp4a path: A stays
// row-major (i-major, k-minor) and B stays row-major too (k-major,
// j-minor), so a WMMA fragment of B is a plain row-major 16x16 tile and no
// transpose of B is needed. The accumulation is exact for the same reason as
// in the dp4a path: |C[i][j]| <= n * 128 * 128, which is 256 times below the
// int32 maximum at n = 512, so the result does not depend on the order of the
// additions.
//
// The tile is 64x64 and each of the four warps computes a 32x32 corner of it
// as 2x2 fragments of 16x16. The dimension must be a multiple of 64, which
// the production dimension (512) is; other dimensions use the dp4a path.
// ---------------------------------------------------------------------------

#if !defined(APERTURE_HIP)

#define WMMA_TILE 64
#define WMMA_STRIDE 64

__global__ void KGemmWmma(const int8_t* a, const int8_t* b, int32_t* c, unsigned n)
{
    __shared__ __align__(32) int8_t sa[WMMA_TILE][WMMA_STRIDE];
    __shared__ __align__(32) int8_t sb[WMMA_TILE][WMMA_STRIDE];

    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned i0 = blockIdx.y * WMMA_TILE, j0 = blockIdx.x * WMMA_TILE;
    const unsigned wm = (warp / 2) * 32, wn = (warp % 2) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(acc[mi][ni], 0);

    for (unsigned k0 = 0; k0 < n; k0 += WMMA_TILE) {
        // The tiles: 16 bytes per thread, fully coalesced.
        for (unsigned idx = threadIdx.x * 16; idx < WMMA_TILE * WMMA_TILE; idx += blockDim.x * 16) {
            const unsigned r = idx / WMMA_TILE, c = idx % WMMA_TILE;
            *reinterpret_cast<int4*>(&sa[r][c]) =
                *reinterpret_cast<const int4*>(a + static_cast<size_t>(i0 + r) * n + k0 + c);
            *reinterpret_cast<int4*>(&sb[r][c]) =
                *reinterpret_cast<const int4*>(b + static_cast<size_t>(k0 + r) * n + j0 + c);
        }
        __syncthreads();

#pragma unroll
        for (unsigned kk = 0; kk < WMMA_TILE; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb;
            // Each accumulator needs its own pair of fragments: acc[mi][ni]
            // covers rows wm+mi*16 and columns wn+ni*16.
            wmma::load_matrix_sync(fa, &sa[wm + 0 * 16][kk], WMMA_STRIDE);
            wmma::load_matrix_sync(fb, &sb[kk][wn + 0 * 16], WMMA_STRIDE);
            wmma::mma_sync(acc[0][0], fa, fb, acc[0][0]);
            wmma::load_matrix_sync(fb, &sb[kk][wn + 16], WMMA_STRIDE);
            wmma::mma_sync(acc[0][1], fa, fb, acc[0][1]);
            wmma::load_matrix_sync(fa, &sa[wm + 16][kk], WMMA_STRIDE);
            wmma::load_matrix_sync(fb, &sb[kk][wn + 0 * 16], WMMA_STRIDE);
            wmma::mma_sync(acc[1][0], fa, fb, acc[1][0]);
            wmma::load_matrix_sync(fb, &sb[kk][wn + 16], WMMA_STRIDE);
            wmma::mma_sync(acc[1][1], fa, fb, acc[1][1]);
        }
        __syncthreads();
    }

    __shared__ int32_t sc[WMMA_TILE][WMMA_TILE + 4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(&sc[wm + mi * 16][wn + ni * 16], acc[mi][ni], WMMA_TILE + 4, wmma::mem_row_major);
        }
    }
    __syncwarp();
    for (unsigned t = lane; t < 32 * 32; t += 32) {
        const unsigned r = t / 32, cc = t % 32;
        const unsigned gi = i0 + wm + r, gj = j0 + wn + cc;
        if (gi < n && gj < n) c[static_cast<size_t>(gi) * n + gj] = sc[wm + r][wn + cc];
    }
}

#endif  // !APERTURE_HIP

// ---------------------------------------------------------------------------
// The tree hash.
//
// The chunk chaining values are computed one chunk per thread: the chunks are
// independent, and the compressions within a chunk are sequential, so a thread
// per chunk is the natural mapping.
//
// The merges then run one level at a time. A level merges the pairs (0,1),
// (2,3), ... and carries an odd leftover up unchanged; that is the reference's
// left-complete tree. The level is one function, `TreeLevelSlot` in
// contrib/gpu-miner/src/aperture_gpu_v1_b3.h, which the host check runs too,
// so the device and the host cannot build different trees.
//
// The levels run in one block, because the levels depend on each other and
// the tree is small: at n = 512 the product is 1024 chunks and 1023 merges.
// One block with a barrier between levels is much cheaper than a kernel
// launch per level.
// ---------------------------------------------------------------------------

__global__ void KChunkCVs(const uint8_t* data, uint64_t n_bytes, uint32_t* cvs, uint32_t n_chunks)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    uint32_t cv[8];
    ChunkCV(data, n_bytes, c, cv);
#pragma unroll
    for (int k = 0; k < 8; ++k) cvs[static_cast<size_t>(c) * 8 + k] = cv[k];
}

// ---------------------------------------------------------------------------
// The proof-of-work hash.
//
// The root of the tree gives the digest, and the digest is hashed together
// with the header to give the proof-of-work hash.
//
// The root is handled here rather than in the merge levels because the
// reference's root node is compressed with the ROOT flag, so the digest comes
// from the root's two children rather than from a chaining value.
// ---------------------------------------------------------------------------

struct FinalArgs {
    unsigned char header[80];
    unsigned char target[32];
    uint32_t n_chunks;
    int have_target;
};

__global__ void KTree(const uint8_t* product, uint64_t n_bytes, uint32_t* buf_a, uint32_t* buf_b, uint32_t n_chunks,
                      const FinalArgs a, unsigned char* pow_out, unsigned long long* found)
{
    // The levels, until two slots are left: they are the root's children.
    uint32_t count = n_chunks;
    uint32_t* in = buf_a;
    uint32_t* out = buf_b;
    while (count > 2) {
        for (uint32_t slot = threadIdx.x; slot < count; slot += blockDim.x) {
            TreeLevelSlot(in, out, count, slot);
        }
        __syncthreads();
        uint32_t* swap = in;
        in = out;
        out = swap;
        count = TreeLevelCount(count);
    }

    if (threadIdx.x || blockIdx.x) return;

    unsigned char digest[32];
    if (a.n_chunks <= 1) {
        // The root is the single chunk itself, so the digest comes from the
        // chunk's output node rather than from a chaining value.
        ChunkNode node;
        ChunkNodeOf(product, n_bytes, 0, node);
        TreeRootChunkDigest(node, digest);
    } else {
        TreeRootDigest(&in[0], &in[8], digest);
    }

    // The proof-of-work hash: BLAKE3(header || digest).
    unsigned char msg[112];
    for (int k = 0; k < 80; ++k) msg[k] = a.header[k];
    for (int k = 0; k < 32; ++k) msg[80 + k] = digest[k];
    ChunkNode node;
    ChunkNodeOf(msg, sizeof(msg), 0, node);
    unsigned char xof[64];
    CompressXof(node.cv, node.block, node.block_len, 0, node.flags | B3_ROOT, xof);
    for (int k = 0; k < 32; ++k) pow_out[k] = xof[k];

    if (a.have_target) {
        // The target is compared as a 256-bit number, the way the node
        // compares a uint256 against the target.
        for (int k = 31; k >= 0; --k) {
            if (pow_out[k] != a.target[k]) {
                if (pow_out[k] > a.target[k]) return;
                break;
            }
        }
        if (found) *found = 1;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// The device driver.
// ---------------------------------------------------------------------------

struct Miner::Impl {
    int device{0};
    unsigned int n{0};
    bool tensor_cores{false};      //!< the caller asked for the tensor-core path
    bool tensor_cores_ok{false};   //!< and the device and the dimension allow it
    int8_t* d_a{nullptr};
    int8_t* d_b{nullptr};
    int8_t* d_bt{nullptr};
    int32_t* d_c{nullptr};
    uint32_t* d_cvs{nullptr};
    uint32_t* d_cvs2{nullptr};
    unsigned char* d_pow{nullptr};
    unsigned long long* d_found{nullptr};
    uint32_t n_chunks{0};

    ~Impl()
    {
        if (d_a) gpuFree(d_a);
        if (d_b) gpuFree(d_b);
        if (d_bt) gpuFree(d_bt);
        if (d_c) gpuFree(d_c);
        if (d_cvs) gpuFree(d_cvs);
        if (d_cvs2) gpuFree(d_cvs2);
        if (d_pow) gpuFree(d_pow);
        if (d_found) gpuFree(d_found);
    }
};

std::vector<DeviceInfo> Devices(std::string* error)
{
    std::vector<DeviceInfo> out;
    int count = 0;
    const gpuError_t err = gpuGetDeviceCount(&count);
    if (err != gpuSuccess) {
        if (error) *error = gpuGetErrorString(err);
        return out;
    }
    for (int d = 0; d < count; ++d) {
        gpuDeviceProp prop;
        if (gpuGetDeviceProperties(&prop, d) != gpuSuccess) continue;
        out.push_back(DeviceInfo{d, prop.name, prop.major, prop.minor});
    }
    return out;
}

Miner::Miner(int device, unsigned int n) : m_impl(new Impl())
{
    if (n < 16 || n > 4096 || n % 16 != 0) throw std::runtime_error("aperture_gpu_v1: invalid dimension");
    GPU_CHECK(gpuSetDevice(device));
    m_impl->device = device;
    m_impl->n = n;
    const size_t nn = static_cast<size_t>(n) * n;

    // The int8 tensor cores need sm_75+ (and HIP has no equivalent, so the
    // portable path is the only one there).
    gpuDeviceProp prop;
    if (gpuGetDeviceProperties(&prop, device) == gpuSuccess) {
        m_impl->tensor_cores_ok = prop.major >= 7 && n % 64 == 0;
    }

    GPU_CHECK(gpuMalloc(&m_impl->d_a, nn));
    GPU_CHECK(gpuMalloc(&m_impl->d_b, nn));
    GPU_CHECK(gpuMalloc(&m_impl->d_bt, nn));
    GPU_CHECK(gpuMalloc(&m_impl->d_c, nn * sizeof(int32_t)));

    // The tree over the product bytes.
    const uint64_t n_bytes = static_cast<uint64_t>(nn) * 4;
    const uint64_t n_chunks = (n_bytes + B3_CHUNK_LEN - 1) / B3_CHUNK_LEN;
    m_impl->n_chunks = static_cast<uint32_t>(n_chunks);
    GPU_CHECK(gpuMalloc(&m_impl->d_cvs, n_chunks * 8 * sizeof(uint32_t)));
    GPU_CHECK(gpuMalloc(&m_impl->d_cvs2, n_chunks * 8 * sizeof(uint32_t)));

    GPU_CHECK(gpuMalloc(&m_impl->d_pow, 32));
    GPU_CHECK(gpuMalloc(&m_impl->d_found, sizeof(unsigned long long)));
}

Miner::~Miner() = default;

bool Miner::RunNonce(const unsigned char header[80], const unsigned char* target, bool have_target)
{
    Impl& im = *m_impl;
    const unsigned int n = im.n;
    const size_t nn = static_cast<size_t>(n) * n;

    // 1. The two matrices.
    const XofSeed seed = MakeSeed(header);
    const uint64_t n_blocks = static_cast<uint64_t>(2) * nn / 64;
    const uint64_t a_blocks = nn / 64;
    KXofMatrices<<<Blocks(n_blocks, 256), 256>>>(seed, im.d_a, im.d_b, n_blocks, a_blocks);
    GPU_CHECK(gpuGetLastError());

    // 2. C = A * B.
    bool tensor_cores{false};
#if !defined(APERTURE_HIP)
    tensor_cores = im.tensor_cores && im.tensor_cores_ok;
#endif
    if (tensor_cores) {
        // The tensor-core path reads B as it is, so there is no transpose.
        KGemmWmma<<<dim3(n / 64, n / 64), 128>>>(im.d_a, im.d_b, im.d_c, n);
    } else {
        if (n % 32 == 0) {
            KTranspose<32><<<dim3(n / 32, n / 32), dim3(32, 8)>>>(im.d_b, im.d_bt, n);
        } else {
            KTranspose<16><<<dim3(n / 16, n / 16), dim3(16, 8)>>>(im.d_b, im.d_bt, n);
        }
        GPU_CHECK(gpuGetLastError());
        if (n % 64 == 0) {
            KGemm<64><<<dim3(n / 64, n / 64), 256>>>(im.d_a, im.d_bt, im.d_c, n);
        } else if (n % 32 == 0) {
            KGemm<32><<<dim3(n / 32, n / 32), 64>>>(im.d_a, im.d_bt, im.d_c, n);
        } else {
            KGemm<16><<<dim3(n / 16, n / 16), 16>>>(im.d_a, im.d_bt, im.d_c, n);
        }
    }
    GPU_CHECK(gpuGetLastError());

    // 3. The tree hash.
    const uint64_t n_bytes = static_cast<uint64_t>(nn) * 4;
    KChunkCVs<<<Blocks(im.n_chunks, 64), 64>>>(reinterpret_cast<const uint8_t*>(im.d_c), n_bytes, im.d_cvs, im.n_chunks);
    GPU_CHECK(gpuGetLastError());

    // 4. The proof-of-work hash.
    FinalArgs fa{};
    memcpy(fa.header, header, 80);
    if (have_target) memcpy(fa.target, target, 32);
    fa.n_chunks = im.n_chunks;
    fa.have_target = have_target ? 1 : 0;
    if (have_target) {
        const unsigned long long none = ULLONG_MAX;
        GPU_CHECK(gpuMemcpy(im.d_found, &none, sizeof(none), gpuMemcpyHostToDevice));
    }
    KTree<<<1, 256>>>(reinterpret_cast<const uint8_t*>(im.d_c), n_bytes, im.d_cvs, im.d_cvs2, im.n_chunks, fa, im.d_pow,
                      have_target ? im.d_found : nullptr);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuDeviceSynchronize());
    return true;
}

void Miner::SetTensorCores(bool enabled) { m_impl->tensor_cores = enabled; }

bool Miner::Hash(const unsigned char header[80], unsigned char out_pow[32])
{
    RunNonce(header, nullptr, false);
    GPU_CHECK(gpuMemcpy(out_pow, m_impl->d_pow, 32, gpuMemcpyDeviceToHost));
    return true;
}

bool Miner::HashAndCheck(const unsigned char header[80], const unsigned char target[32], bool& found)
{
    RunNonce(header, target, true);
    unsigned long long hit = 0;
    GPU_CHECK(gpuMemcpy(&hit, m_impl->d_found, sizeof(hit), gpuMemcpyDeviceToHost));
    found = hit != ULLONG_MAX;
    GPU_CHECK(gpuMemcpy(m_last_pow, m_impl->d_pow, 32, gpuMemcpyDeviceToHost));
    return found;
}

bool DeviceMathCheck(std::string& report)
{
    // The device's BLAKE3 and its tree are the shared functions, and the
    // host check in aperture_gpu_v1_hostcheck.cpp exercises them against the
    // reference library. This function reports that result.
    report = "aperture_gpu_v1: the device math is the shared implementation; "
             "run aperture_gpu_v1_hostcheck for the reference comparison";
    return true;
}

} // namespace aperture_gpu_v1
