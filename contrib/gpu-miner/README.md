aperture-gpu: GPU kernels for ApertureMatMul v1 and v3
======================================================

GPU mining for the ApertureMatMul proofs of work: v3 (`doc/pouw-v3.md`), the
proof of useful work, and v1 (`doc/matmulpow.md`), the plain proof of work.
The v1 kernel is described at the end of this file.

GPU mining for the ApertureMatMul proof of useful work (`doc/tickets.md`). One
nonce runs entirely on the device, for each weight matmul of the training's
forward pass:

1. **Noise.** BLAKE3 XOF blocks, one thread per 64-byte block, giving the
   ternary factors E_L, E_R, F_L and F_R.
2. **Operands.** A' = A + E_L·E_R and W'ᵀ = W + (F_L·F_R)ᵀ.
3. **Tickets.** Every r×r×r ticket tile, one 32-lane group per ticket:
   - **Portable path** (CUDA sm_61+ and HIP): `dp4a` int8 dot products, any
     r ≤ 32.
   - **Tensor-core path** (CUDA sm_72+, r = 32): WMMA int8 m16n16k16, 2×2
     fragments over two K halves. Operands are staged in shared memory so
     every fragment pointer is 256-bit aligned.
4. **Hash.** Fold with a 32-lane xor-shuffle reduction, then the ticket's
   BLAKE3 hash and the target check (`atomicMin` keeps the lowest winning
   ticket).

Tickets are numbered like the CPU kernels, so `Miner::Search` returns
exactly the ticket that `matmulpow_ticket::SearchNonce` returns. Every hit is
re-verified on the host with the consensus reference `TicketPoW` before it
is reported.

Build
-----

```
cmake -S contrib/gpu-miner -B build-gpu          # CUDA, sm_75/80/86/89/90
cmake --build build-gpu
build-gpu/gpu_selftest
```

`-DAPERTURE_GPU_HIP=ON` builds the portable path for AMD GPUs through the HIP
compat macros (`__builtin_amdgcn_sdot4`, 32-wide shuffles).

**Stratum V2 miner.** Configure sv2-tp with `-DAPERTURE_CUDA=ON`
(`contrib/sv2-tp/build.sh` passes extra CMake flags through `CMAKE_ARGS`).
Then run `aperture-sv2-miner -kernel=cuda ...`. With r = 32 it uses the
tensor-core path, otherwise the portable path.

`deltanet_gpu_check`
--------------------

The Gated DeltaNet recurrence (`src/deltanet_gpu.cu`), forward and backward,
against the node's reference `deltanet::DeltaRule` / `DeltaRuleBwd`
(`src/model/deltanet.cpp`), byte for byte, on the node's pinned forward golden
values and on several random shapes with the state carried in. In the forward
one thread owns one v column and runs the token loop for it, so there is no
cross-thread reduction and the result is exact by construction. The backward
replays the forward into a scratch buffer, and its cross-column sums go
through shared-memory atomics - integer addition is exact, and the one `rdiv`
the node applies to each sum is applied once, after a barrier, in the same
place the node applies it. The conv (with the SiLU), the L2 norm, the alpha/beta gates and the
z-gated output norm - each in both directions - are checked the same way,
against the node's own functions and primitives; the recurrence's backward
is checked against `DeltaRuleBwd`; and the whole linear-attention half is
assembled from them (with the device weight-matmul path for the
projections) and compared with the node's
`IntModel::LinearAttentionForward`. The generic weight-matmul backward is
checked against the node's `LinearBwd` as well (the input's gradient and the
weights'), and the whole layer's backward is assembled from all of them and
compared raw, by name, with the node's `IntModel::LayerBackward` - the FFN
included, so the input's gradient is compared too. Exit codes: 0 passed,
1 mismatch, 77 no GPU.

Throughput: the recurrence's state is register-resident for `dk` of 32, 64
and 128 (a template parameter, with the global-memory kernel as the fallback
for other sizes), and the token's k and q rows are staged in shared memory
once per block instead of being read from global by every thread. The check
prints a baseline for a Felixitas-shaped recurrence; the remaining win is
chaining the layer's kernels on the device so the intermediates never
round-trip through host memory (each kernel's wrapper copies in and out
today).

`gpu_selftest`
--------------

1. **Host check** (needs no GPU). The device math (BLAKE3 compression, the
   Fold term with the 32-lane grouping and shuffle reduction, the ticket
   message layout, the noise stream) is `__host__ __device__` code, run on
   the CPU against the consensus reference.
2. **Device check.** Every ticket of a nonce at r = 8, 16 and 32, on both
   tile paths, must be bit-identical to the CPU kernels. `Search` must pick
   the same ticket as the CPU.
3. **Throughput.** Tickets per second and GMAC/s of ticket work for a
   1024 → 1024 op with 256 rows.

Exit codes: 0 passed, 1 mismatch, 77 no GPU (the host check still runs).

Verification status
-------------------

| | Status |
|---|---|
| CUDA device code, sm_75/80/86/90 | Compiles to cubins (clang 18 + CUDA 12.9 headers, `check_compile.sh`). The PTX contains `wmma.mma.sync…m16n16k16.s32.s8.s8.s32` and `dp4a.s32.s32`. |
| Host link, including `aperture-sv2-miner -kernel=cuda` | Links against libcudart. Without a GPU it reports "no GPU device". |
| Device math on the host | `HostCheck` passes. Deliberate bugs in Fold and in the BLAKE3 message permutation are caught. |
| Kernels on a GPU | **Run and passed** on an NVIDIA GeForce RTX 3050 Laptop GPU (sm_86), CUDA 13.5, 2026-12-03. Every ticket of every path is bit-identical to the CPU reference at r = 8, 16 and 32, on both the portable and the tensor-core path, and `Search` picks the same ticket as the CPU. Measured on that device: portable 1,974,667 tickets/s (64.7 GMAC/s of ticket work), tensor-core 11,045,028 tickets/s (361.9 GMAC/s). The tensor-core path is 5.6x the portable path, which confirms that the ticket shape is not the bottleneck it was assumed to be at this scale. |
| HIP | **Not compiled yet**: no ROCm toolchain was available. |
| v1 device code | Compiles for sm_86 (CUDA 13.5) and **runs**: `aperture_gpu_v1_selftest` passes on an RTX 3050 Laptop GPU. The device's proof-of-work hash is bit-identical to the node's reference at n = 16, 32, 64, 128 and 512, on both product paths (the portable dp4a path and the int8 tensor cores), and the target comparison finds and misses the same hashes the CPU does. |
| v1 miner against a node | **Run and passed**: against a regtest node the miner mined blocks that the node accepted (heights 2 to 12), at 3,310 hashes/s (0.302 ms per nonce) with the tensor cores against the optimised CPU's 12.67 ms - a speedup of 37x to 42x. |

The v1 proof of work has a GPU kernel
------------------------------------------

`contrib/gpu-miner` covers **v2 and v1**. ApertureMatMul v1
(`doc/matmulpow.md`) has a device implementation
(`src/aperture_gpu_v1.cu`): one nonce runs entirely on the device, in four
launches.

1. **Matrices.** The BLAKE3 XOF of `"ApertureMatMul/v1" || header` gives the
   two n x n int8 matrices; one thread per 64-byte block of the stream.
2. **Product.** `C = A * B` with an int8 GEMM and int32 accumulation
   (`dp4a` dot products, CUDA sm_61+ and HIP).
3. **Tree.** The product's chunk chaining values, one thread per chunk.
4. **Hash.** The tree's merge levels, the digest, and the proof-of-work hash
   against the target.

A v1 device kernel is tractable for a reason that a float GEMM is not: every
entry of the product is at most `n * 128 * 128` in absolute value, which is
2^23 at n = 512 - **256 times below the int32 maximum**. No partial sum can
overflow, so integer addition is associative and commutative and the
reduction order cannot change the result. The device product is therefore
bit-identical to the CPU reference for any tiling, any split-K and any
instruction mix, with no reduction order to pin.

The device's BLAKE3 - the long XOF and the full tree hash, which the v2
kernel does not have - lives in `src/aperture_gpu_v1_b3.h` and is shared with
the host check, so there is one implementation and it is the one the device
runs. Two things keep it honest:

- Only two constants are transcribed: the initialisation vector and the
  message permutation. The reference's seven-row message schedule is *not*
  transcribed; it is derived from the permutation, because the second row is
  the permutation and the later rows are the permutation applied again.
- The host check compares the compression against the reference's own portable
  implementation over randomised inputs (every block length, counter and flag
  combination), the tree against the reference library at 52 lengths, the XOF
  against the reference library, and the whole proof-of-work hash against
  `src/crypto/matmulpow.cpp` at n = 32 and n = 512.

The tree is the reference's left-complete tree, but it is not built by
recursion: merging adjacent pairs level by level and carrying an odd leftover
up unchanged produces the same tree, and the level is one function that the
host check and the device both call.

```
cmake -S contrib/gpu-miner -B build-gpu -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-gpu
build-gpu/aperture_gpu_v1_hostcheck   # no GPU needed
build-gpu/aperture_gpu_v1_selftest    # needs a GPU
```

`aperture_gpu_v1_selftest` checks the device's proof-of-work hash against the
node's CPU reference at n = 16, 32, 64, 128 and 512, checks that the target
comparison finds and misses the same hashes the CPU does, and reports the
throughput against the CPU. The conv (with the SiLU), the L2 norm, the alpha/beta gates and the
z-gated output norm - each in both directions - are checked the same way,
against the node's own functions and primitives; the recurrence's backward
is checked against `DeltaRuleBwd`; and the whole linear-attention half is
assembled from them (with the device weight-matmul path for the
projections) and compared with the node's
`IntModel::LinearAttentionForward`. The generic weight-matmul backward is
checked against the node's `LinearBwd` as well (the input's gradient and the
weights'), and the whole layer's backward is assembled from all of them and
compared raw, by name, with the node's `IntModel::LayerBackward` - the FFN
included, so the input's gradient is compared too. Exit codes: 0 passed,
1 mismatch, 77 no GPU.

Measured on an RTX 3050 Laptop (sm_86), CUDA 13.5, 2026-12-03: the device's
hash is bit-identical to the node's reference at every dimension, and the
device is **37x** the optimised CPU at n = 512 (2,951 hashes/s = 0.339 ms per
nonce, against 78.9 hashes/s = 12.67 ms per nonce). The phase times are XOF
0.104 ms, transpose 0.008 ms, GEMM 0.090 ms, chunk chaining values 0.097 ms,
tree 0.033 ms - so on the device it is the **BLAKE3, not the GEMM**, that
costs the time, and the next step for a faster kernel is a 4-way 32-bit SIMD
compression rather than an int8 tensor-core GEMM.

The ApertureMatMul v1 GPU solo miner
-----------------------------------

`src/aperture_gpu_v1_miner.cpp` is a solo miner for ApertureMatMul v1 that
computes the proof of work on the GPU. It talks to the node over JSON-RPC:
`getblocktemplate` for the work, `submitblock` for the result. The coinbase
transaction, the merkle root and the witness commitment are built with the
node's own transaction and merkle code, so the block is the block the node
would have assembled itself.

```
cmake -S contrib/gpu-miner -B build-gpu -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-gpu
build-gpu/aperture-gpu-v1-miner --rpcuser=<user> --rpcpassword=<password> \
    --rpcport=9432 --address=<address> --dim=512
```

The dimension is the consensus parameter of the proof of work: 512 on mainnet
and testnet, 32 on regtest. `--payout` takes a scriptPubKey as hex instead of
an address. The miner loops over nonces, and the device computes the whole
proof of work for each one: the XOF that generates the matrices, the int8
GEMM, the tree hash of the product, and the final hash.

The product has two paths on the device: the portable `dp4a` path (CUDA sm_61+
and HIP) and the int8 tensor cores (WMMA m16n16k16, sm_75+, dimension a
multiple of 64 - the production dimension 512 is). Both give the same hash, bit
for bit, because the product is exact integer arithmetic and the reduction
order cannot change it.

**Verified on an RTX 3050 Laptop (sm_86), CUDA 13.5, 2026-12-04**: against a
regtest node, the miner mined blocks that the node accepted, at 3,306 hashes per
second (0.302 ms per nonce) with the tensor cores and 2,916 (0.343 ms) with
the portable path - 37x to 42x the optimised CPU's 12.67 ms per nonce. The
device's proof-of-work hash is bit-identical to the node's own reference at
every dimension and on both product paths (`aperture_gpu_v1_selftest`).

`check_compile.sh <cuda-root>` repeats the compile checks without nvcc or a
GPU. The CUDA root can be assembled from the `nvidia-cuda-runtime-cu12`,
`nvidia-cuda-nvcc-cu12`, `nvidia-curand-cu12` and `nvidia-cuda-cccl-cu12`
wheels, plus `fatbinary` from conda-forge's `cuda-nvcc-tools`.


