// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// BLAKE3 and the ApertureMatMul v1 tree hash, as host/device functions.
//
// This header is included by both the CUDA kernel
// (contrib/gpu-miner/src/aperture_gpu_v1.cu) and the host check
// (contrib/gpu-miner/src/aperture_gpu_v1_hostcheck.cpp), so there is exactly
// one implementation of the tree and the host check tests the code the device
// actually runs.
//
// The layout is the reference layout from
// src/crypto/blake3/blake3_portable.c (compress_pre): state[0..7] is the
// chaining value, state[8..11] is IV[0..3], state[12..13] is the 64-bit
// counter, state[14] is the block length and state[15] is the flags.
//
// Why the compression is here rather than compiled from the node's tree
// ---------------------------------------------------------------------
// The reference's portable compression cannot be compiled for the device
// directly: it reaches the initialisation vector and the message schedule
// through `static const` arrays in a host-only header, and the device cannot
// read those. Compiling the reference for the device therefore means
// re-declaring those tables by hand, which reintroduces exactly the risk this
// file is meant to remove - a single mistyped constant produces a hash that
// disagrees with the node, which is a consensus bug and not a performance
// bug.
//
// So the tables live here, and the host check compares the compression they
// feed against the reference implementation byte for byte. A mistyped
// constant fails the host check immediately rather than silently producing a
// wrong hash.
//
// Only two constants are transcribed at all: the initialisation vector and
// the message permutation. The reference's seven-row message schedule is not
// transcribed; it is *derived* from the permutation, because applying the
// permutation once per round reproduces the schedule exactly. The host check
// proves that identity against the reference's own table and then compares
// the compression itself over randomised inputs.
//
// The constants are read through accessor functions rather than through
// namespace-scope arrays because a namespace-scope `constexpr` array is not
// readable from device code (nvcc rejects it), and a `__device__` array
// cannot be read by the host check. An accessor that returns a small struct
// by value keeps the constant in registers on the device and in ordinary
// memory on the host, with one source for both.

#ifndef APERTURE_GPU_V1_B3_H
#define APERTURE_GPU_V1_B3_H

#include <stddef.h>
#include <stdint.h>

#if !defined(__CUDACC__) && !defined(__HIPCC__)
#include <vector>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD __host__ __device__
#else
#define HD
#endif

namespace aperture_gpu_v1 {

// ---------------------------------------------------------------------------
// The constants.
//
// The initialisation vector, the reference's IV
// (src/crypto/blake3/blake3_impl.h). These bytes are consensus-critical: a
// single wrong digit changes every hash the kernel produces.
struct B3Iv {
    uint32_t w[8];
};

HD inline B3Iv B3GetIv()
{
    B3Iv v;
    v.w[0] = 0x6A09E667u;
    v.w[1] = 0xBB67AE85u;
    v.w[2] = 0x3C6EF372u;
    v.w[3] = 0xA54FF53Au;
    v.w[4] = 0x510E527Fu;
    v.w[5] = 0x9B05688Cu;
    v.w[6] = 0x1F83D9ABu;
    v.w[7] = 0x5BE0CD19u;
    return v;
}

// The message permutation: BLAKE3's {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5,
// 9, 14, 15, 8}. The reference's schedule row 1 is this permutation, and the
// later rows are the permutation applied again, so the whole seven-row table
// follows from these sixteen numbers.
struct B3Perm {
    uint8_t idx[16];
};

HD inline B3Perm B3GetPerm()
{
    B3Perm p;
    p.idx[0] = 2;
    p.idx[1] = 6;
    p.idx[2] = 3;
    p.idx[3] = 10;
    p.idx[4] = 7;
    p.idx[5] = 0;
    p.idx[6] = 4;
    p.idx[7] = 13;
    p.idx[8] = 1;
    p.idx[9] = 11;
    p.idx[10] = 12;
    p.idx[11] = 5;
    p.idx[12] = 9;
    p.idx[13] = 14;
    p.idx[14] = 15;
    p.idx[15] = 8;
    return p;
}

constexpr uint32_t B3_CHUNK_START = 1;
constexpr uint32_t B3_CHUNK_END = 2;
constexpr uint32_t B3_PARENT = 4;
constexpr uint32_t B3_ROOT = 8;

constexpr size_t B3_BLOCK_LEN = 64;
constexpr size_t B3_CHUNK_LEN = 1024;

HD inline uint32_t Rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

HD inline uint32_t Load32(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

HD inline void Store32(uint8_t* p, uint32_t v)
{
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

// ---------------------------------------------------------------------------
// The compression, as the reference's portable path computes it.
//
// These are the reference's compress_pre, round_fn and g, transcribed so that
// they compile for both the host and the device. The host check compares the
// result against the reference's own portable implementation over randomised
// inputs, so a transcription error cannot survive the check.
// ---------------------------------------------------------------------------

/** The reference's g function: the quarter-round mixing function. */
HD inline void B3G(uint32_t* state, size_t a, size_t b, size_t c, size_t d, uint32_t x, uint32_t y)
{
    state[a] = state[a] + state[b] + x;
    state[d] = Rotr(state[d] ^ state[a], 16);
    state[c] = state[c] + state[d];
    state[b] = Rotr(state[b] ^ state[c], 12);
    state[a] = state[a] + state[b] + y;
    state[d] = Rotr(state[d] ^ state[a], 8);
    state[c] = state[c] + state[d];
    state[b] = Rotr(state[b] ^ state[c], 7);
}

/** The reference's round_fn: one round of the permutation. */
HD inline void B3Round(uint32_t state[16], const uint32_t* msg)
{
    // Mix the columns.
    B3G(state, 0, 4, 8, 12, msg[0], msg[1]);
    B3G(state, 1, 5, 9, 13, msg[2], msg[3]);
    B3G(state, 2, 6, 10, 14, msg[4], msg[5]);
    B3G(state, 3, 7, 11, 15, msg[6], msg[7]);

    // Mix the rows.
    B3G(state, 0, 5, 10, 15, msg[8], msg[9]);
    B3G(state, 1, 6, 11, 12, msg[10], msg[11]);
    B3G(state, 2, 7, 8, 13, msg[12], msg[13]);
    B3G(state, 3, 4, 9, 14, msg[14], msg[15]);
}

/** The reference's compress_pre: the state before the seven rounds. */
HD inline void B3CompressPre(uint32_t state[16], const uint32_t cv[8], const uint8_t block[B3_BLOCK_LEN],
                             uint8_t block_len, uint64_t counter, uint8_t flags)
{
    const B3Iv iv = B3GetIv();
    const B3Perm perm = B3GetPerm();

    uint32_t m[16], t[16];
    for (int k = 0; k < 16; ++k) m[k] = Load32(block + 4 * k);

    state[0] = cv[0];
    state[1] = cv[1];
    state[2] = cv[2];
    state[3] = cv[3];
    state[4] = cv[4];
    state[5] = cv[5];
    state[6] = cv[6];
    state[7] = cv[7];
    state[8] = iv.w[0];
    state[9] = iv.w[1];
    state[10] = iv.w[2];
    state[11] = iv.w[3];
    state[12] = static_cast<uint32_t>(counter);
    state[13] = static_cast<uint32_t>(counter >> 32);
    state[14] = static_cast<uint32_t>(block_len);
    state[15] = static_cast<uint32_t>(flags);

    // Seven rounds, with the message permuted between them. The reference's
    // schedule row r is the permutation applied r times, so this is the
    // reference's round function with its table folded in.
    auto permute = [&](const uint32_t in[16], uint32_t out[16]) {
        for (int k = 0; k < 16; ++k) out[k] = in[perm.idx[k]];
    };

    B3Round(state, m);
    permute(m, t);
    B3Round(state, t);
    permute(t, m);
    B3Round(state, m);
    permute(m, t);
    B3Round(state, t);
    permute(t, m);
    B3Round(state, m);
    permute(m, t);
    B3Round(state, t);
    permute(t, m);
    B3Round(state, m);
}

/**
 * The reference's compress_in_place: the chaining value after the block.
 *
 * The chaining value is state[0..7] ^ state[8..15].
 */
HD inline void CompressInPlace(uint32_t cv[8], const uint8_t block[B3_BLOCK_LEN], uint8_t block_len, uint64_t counter,
                               uint8_t flags)
{
    uint32_t state[16];
    B3CompressPre(state, cv, block, block_len, counter, flags);
    for (int i = 0; i < 8; ++i) cv[i] = state[i] ^ state[i + 8];
}

/**
 * The reference's compress_xof: the 64-byte extendable-output block.
 *
 * The lower half is state[0..7] ^ state[8..15]; the upper half is
 * state[8..15] ^ the *input* chaining value.
 */
HD inline void CompressXof(const uint32_t cv[8], const uint8_t block[B3_BLOCK_LEN], uint8_t block_len, uint64_t counter,
                           uint8_t flags, uint8_t out[64])
{
    uint32_t state[16];
    B3CompressPre(state, cv, block, block_len, counter, flags);
    for (int i = 0; i < 8; ++i) {
        Store32(&out[0 * 4 + 4 * i], state[i] ^ state[i + 8]);
        Store32(&out[32 + 4 * i], state[i + 8] ^ cv[i]);
    }
}

// ---------------------------------------------------------------------------
// The tree.
//
// The reference's tree over the chunk chaining values is the left-complete
// tree: the left subtree of a node over `count` chunks holds the largest
// power of two below `count`. That tree is also produced by merging adjacent
// pairs level by level and carrying an odd leftover up unchanged, so the
// tree can be built as a sequence of levels instead of by a recursive
// descent.
//
// The level is one function, `TreeLevelSlot`, and both the host and the
// device call it: the host in a loop, the device with one thread per slot.
// So the two cannot disagree about the shape of the tree.
// ---------------------------------------------------------------------------

/**
 * A chunk's output node, the way the reference's chunk state represents it.
 *
 * The reference's chunk state buffers the input and compresses it a block at a
 * time. `chunk_state_update` compresses a block only while more than a block
 * remains, so the chunk's last bytes stay in the buffer. `chunk_state_output`
 * then makes an output node out of what is left:
 *
 *   input_cv  = the chunk's chaining value before that last block
 *   block     = the last bytes, zero-padded
 *   block_len = how many of them are real
 *   flags     = CHUNK_END, plus CHUNK_START when no block was compressed
 *
 * Two earlier drafts of this file compressed the last block inside the loop,
 * which is a different hash. The reference's shape is the one above.
 */
struct ChunkNode {
    uint32_t cv[8];     //!< the chunk's chaining value before the last block
    uint8_t block[64];  //!< the last block, zero-padded
    uint8_t block_len;  //!< its real length
    uint8_t flags;      //!< the chunk's flags
    uint64_t counter;   //!< the chunk's counter
};

/** Build a chunk's output node. */
HD inline void ChunkNodeOf(const uint8_t* data, uint64_t n_bytes, uint64_t chunk_index, ChunkNode& out)
{
    const uint64_t offset = chunk_index * B3_CHUNK_LEN;
    const uint64_t remaining = n_bytes > offset ? n_bytes - offset : 0;
    const uint64_t chunk_bytes = remaining < B3_CHUNK_LEN ? remaining : B3_CHUNK_LEN;

    const B3Iv iv = B3GetIv();
    uint32_t cv[8];
    for (int k = 0; k < 8; ++k) cv[k] = iv.w[k];

    uint8_t block[B3_BLOCK_LEN];
    uint64_t done = 0;
    // The reference compresses while more than a block remains, so a full
    // 1024-byte chunk compresses 15 blocks and leaves 64 in the buffer.
    while (chunk_bytes - done > B3_BLOCK_LEN) {
        for (uint64_t i = 0; i < B3_BLOCK_LEN; ++i) block[i] = data[offset + done + i];
        // chunk_state_maybe_start_flag is CHUNK_START only while
        // blocks_compressed == 0.
        CompressInPlace(cv, block, B3_BLOCK_LEN, chunk_index, done == 0 ? B3_CHUNK_START : 0);
        done += B3_BLOCK_LEN;
    }
    const uint64_t rest = chunk_bytes - done;
    // The reference's chunk buffer is zeroed on reset and only the new bytes
    // are written, so the padding beyond `rest` is always zero.
    for (uint64_t i = 0; i < B3_BLOCK_LEN; ++i) {
        block[i] = (i < rest) ? data[offset + done + i] : 0;
    }
    uint8_t flags = B3_CHUNK_END;
    if (done == 0) flags |= B3_CHUNK_START;

    for (int k = 0; k < 8; ++k) out.cv[k] = cv[k];
    for (int i = 0; i < B3_BLOCK_LEN; ++i) out.block[i] = block[i];
    out.block_len = static_cast<uint8_t>(rest);
    out.flags = flags;
    out.counter = chunk_index;
}

/** A chunk's chaining value, as the reference's output_chaining_value. */
HD inline void NodeCV(const ChunkNode& node, uint32_t out_cv[8])
{
    uint32_t cv[8];
    for (int k = 0; k < 8; ++k) cv[k] = node.cv[k];
    // The counter is the chunk's own, as the reference's chunk_state_output
    // passes self->chunk_counter.
    CompressInPlace(cv, node.block, node.block_len, node.counter, node.flags);
    for (int k = 0; k < 8; ++k) out_cv[k] = cv[k];
}

/** A chunk's chaining value. */
HD inline void ChunkCV(const uint8_t* data, uint64_t n_bytes, uint64_t chunk_index, uint32_t out_cv[8])
{
    ChunkNode node;
    ChunkNodeOf(data, n_bytes, chunk_index, node);
    NodeCV(node, out_cv);
}

/** The chaining value of a parent node over two children. */
HD inline void TreeMerge(const uint32_t left[8], const uint32_t right[8], uint32_t out_cv[8])
{
    const B3Iv iv = B3GetIv();
    uint8_t block[B3_BLOCK_LEN];
    for (int k = 0; k < 8; ++k) Store32(block + 4 * k, left[k]);
    for (int k = 0; k < 8; ++k) Store32(block + 32 + 4 * k, right[k]);
    for (int k = 0; k < 8; ++k) out_cv[k] = iv.w[k];
    CompressInPlace(out_cv, block, B3_BLOCK_LEN, 0, B3_PARENT);
}

/**
 * One slot of one level of the tree.
 *
 * The level merges the pairs (0,1), (2,3), ... into the output slots 0, 1,
 * ... and, when the count is odd, carries the last input slot into the last
 * output slot unchanged.
 *
 * `in` and `out` must be different buffers: the device runs one thread per
 * slot, so they are read and written at the same time.
 *
 * The device calls this with one thread per slot; the host calls it in a
 * loop. Both get the same tree.
 */
HD inline void TreeLevelSlot(const uint32_t* in, uint32_t* out, uint32_t count, uint32_t slot)
{
    if (2 * slot + 1 < count) {
        TreeMerge(&in[static_cast<size_t>(2 * slot) * 8], &in[static_cast<size_t>(2 * slot + 1) * 8],
                  &out[static_cast<size_t>(slot) * 8]);
    } else if ((count & 1) != 0 && 2 * slot == count - 1) {
        // The odd leftover is carried up unchanged.
        for (int k = 0; k < 8; ++k) {
            out[static_cast<size_t>(slot) * 8 + k] = in[static_cast<size_t>(count - 1) * 8 + k];
        }
    }
}

/** The number of slots after one level. */
HD inline uint32_t TreeLevelCount(uint32_t count) { return (count + 1) / 2; }

/**
 * The digest of a tree whose root is a parent node over two children.
 *
 * The reference compresses the root node with the ROOT flag, so the digest
 * comes from the root's two children rather than from a chaining value.
 */
HD inline void TreeRootDigest(const uint32_t left[8], const uint32_t right[8], uint8_t digest[32])
{
    const B3Iv iv = B3GetIv();
    uint8_t block[B3_BLOCK_LEN];
    for (int k = 0; k < 8; ++k) Store32(block + 4 * k, left[k]);
    for (int k = 0; k < 8; ++k) Store32(block + 32 + 4 * k, right[k]);
    uint8_t xof[64];
    CompressXof(iv.w, block, B3_BLOCK_LEN, 0, B3_PARENT | B3_ROOT, xof);
    for (int k = 0; k < 32; ++k) digest[k] = xof[k];
}

/**
 * The digest of a message of one chunk, whose root is the chunk itself.
 */
HD inline void TreeRootChunkDigest(const ChunkNode& node, uint8_t digest[32])
{
    uint8_t xof[64];
    CompressXof(node.cv, node.block, node.block_len, 0, node.flags | B3_ROOT, xof);
    for (int k = 0; k < 32; ++k) digest[k] = xof[k];
}

// ---------------------------------------------------------------------------
// The two matrices.
//
// The message is TAG || header, which is 17 + 80 = 97 bytes: one full 64-byte
// block plus 33 bytes. The reference does
//
//   blake3_hasher_init();
//   blake3_hasher_update(TAG);
//   blake3_hasher_update(header);
//   blake3_hasher_finalize(out, 2*n*n);
//
// and finalize with a long output is the XOF path. The message is one chunk,
// so the chunk state holds the 33 trailing bytes after having compressed the
// first 64 with CHUNK_START. The chunk's output is then extended: block k of
// the XOF is CompressXof(chunk_cv, trailing_block, 33, counter = k,
// CHUNK_END | ROOT).
// ---------------------------------------------------------------------------

// The tag. Like the other constants it is read through an accessor, because
// a namespace-scope `constexpr` array is not readable from device code.
struct V1Tag {
    char text[sizeof("ApertureMatMul/v1")]; //!< the tag, with its terminator
    size_t len;                            //!< its length without the terminator
};

HD inline V1Tag V1GetTag()
{
    V1Tag t;
    const char tag[sizeof("ApertureMatMul/v1")] = "ApertureMatMul/v1";
    for (size_t i = 0; i < sizeof(tag); ++i) t.text[i] = tag[i];
    t.len = sizeof(tag) - 1;
    return t;
}

struct XofSeed {
    uint32_t cv[8];     //!< the chunk's chaining value after the first block
    uint8_t block[64];  //!< the trailing bytes, zero-padded
    uint32_t block_len; //!< how many of them are real (33)
};

/** Build the seed: compress TAG||header's first 64 bytes, keep the rest. */
HD inline XofSeed MakeSeed(const unsigned char header[80])
{
    const B3Iv iv = B3GetIv();
    const V1Tag tag = V1GetTag();
    uint8_t msg[128];
    for (size_t i = 0; i < tag.len; ++i) msg[i] = static_cast<uint8_t>(tag.text[i]);
    for (size_t i = 0; i < 80; ++i) msg[tag.len + i] = header[i];
    const size_t total = tag.len + 80;
    for (size_t i = total; i < sizeof(msg); ++i) msg[i] = 0;

    XofSeed s;
    for (int k = 0; k < 8; ++k) s.cv[k] = iv.w[k];
    CompressInPlace(s.cv, msg, 64, 0, B3_CHUNK_START);
    for (size_t i = 0; i < 64; ++i) s.block[i] = msg[64 + i];
    s.block_len = static_cast<uint32_t>(total - 64);
    return s;
}

/** Fill the XOF stream: one 64-byte block per call. */
HD inline void XofBlock(const XofSeed& seed, uint64_t blk, uint8_t out[64])
{
    CompressXof(seed.cv, seed.block, seed.block_len, blk, B3_CHUNK_END | B3_ROOT, out);
}

// ---------------------------------------------------------------------------
// The whole tree, on the host.
//
// The device builds the same tree with the same `TreeLevelSlot`, one thread
// per slot. This host version is what the host check compares against the
// reference library, and it is what a host-side caller wants.
// ---------------------------------------------------------------------------

#if !defined(__CUDACC__) && !defined(__HIPCC__)

/**
 * The 32-byte digest of a message, the way the reference's finalize produces
 * it.
 *
 * The root node differs by the number of chunks:
 *
 *   - one chunk: the root is the chunk itself, so the digest is the chunk's
 *     own XOF output with the ROOT flag;
 *   - two or more: the root is a parent node, so the digest is the XOF output
 *     of the key over the 64-byte parent block, with the PARENT and ROOT
 *     flags.
 */
inline void Digest(const uint8_t* data, uint64_t n_bytes, uint8_t digest[32])
{
    const uint64_t n_chunks = (n_bytes + B3_CHUNK_LEN - 1) / B3_CHUNK_LEN;

    if (n_chunks <= 1) {
        // The root is the chunk itself.
        ChunkNode node;
        ChunkNodeOf(data, n_bytes, 0, node);
        TreeRootChunkDigest(node, digest);
        return;
    }

    // The chunk chaining values.
    std::vector<uint32_t> a(static_cast<size_t>(n_chunks) * 8), b(static_cast<size_t>(n_chunks) * 8);
    for (uint64_t ch = 0; ch < n_chunks; ++ch) {
        ChunkCV(data, n_bytes, ch, &a[static_cast<size_t>(ch) * 8]);
    }

    // The levels, until two slots are left: they are the root's children.
    uint32_t count = static_cast<uint32_t>(n_chunks);
    while (count > 2) {
        for (uint32_t slot = 0; slot < count; ++slot) {
            TreeLevelSlot(a.data(), b.data(), count, slot);
        }
        a.swap(b);
        count = TreeLevelCount(count);
    }

    TreeRootDigest(&a[0], &a[8], digest);
}

#endif // host only

} // namespace aperture_gpu_v1

#endif // APERTURE_GPU_V1_B3_H
