// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/powv3.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>

#include <cstring>
#include <string>

namespace intmodel {
namespace {

const char* const SPEC_TAG = "AperturePoWSpec/v1";
const char* const BATCH_TAG = "AperturePoWBatch/v1";

void PushU32(std::vector<unsigned char>& out, uint32_t v)
{
    unsigned char b[4];
    WriteLE32(b, v);
    out.insert(out.end(), b, b + 4);
}

void PushU64(std::vector<unsigned char>& out, uint64_t v)
{
    unsigned char b[8];
    WriteLE64(b, v);
    out.insert(out.end(), b, b + 8);
}

} // namespace

std::vector<unsigned char> PoWSpec::Encode() const
{
    std::vector<unsigned char> out;
    out.insert(out.end(), SPEC_TAG, SPEC_TAG + std::char_traits<char>::length(SPEC_TAG));
    out.insert(out.end(), corpus_root.begin(), corpus_root.end());
    out.insert(out.end(), weights_root.begin(), weights_root.end());
    out.insert(out.end(), seed.begin(), seed.end());
    PushU64(out, corpus_len);
    PushU32(out, batch_size);
    PushU64(out, static_cast<uint64_t>(knobs.lr_q16));
    PushU64(out, static_cast<uint64_t>(knobs.beta1_q16));
    PushU64(out, static_cast<uint64_t>(knobs.beta2_q16));
    PushU64(out, static_cast<uint64_t>(knobs.eps_q16));
    return out;
}

std::vector<unsigned char> PoWSpec::Commitment() const
{
    const std::vector<unsigned char> bytes = Encode();
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, bytes.data(), bytes.size());
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

bool PoWSpec::Valid() const
{
    return corpus_root.size() == 32 && weights_root.size() == 32 && seed.size() == 32 &&
           corpus_len > 0 && batch_size > 0 && knobs.lr_q16 > 0 && knobs.beta1_q16 > 0 &&
           knobs.beta2_q16 > 0 && knobs.eps_q16 >= 0;
}

std::vector<unsigned char> PoWBatch::Encode() const
{
    std::vector<unsigned char> out;
    out.insert(out.end(), BATCH_TAG, BATCH_TAG + std::char_traits<char>::length(BATCH_TAG));
    PushU32(out, static_cast<uint32_t>(entries.size()));
    for (const PoWBatchEntry& e : entries) {
        PushU64(out, e.index);
        PushU32(out, static_cast<uint32_t>(e.ids.size()));
        for (uint32_t id : e.ids) PushU32(out, id);
        PushU32(out, static_cast<uint32_t>(e.proof.size()));
        for (const std::vector<unsigned char>& level : e.proof) {
            out.insert(out.end(), level.begin(), level.end());
        }
    }
    return out;
}

std::vector<unsigned char> PoWBatch::Commitment() const
{
    const std::vector<unsigned char> bytes = Encode();
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, bytes.data(), bytes.size());
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

bool PoWBatch::Decode(const std::vector<unsigned char>& encoding, PoWBatch& out)
{
    out.entries.clear();
    const size_t tag_len = std::char_traits<char>::length(BATCH_TAG);
    if (encoding.size() < tag_len) return false;
    if (memcmp(encoding.data(), BATCH_TAG, tag_len) != 0) return false;
    size_t off = tag_len;
    auto read_u32 = [&](uint32_t& v) {
        if (off + 4 > encoding.size()) return false;
        v = ReadLE32(encoding.data() + off);
        off += 4;
        return true;
    };
    auto read_u64 = [&](uint64_t& v) {
        if (off + 8 > encoding.size()) return false;
        v = ReadLE64(encoding.data() + off);
        off += 8;
        return true;
    };
    uint32_t count = 0;
    if (!read_u32(count)) return false;
    // The count is bounded by the bytes that are left: every entry needs
    // at least an index and a length, so a count that cannot fit is refused
    // rather than allocated.
    if (count > (encoding.size() - off) / 12) return false;
    out.entries.reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
        PoWBatchEntry e;
        if (!read_u64(e.index)) return false;
        uint32_t n_ids = 0;
        if (!read_u32(n_ids)) return false;
        if (n_ids > (encoding.size() - off) / 4) return false;
        e.ids.resize(n_ids);
        for (uint32_t i = 0; i < n_ids; ++i) {
            uint32_t id = 0;
            if (!read_u32(id)) return false;
            e.ids[i] = id;
        }
        uint32_t n_levels = 0;
        if (!read_u32(n_levels)) return false;
        if (n_levels > (encoding.size() - off) / 32) return false;
        e.proof.resize(n_levels);
        for (uint32_t i = 0; i < n_levels; ++i) {
            e.proof[i].resize(32);
            if (off + 32 > encoding.size()) return false;
            memcpy(e.proof[i].data(), encoding.data() + off, 32);
            off += 32;
        }
        out.entries.push_back(std::move(e));
    }
    // Trailing bytes would give the encoding two readings, so they are
    // refused.
    return off == encoding.size();
}

bool PoWBatch::VerifyMembership(const std::vector<unsigned char>& corpus_root) const
{
    for (const PoWBatchEntry& e : entries) {
        if (!Corpus::Verify(corpus_root, static_cast<size_t>(e.index), e.ids, e.proof)) return false;
    }
    return true;
}

bool PoWBatch::Valid(uint32_t vocab_size, uint64_t corpus_len) const
{
    if (entries.empty()) return false;
    std::vector<uint64_t> seen;
    for (const PoWBatchEntry& e : entries) {
        // A sequence of one token has no position with a target, so it is
        // not a sequence the training can run on.
        if (e.ids.size() < 2 || e.index >= corpus_len) return false;
        for (uint32_t id : e.ids) {
            if (id >= vocab_size) return false;
        }
        for (const std::vector<unsigned char>& level : e.proof) {
            if (level.size() != 32) return false;
        }
        // The indices are distinct: the batch is a set of sequences, not the
        // same sequence twice.
        for (uint64_t s : seen) {
            if (s == e.index) return false;
        }
        seen.push_back(e.index);
    }
    return true;
}

bool PoWBatch::MatchesWindow(uint64_t base, uint32_t count, uint64_t corpus_len) const
{
    if (entries.size() != count) return false;
    const std::vector<uint64_t> window = PoWBatchWindow(base, count, corpus_len);
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].index != window[i]) return false;
    }
    return true;
}

std::vector<uint64_t> PoWBatchWindow(uint64_t base, uint32_t count, uint64_t corpus_len)
{
    std::vector<uint64_t> window;
    if (count == 0 || corpus_len == 0) return window;
    window.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        window.push_back((base + i) % corpus_len);
    }
    return window;
}

bool PoWBatchTrace(const IntModel& model, const PoWBatch& batch, BatchTrace& trace, std::string& error)
{
    trace.clear();
    // One entry per weight matmul of the model, in the model's op order: the
    // ticket names the op, and the panel is cut from that op's activation.
    const size_t nops = model.Ops().size();
    std::vector<std::vector<int8_t>> q(nops);
    std::vector<unsigned int> rows(nops, 0);
    std::vector<unsigned int> din(nops, 0);

    for (const PoWBatchEntry& e : batch.entries) {
        std::vector<OpTrace> one;
        if (!model.TrainingTrace(e.ids, one, error)) return false;
        if (one.size() != nops) {
            error = "the training forward pass gave the wrong number of ops";
            return false;
        }
        for (size_t i = 0; i < nops; ++i) {
            if (din[i] == 0) {
                din[i] = one[i].d_in;
            } else if (din[i] != one[i].d_in) {
                error = "the training forward pass gave inconsistent activation widths";
                return false;
            }
            // The rows of the batch's sequences, concatenated in the batch's
            // order: the same concatenation the proof of work's kernel makes
            // over the block's requests.
            q[i].insert(q[i].end(), one[i].q.begin(), one[i].q.end());
            rows[i] += one[i].rows;
        }
    }

    trace.reserve(nops);
    for (size_t i = 0; i < nops; ++i) {
        OpTrace t;
        t.op = static_cast<uint16_t>(i);
        t.rows = rows[i];
        t.d_in = din[i];
        t.q = std::move(q[i]);
        trace.push_back(std::move(t));
    }
    return true;
}

bool PoWPanel(const BatchTrace& trace, uint16_t op, uint32_t tile_i, uint32_t span_s,
              unsigned int r, std::vector<int8_t>& panel)
{
    panel.clear();
    if (r == 0) return false;
    const OpTrace* found = nullptr;
    for (const OpTrace& t : trace) {
        if (t.op == op) {
            found = &t;
            break;
        }
    }
    if (!found) return false;
    const unsigned int d_in = found->d_in;
    // The K-block has to be inside the activation's columns, and the rank
    // has to divide them: the ticket geometry requires it, and a panel that
    // does not fit is not a panel of this op.
    if (d_in % r != 0) return false;
    if (static_cast<uint64_t>(span_s) * r + r > d_in) return false;
    // The row tile has to be inside the activation's rows, and this is the
    // anti-Pearl check's sharpest edge. The proof of work's kernel pads the
    // rows up to a multiple of the rank, so its last tile reaches into the
    // padding - and a panel of zeroes is a panel a miner can produce
    // *without running the forward pass at all*. A ticket that names such a
    // tile is not a ticket over the model's activation, so it is refused
    // rather than recomputed: the miner and the validator have to agree on
    // which tiles are real.
    if (static_cast<uint64_t>(tile_i) * r + r > found->rows) return false;

    panel.assign(static_cast<size_t>(r) * r, 0);
    for (unsigned int x = 0; x < r; ++x) {
        const uint64_t row = static_cast<uint64_t>(tile_i) * r + x;
        std::memcpy(panel.data() + static_cast<size_t>(x) * r,
                    found->q.data() + static_cast<size_t>(row) * d_in + static_cast<size_t>(span_s) * r, r);
    }
    return true;
}

bool PoWPanelMatches(const IntModel& model, const PoWBatch& batch, uint16_t op,
                     uint32_t tile_i, uint32_t span_s, unsigned int r,
                     const std::vector<int8_t>& claimed, std::string& why)
{
    const std::vector<matmulpow_ticket::Op>& ops = model.Ops();
    if (op >= ops.size()) {
        why = "the ticket names an op the model does not have";
        return false;
    }
    BatchTrace trace;
    std::string error;
    if (!PoWBatchTrace(model, batch, trace, error)) {
        why = "the batch's forward pass failed: " + error;
        return false;
    }
    std::vector<int8_t> panel;
    if (!PoWPanel(trace, op, tile_i, span_s, r, panel)) {
        why = "the ticket names a tile that is not in the activation";
        return false;
    }
    // The activation's width has to be the op's width: the kernel takes the
    // tile's stride from the op, so a panel cut with another stride is not
    // the panel the kernel computed.
    for (const OpTrace& t : trace) {
        if (t.op == op && t.d_in != ops[op].d_in) {
            why = "the activation's width is not the op's width";
            return false;
        }
    }
    if (claimed.size() != panel.size()) {
        why = "the panel has the wrong size";
        return false;
    }
    if (claimed != panel) {
        why = "the panel is not the model's activation panel for this batch";
        return false;
    }
    return true;
}

} // namespace intmodel
