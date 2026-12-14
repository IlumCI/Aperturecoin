// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/round.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>

#include <model/optim.h>

#include <cstring>
#include <string>

namespace intmodel {
namespace {

const char* const ROUND_TAG = "ApertureRound/v1";
const char* const WEIGHTS_TAG = "ApertureWeights/v1";
const char* const WEIGHTS_ROUND_TAG = "ApertureRoundWeights/v1";
const char* const COMMIT_TAG = "APSC";
const char* const CORPUS_TAG = "ApertureCorpus/v1";
const char* const RESULT_TAG = "ApertureResult/v1";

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

std::vector<unsigned char> RoundInputs::Encode() const
{
    std::vector<unsigned char> out;
    out.insert(out.end(), ROUND_TAG, ROUND_TAG + std::char_traits<char>::length(ROUND_TAG));
    out.insert(out.end(), corpus_root.begin(), corpus_root.end());
    out.insert(out.end(), seed.begin(), seed.end());
    out.insert(out.end(), incumbent_root.begin(), incumbent_root.end());
    out.insert(out.end(), incumbent_result.begin(), incumbent_result.end());
    PushU64(out, static_cast<uint64_t>(knobs.lr_q16));
    PushU64(out, static_cast<uint64_t>(knobs.beta1_q16));
    PushU64(out, static_cast<uint64_t>(knobs.beta2_q16));
    PushU64(out, static_cast<uint64_t>(knobs.eps_q16));
    PushU32(out, repetitions);
    PushU64(out, static_cast<uint64_t>(margin_q16));
    return out;
}

bool RoundInputs::Decode(const std::vector<unsigned char>& encoding, RoundInputs& out)
{
    const size_t tag_len = std::char_traits<char>::length(ROUND_TAG);
    if (encoding.size() < tag_len) return false;
    if (memcmp(encoding.data(), ROUND_TAG, tag_len) != 0) return false;
    // Every field is fixed width, so the encoding has exactly one reading:
    // the tag, the four roots, the four constants, the repetitions and the
    // margin.
    const size_t fixed = tag_len + 32 * 4 + 8 * 4 + 4 + 8;
    if (encoding.size() != fixed) return false;
    size_t off = tag_len;
    auto read_root = [&](std::vector<unsigned char>& dst) {
        dst.assign(encoding.begin() + off, encoding.begin() + off + 32);
        off += 32;
    };
    auto read_u64 = [&](int64_t& dst) {
        dst = static_cast<int64_t>(ReadLE64(encoding.data() + off));
        off += 8;
    };
    read_root(out.corpus_root);
    read_root(out.seed);
    read_root(out.incumbent_root);
    read_root(out.incumbent_result);
    read_u64(out.knobs.lr_q16);
    read_u64(out.knobs.beta1_q16);
    read_u64(out.knobs.beta2_q16);
    read_u64(out.knobs.eps_q16);
    out.repetitions = ReadLE32(encoding.data() + off);
    off += 4;
    read_u64(out.margin_q16);
    return out.Valid();
}

std::vector<unsigned char> RoundInputs::Commitment() const
{
    const std::vector<unsigned char> bytes = Encode();
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, bytes.data(), bytes.size());
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

bool RoundInputs::Valid() const
{
    return corpus_root.size() == 32 && seed.size() == 32 && incumbent_root.size() == 32 &&
           incumbent_result.size() == 32 &&
           repetitions > 0 && knobs.lr_q16 > 0 && knobs.beta1_q16 > 0 && knobs.beta2_q16 > 0 &&
           knobs.eps_q16 >= 0 && margin_q16 > 0;
}

std::vector<unsigned char> Corpus::Encode() const
{
    std::vector<unsigned char> out;
    out.insert(out.end(), CORPUS_TAG, CORPUS_TAG + std::char_traits<char>::length(CORPUS_TAG));
    PushU32(out, static_cast<uint32_t>(sequences.size()));
    for (const std::vector<uint32_t>& s : sequences) {
        PushU32(out, static_cast<uint32_t>(s.size()));
        for (uint32_t id : s) PushU32(out, id);
    }
    return out;
}

namespace {

const char* const CORPUS_LEAF_TAG = "ApertureCorpusLeaf/v1";
const char* const CORPUS_NODE_TAG = "ApertureCorpusNode/v1";

/** The leaf hash of one sequence: the tag, the length and the token ids. */
std::vector<unsigned char> CorpusLeafHash(const std::vector<uint32_t>& sequence)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, CORPUS_LEAF_TAG, std::char_traits<char>::length(CORPUS_LEAF_TAG));
    unsigned char b[4];
    WriteLE32(b, static_cast<uint32_t>(sequence.size()));
    blake3_hasher_update(&h, b, 4);
    for (uint32_t id : sequence) {
        WriteLE32(b, id);
        blake3_hasher_update(&h, b, 4);
    }
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

/** The hash of a pair of nodes. */
std::vector<unsigned char> CorpusNodeHash(const std::vector<unsigned char>& left,
                                          const std::vector<unsigned char>& right)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, CORPUS_NODE_TAG, std::char_traits<char>::length(CORPUS_NODE_TAG));
    blake3_hasher_update(&h, left.data(), left.size());
    blake3_hasher_update(&h, right.data(), right.size());
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

/** The leaves of the corpus's tree, padded to a power of two with zeroes. */
std::vector<std::vector<unsigned char>> CorpusLeaves(const Corpus& corpus)
{
    std::vector<std::vector<unsigned char>> leaves;
    leaves.reserve(corpus.sequences.size());
    for (const std::vector<uint32_t>& s : corpus.sequences) leaves.push_back(CorpusLeafHash(s));
    size_t size = 1;
    while (size < leaves.size()) size <<= 1;
    leaves.resize(size, std::vector<unsigned char>(32, 0));
    return leaves;
}

} // namespace

std::vector<unsigned char> Corpus::Commitment() const
{
    std::vector<std::vector<unsigned char>> level = CorpusLeaves(*this);
    if (level.empty()) return std::vector<unsigned char>(32, 0);
    while (level.size() > 1) {
        std::vector<std::vector<unsigned char>> next;
        next.reserve(level.size() / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            next.push_back(CorpusNodeHash(level[i], level[i + 1]));
        }
        level = std::move(next);
    }
    return level[0];
}

std::vector<std::vector<unsigned char>> Corpus::Proof(size_t index) const
{
    std::vector<std::vector<unsigned char>> proof;
    std::vector<std::vector<unsigned char>> level = CorpusLeaves(*this);
    if (index >= sequences.size()) return proof;
    size_t pos = index;
    while (level.size() > 1) {
        const size_t parent = pos / 2;
        const size_t sibling = (pos % 2 == 0) ? (parent * 2 + 1) : (parent * 2);
        proof.push_back(level[sibling]);
        std::vector<std::vector<unsigned char>> next;
        next.reserve(level.size() / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            next.push_back(CorpusNodeHash(level[i], level[i + 1]));
        }
        level = std::move(next);
        pos = parent;
    }
    return proof;
}

Corpus BuildTinyCorpus()
{
    // Eight sequences of nine tokens, the ids running from one to
    // seventy-two. The ids are inside the tiny model's vocabulary (257) and
    // the sequences are long enough for a training step.
    Corpus corpus;
    corpus.sequences.reserve(8);
    uint32_t id = 1;
    for (int s = 0; s < 8; ++s) {
        std::vector<uint32_t> seq;
        seq.reserve(9);
        for (int t = 0; t < 9; ++t) seq.push_back(id++);
        corpus.sequences.push_back(std::move(seq));
    }
    return corpus;
}

bool Corpus::Verify(const std::vector<unsigned char>& root, size_t index,
                    const std::vector<uint32_t>& sequence,
                    const std::vector<std::vector<unsigned char>>& proof)
{
    if (root.size() != 32) return false;
    for (const std::vector<unsigned char>& s : proof) {
        if (s.size() != 32) return false;
    }
    // The shape of the tree follows from the index and the proof's length:
    // the leaf sits on the left of its pair when its bit is clear.
    std::vector<unsigned char> node = CorpusLeafHash(sequence);
    for (size_t level = 0; level < proof.size(); ++level) {
        const bool left = ((index >> level) & 1) == 0;
        node = left ? CorpusNodeHash(node, proof[level]) : CorpusNodeHash(proof[level], node);
    }
    return node == root;
}

bool Corpus::Decode(const std::vector<unsigned char>& encoding, Corpus& out)
{
    size_t i = 0;
    if (encoding.size() < std::char_traits<char>::length(CORPUS_TAG)) return false;
    if (memcmp(encoding.data(), CORPUS_TAG, std::char_traits<char>::length(CORPUS_TAG)) != 0) return false;
    i += std::char_traits<char>::length(CORPUS_TAG);
    if (encoding.size() < i + 4) return false;
    const uint32_t count = ReadLE32(encoding.data() + i);
    i += 4;
    out.sequences.clear();
    // The count is bounded by the bytes that are left before it is reserved:
    // every sequence needs at least its length, and a count read straight
    // from the input would be an allocation the sender chooses (the ASan
    // fuzzer found exactly that).
    if (count > (encoding.size() - i) / 4) return false;
    out.sequences.reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
        if (encoding.size() < i + 4) return false;
        const uint32_t len = ReadLE32(encoding.data() + i);
        i += 4;
        if (encoding.size() < i + 4ULL * len) return false;
        std::vector<uint32_t> s(len);
        for (uint32_t j = 0; j < len; ++j) s[j] = ReadLE32(encoding.data() + i + 4 * j);
        i += 4ULL * len;
        out.sequences.push_back(std::move(s));
    }
    // Nothing may follow: an encoding with trailing bytes has two readings.
    return i == encoding.size();
}

bool Corpus::Valid(uint32_t vocab_size) const
{
    if (sequences.empty()) return false;
    for (const std::vector<uint32_t>& s : sequences) {
        if (s.empty()) return false;
        for (uint32_t id : s) {
            if (id >= vocab_size) return false;
        }
    }
    return true;
}

std::vector<unsigned char> RoundCommit::MarkerScript() const
{
    std::vector<unsigned char> out;
    out.push_back(0x6a); // OP_RETURN
    out.push_back(4);    // a direct push of four bytes
    out.insert(out.end(), COMMIT_TAG, COMMIT_TAG + 4);
    out.push_back(8); // a direct push of the round id
    unsigned char id[8];
    WriteLE64(id, round_id);
    out.insert(out.end(), id, id + 8);
    out.push_back(4); // a direct push of the family
    unsigned char fam[4];
    WriteLE32(fam, family);
    out.insert(out.end(), fam, fam + 4);
    out.push_back(32); // a direct push of the commitment
    out.insert(out.end(), inputs_commitment.begin(), inputs_commitment.end());
    return out;
}

bool RoundCommit::DecodeScript(const std::vector<unsigned char>& script, RoundCommit& out)
{
    // OP_RETURN || push(4) "APSC" || push(8) id || push(4) family ||
    // push(32) commitment.
    if (script.size() != 1 + 1 + 4 + 1 + 8 + 1 + 4 + 1 + 32) return false;
    if (script[0] != 0x6a || script[1] != 4) return false;
    if (memcmp(script.data() + 2, COMMIT_TAG, 4) != 0) return false;
    if (script[6] != 8 || script[15] != 4 || script[20] != 32) return false;
    out.round_id = ReadLE64(script.data() + 7);
    out.family = ReadLE32(script.data() + 16);
    out.inputs_commitment.assign(script.begin() + 21, script.end());
    return out.Valid();
}

bool RoundCommit::Valid() const
{
    return inputs_commitment.size() == 32;
}

std::vector<RoundCommit> FindCommits(const std::vector<std::vector<unsigned char>>& output_scripts)
{
    std::vector<RoundCommit> out;
    for (const std::vector<unsigned char>& script : output_scripts) {
        RoundCommit commit;
        if (RoundCommit::DecodeScript(script, commit)) out.push_back(std::move(commit));
    }
    return out;
}

std::vector<unsigned char> ResultCommitment(const std::vector<unsigned char>& inputs_commitment,
                                            const std::vector<unsigned char>& result_root)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, RESULT_TAG, std::char_traits<char>::length(RESULT_TAG));
    blake3_hasher_update(&h, inputs_commitment.data(), inputs_commitment.size());
    blake3_hasher_update(&h, result_root.data(), result_root.size());
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

std::vector<unsigned char> HashRoundWeights(const std::string& profile,
                                            const std::vector<RoundMatrix>& matrices)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, WEIGHTS_ROUND_TAG, std::char_traits<char>::length(WEIGHTS_ROUND_TAG));
    unsigned char b[8];
    WriteLE32(b, profile.size());
    blake3_hasher_update(&h, b, 4);
    blake3_hasher_update(&h, profile.data(), profile.size());
    WriteLE32(b, matrices.size());
    blake3_hasher_update(&h, b, 4);
    for (const RoundMatrix& m : matrices) {
        WriteLE32(b, m.name.size());
        blake3_hasher_update(&h, b, 4);
        blake3_hasher_update(&h, m.name.data(), m.name.size());
        WriteLE32(b, m.rows);
        blake3_hasher_update(&h, b, 4);
        WriteLE32(b, m.cols);
        blake3_hasher_update(&h, b, 4);
        for (int64_t e : m.exps) {
            WriteLE64(b, static_cast<uint64_t>(e));
            blake3_hasher_update(&h, b, 8);
        }
        for (int8_t v : m.q) {
            b[0] = static_cast<unsigned char>(v);
            blake3_hasher_update(&h, b, 1);
        }
    }
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

std::vector<unsigned char> HashWeights(const std::string& profile,
                                       const std::vector<int8_t>& q,
                                       const std::vector<int64_t>& exps,
                                       uint32_t rows, uint32_t cols)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, WEIGHTS_TAG, std::char_traits<char>::length(WEIGHTS_TAG));
    unsigned char b[8];
    WriteLE32(b, profile.size());
    blake3_hasher_update(&h, b, 4);
    blake3_hasher_update(&h, profile.data(), profile.size());
    WriteLE32(b, rows);
    blake3_hasher_update(&h, b, 4);
    WriteLE32(b, cols);
    blake3_hasher_update(&h, b, 4);
    for (uint32_t r = 0; r < rows; ++r) {
        WriteLE64(b, static_cast<uint64_t>(exps[r]));
        blake3_hasher_update(&h, b, 8);
    }
    for (int8_t v : q) {
        b[0] = static_cast<unsigned char>(v);
        blake3_hasher_update(&h, b, 1);
    }
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return std::vector<unsigned char>(out, out + 32);
}

/**
 * Write an int64 into a tensor's bytes, little endian.
 *
 * The tensors are little endian on the wire, so the write is done byte by
 * byte rather than by a memcpy: the host's order is not the format's.
 */
void WriteLE64(unsigned char* p, int64_t v)
{
    const uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) p[i] = static_cast<unsigned char>((u >> (8 * i)) & 0xFF);
}

bool RunRound(IntModel& model, const Corpus& corpus, const RoundKnobs& knobs, uint32_t repetitions,
              std::vector<RoundMatrix>& out, std::string& error)
{
    const std::vector<IntModel::Matrix>& mats = model.Matrices();
    if (mats.empty()) {
        error = "the model has no matrices a round can train";
        return false;
    }
    const uint32_t vocab = model.Config().vocab_size;
    if (!corpus.Valid(vocab)) {
        error = "the corpus does not fit the model";
        return false;
    }
    if (knobs.lr_q16 <= 0 || knobs.beta1_q16 <= 0 || knobs.beta2_q16 <= 0 || knobs.eps_q16 < 0) {
        error = "the optimizer's constants are out of range";
        return false;
    }

    FixedPointOptimizer opt(knobs.lr_q16, knobs.beta1_q16, knobs.beta2_q16, knobs.eps_q16);
    std::vector<OptimizerState> states;
    states.reserve(mats.size());
    for (const IntModel::Matrix& m : mats) states.push_back(opt.NewState(m.rows));

    for (uint32_t rep = 0; rep < repetitions; ++rep) {
        for (const std::vector<uint32_t>& seq : corpus.sequences) {
            if (seq.size() < 2) {
                error = "the corpus has a sequence that is too short to train on";
                return false;
            }
            // The targets: the token that follows each one. The last token
            // is only a target, so its own target is never read.
            std::vector<uint32_t> targets(seq.begin() + 1, seq.end());
            targets.push_back(0);

            std::vector<IntModel::Gradient> grads;
            std::string gerr;
            if (!model.Backprop(seq, targets, grads, gerr)) {
                error = gerr;
                return false;
            }

            for (size_t i = 0; i < mats.size(); ++i) {
                const IntModel::Matrix& m = mats[i];
                const IntModel::Gradient* g = nullptr;
                for (const IntModel::Gradient& cand : grads) {
                    if (cand.name == m.name) {
                        g = &cand;
                        break;
                    }
                }
                if (!g || g->rows != m.rows || g->cols != m.cols) {
                    error = "the gradient does not match the matrix " + m.name;
                    return false;
                }
                std::vector<int8_t> q;
                std::vector<int64_t> exps;
                opt.Step(states[i], std::vector<int8_t>(m.w, m.w + static_cast<size_t>(m.rows) * m.cols),
                         std::vector<int64_t>(m.scale, m.scale + m.rows), g->q, g->exps, q, exps, states[i]);
                std::memcpy(m.w, q.data(), q.size());
                for (uint32_t o = 0; o < m.rows; ++o) WriteLE64(reinterpret_cast<unsigned char*>(m.scale + o), exps[o]);
            }
        }
    }

    out.clear();
    for (const IntModel::Matrix& m : mats) {
        RoundMatrix rm;
        rm.name = m.name;
        rm.rows = m.rows;
        rm.cols = m.cols;
        rm.exps.resize(m.rows);
        for (uint32_t o = 0; o < m.rows; ++o) {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(m.scale + o);
            uint64_t u = 0;
            for (int i = 7; i >= 0; --i) u = (u << 8) | p[i];
            rm.exps[o] = static_cast<int64_t>(u);
        }
        rm.q.assign(m.w, m.w + static_cast<size_t>(m.rows) * m.cols);
        out.push_back(std::move(rm));
    }
    return true;
}

bool RoundPanel(const IntModel& model, const std::vector<uint32_t>& ids, uint16_t op,
                uint32_t tile_i, uint32_t span_s, unsigned int r, std::vector<int8_t>& panel)
{
    panel.clear();
    if (r == 0) return false;
    // The forward pass, with every weight matmul's input reported. The
    // trace's op is the op's index in the model's list, which is the index
    // the proof of work's ticket names.
    std::vector<OpTrace> trace;
    std::vector<int64_t> x = model.Tokens(ids);
    const size_t T = ids.size();
    for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
        model.Layer(l, x, T, &trace);
    }
    const OpTrace* found = nullptr;
    for (const OpTrace& tr : trace) {
        if (tr.op == op) {
            found = &tr;
            break;
        }
    }
    if (!found) return false;
    if (static_cast<uint64_t>(tile_i) * r + r > found->rows) return false;
    if (static_cast<uint64_t>(span_s) * r + r > found->d_in) return false;
    panel.assign(static_cast<size_t>(r) * r, 0);
    for (unsigned int i = 0; i < r; ++i) {
        const size_t row = static_cast<size_t>(tile_i) * r + i;
        std::memcpy(panel.data() + i * r,
                    found->q.data() + row * found->d_in + static_cast<size_t>(span_s) * r, r);
    }
    return true;
}

} // namespace intmodel
