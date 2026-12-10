// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/powv3block.h>

#include <consensus/params.h>

#include <crypto/common.h>

#include <cstring>
#include <string>

namespace powv3block {

namespace {

/** The batch's canonical encoding, without the tag: the body of the script. */
std::vector<unsigned char> BatchBody(const intmodel::PoWBatch& batch)
{
    std::vector<unsigned char> body = batch.Encode();
    // The tag is the encoding's first field, and the script carries it as
    // its own push, so the body is the encoding without it.
    const size_t tag_len = std::char_traits<char>::length("AperturePoWBatch/v1");
    if (body.size() < tag_len) return {};
    body.erase(body.begin(), body.begin() + tag_len);
    return body;
}

bool ParseHex(const std::string& hex, std::vector<unsigned char>& out)
{
    out.clear();
    if (hex.size() % 2 != 0) return false;
    for (size_t i = 0; i < hex.size(); i += 2) {
        auto nibble = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        const int hi = nibble(hex[i]), lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<unsigned char>(hi * 16 + lo));
    }
    return true;
}

} // namespace

bool IsBatchScript(const CScript& script)
{
    return script.size() >= 6 && script[0] == OP_RETURN && script[1] == 4 && memcmp(&script[2], BATCH_TAG, 4) == 0;
}

bool ParseBatchScript(const CScript& script, intmodel::PoWBatch& out)
{
    if (!IsBatchScript(script)) return false;
    CScript::const_iterator pc = script.begin();
    opcodetype op;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, op) || op != OP_RETURN) return false;
    if (!script.GetOp(pc, op, data) || data.size() != 4 || memcmp(data.data(), BATCH_TAG, 4) != 0) return false;
    std::vector<unsigned char> body;
    while (pc < script.end()) {
        if (!script.GetOp(pc, op, data) || op > OP_PUSHDATA4) return false;
        body.insert(body.end(), data.begin(), data.end());
    }
    // The body is the encoding without its tag, so the tag goes back.
    const char* const tag = "AperturePoWBatch/v1";
    std::vector<unsigned char> encoding(tag, tag + std::char_traits<char>::length(tag));
    encoding.insert(encoding.end(), body.begin(), body.end());
    // The encoding has to read back as the batch it is: a body with a
    // trailing byte would otherwise be a second reading of the same block.
    intmodel::PoWBatch parsed;
    if (!intmodel::PoWBatch::Decode(encoding, parsed)) return false;
    if (parsed.Encode() != encoding) return false;
    out = std::move(parsed);
    return true;
}

CScript MakeBatchScript(const intmodel::PoWBatch& batch)
{
    const std::vector<unsigned char> body = BatchBody(batch);
    CScript s;
    s << OP_RETURN << std::vector<unsigned char>(BATCH_TAG, BATCH_TAG + 4);
    for (size_t off = 0; off < body.size(); off += MAX_PUSH) {
        const size_t n = std::min<size_t>(MAX_PUSH, body.size() - off);
        s << std::vector<unsigned char>(body.begin() + off, body.begin() + off + n);
    }
    return s;
}

std::vector<intmodel::PoWBatch> CollectBatches(const CBlock& block)
{
    std::vector<intmodel::PoWBatch> out;
    if (block.vtx.empty()) return out;
    for (const CTxOut& o : block.vtx[0]->vout) {
        intmodel::PoWBatch b;
        if (ParseBatchScript(o.scriptPubKey, b)) out.push_back(std::move(b));
    }
    return out;
}

bool IsStageScript(const CScript& script)
{
    return script.size() >= 6 && script[0] == OP_RETURN && script[1] == 4 && memcmp(&script[2], STAGE_TAG, 4) == 0;
}

bool ParseStageScript(const CScript& script, intmodel::PoWStage& out)
{
    if (!IsStageScript(script)) return false;
    CScript::const_iterator pc = script.begin();
    opcodetype op;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, op) || op != OP_RETURN) return false;
    if (!script.GetOp(pc, op, data) || data.size() != 4 || memcmp(data.data(), STAGE_TAG, 4) != 0) return false;
    std::vector<unsigned char> body;
    while (pc < script.end()) {
        if (!script.GetOp(pc, op, data) || op > OP_PUSHDATA4) return false;
        body.insert(body.end(), data.begin(), data.end());
    }
    // The body is the record without its tag, so the tag goes back, and the
    // encoding has to read back as the record it is: a body with a trailing
    // byte would otherwise be a second reading of the same block.
    const char* const tag = "AperturePoWStage/v1";
    std::vector<unsigned char> encoding(tag, tag + std::char_traits<char>::length(tag));
    encoding.insert(encoding.end(), body.begin(), body.end());
    intmodel::PoWStage parsed;
    if (!intmodel::PoWStage::Decode(encoding, parsed)) return false;
    if (parsed.Encode() != encoding) return false;
    out = std::move(parsed);
    return true;
}

CScript MakeStageScript(const intmodel::PoWStage& stage)
{
    const std::vector<unsigned char> encoding = stage.Encode();
    const char* const tag = "AperturePoWStage/v1";
    const size_t tag_len = std::char_traits<char>::length(tag);
    CScript s;
    s << OP_RETURN << std::vector<unsigned char>(STAGE_TAG, STAGE_TAG + 4);
    for (size_t off = tag_len; off < encoding.size(); off += MAX_PUSH) {
        const size_t n = std::min<size_t>(MAX_PUSH, encoding.size() - off);
        s << std::vector<unsigned char>(encoding.begin() + off, encoding.begin() + off + n);
    }
    return s;
}

std::vector<intmodel::PoWStage> CollectStages(const CBlock& block)
{
    std::vector<intmodel::PoWStage> out;
    if (block.vtx.empty()) return out;
    for (const CTxOut& o : block.vtx[0]->vout) {
        intmodel::PoWStage st;
        if (ParseStageScript(o.scriptPubKey, st)) out.push_back(std::move(st));
    }
    return out;
}

bool StageContainsOp(const intmodel::IntModel& model, const intmodel::Stage& stage, uint16_t op)
{
    const uint32_t first = intmodel::IntModel::LayerOpBase(model.Config(), stage.first);
    const uint32_t last = intmodel::IntModel::LayerOpBase(model.Config(), stage.last);
    return op >= first && op < last;
}

intmodel::PoWSpec SpecFromParams(const Consensus::Params& params)
{
    intmodel::PoWSpec spec;
    ParseHex(params.powV3CorpusRoot, spec.corpus_root);
    ParseHex(params.powV3Seed, spec.seed);
    // The weights' root is the chain's, not the loaded model's: the spec is
    // a consensus parameter, so every node has to compute the same
    // commitment from the same chain parameters. A node that holds a
    // different model computes a different panel and rejects the block; a
    // node that took the root from its own file would compute a different
    // *spec* and reject blocks that are valid.
    ParseHex(params.powV3WeightsRoot, spec.weights_root);
    spec.corpus_len = params.powV3CorpusLen;
    spec.batch_size = params.powV3BatchSize;
    // The epoch's pipeline: the identity order over the declared stage count
    // (doc/pouw-v3.md, "Stages"). A permutation would be as valid, but there
    // is nothing to gain from one: every stage runs once per round either way,
    // and the spec commits to whichever order it names.
    const uint32_t stages = params.powV3StageCount == 0 ? 1 : params.powV3StageCount;
    spec.stage_order.resize(stages);
    for (uint32_t i = 0; i < stages; ++i) spec.stage_order[i] = i;
    spec.knobs.lr_q16 = params.powV3LrQ16;
    spec.knobs.beta1_q16 = params.powV3Beta1Q16;
    spec.knobs.beta2_q16 = params.powV3Beta2Q16;
    spec.knobs.eps_q16 = params.powV3EpsQ16;
    return spec;
}

std::vector<unsigned char> SpecCommitment(const Consensus::Params& params)
{
    return SpecFromParams(params).Commitment();
}

uint64_t BatchBase(int height, const Consensus::Params& params)
{
    if (params.powV3CorpusLen == 0 || params.powV3BatchSize == 0) return 0;
    const int64_t offset = static_cast<int64_t>(height) - params.nPowV3Height;
    if (offset < 0) return 0;
    // The epoch's blocks walk the corpus in order: each block's batch is the
    // next batch_size sequences, and the walk wraps at the corpus's end. So
    // the base is the height's offset multiplied by the batch's size - one
    // window per block, not one window per batch_size blocks.
    const uint64_t base = (static_cast<uint64_t>(offset) * params.powV3BatchSize) % params.powV3CorpusLen;
    return base;
}

std::string CheckBlockPowV3(const CBlock& block, int height, const Consensus::Params& params, const intmodel::IntModel& model, bool fCheckPanel)
{
    const intmodel::PoWSpec spec = SpecFromParams(params);
    if (!spec.Valid()) return "bad-powv3-spec";
    // The header names the spec, so a block that names another one is a
    // block of another epoch.
    if (block.powv3.spec_root != uint256(SpecCommitment(params))) return "bad-powv3-specroot";

    const std::vector<intmodel::PoWBatch> batches = CollectBatches(block);
    if (batches.size() != 1) return "bad-powv3-batch-count";
    const intmodel::PoWBatch& batch = batches[0];

    // The batch is well formed, in the corpus and the window the height
    // gives: the miner does not choose the data.
    if (!batch.Valid(model.Config().vocab_size, spec.corpus_len)) return "bad-powv3-batch";
    if (!batch.VerifyMembership(spec.corpus_root)) return "bad-powv3-membership";
    if (!batch.MatchesWindow(BatchBase(height, params), spec.batch_size, spec.corpus_len)) {
        return "bad-powv3-window";
    }

    // And the stage: the block publishes the stage the height demands, with
    // the commitments at its two boundaries. The index is checked against the
    // height, so the miner does not choose the work, and the roots are checked
    // against the batch's forward pass below.
    const std::vector<intmodel::PoWStage> stages = CollectStages(block);
    if (stages.size() != 1) return "bad-powv3-stage-count";
    const uint32_t wanted = intmodel::StageIndexForHeight(height, spec);
    if (stages[0].index != wanted) return "bad-powv3-stage-index";
    if (!stages[0].Valid()) return "bad-powv3-stage";

    // And the panel: recomputed from the model's forward pass over the
    // batch, so a miner that never ran the forward pass cannot produce a
    // valid block.
    // The panel is the ticket's, and the ticket is only searched for once
    // the block's body is final, so the check is skipped while the block
    // is still being assembled.
    if (!fCheckPanel) return "";
    // One forward pass gives both the trace the panel is cut from and the
    // boundary commitments the stage claim is about: a validator that checked
    // them separately would compute the model twice.
    const std::vector<intmodel::Stage> plan = intmodel::PlanStages(spec, model.Config().num_hidden_layers);
    if (plan.size() != spec.stage_order.size()) return "bad-powv3-stage-plan";
    intmodel::BatchTrace trace;
    std::vector<intmodel::IntModel::StateHash> roots;
    std::string error;
    if (!intmodel::PoWBatchForward(model, batch, trace, plan, roots, error)) {
        return "bad-powv3-forward (" + error + ")";
    }
    if (roots.size() != plan.size() + 1) return "bad-powv3-stage-roots";
    if (stages[0].index >= plan.size()) return "bad-powv3-stage-index";
    // The ticket is over an op of the block's own stage, not another
    // stage's: a stage-holder holds its stage's weights, so a panel outside
    // its range is work it did not do.
    const intmodel::Stage& stage = plan[stages[0].index];
    if (!StageContainsOp(model, stage, block.powv3.op)) return "bad-powv3-stage-op";
    // The rank is the *round* model's rank, not the market's: the v3 proof
    // of work runs on the round's model, and the panel is an activation of
    // that model. Using the market's rank here would size the panel from
    // the wrong model.
    const unsigned int r = matmulpow_ticket::GetRank();
    if (block.powv3.panel.size() != r * r) return "bad-powv3-panel-size";
    std::vector<int8_t> panel;
    if (!intmodel::PoWPanel(trace, block.powv3.op, block.powv3.tile_i, block.powv3.span_s, r, panel)) {
        return "bad-powv3-panel (the ticket names a tile that is not in the activation)";
    }
    // The activation's width has to be the op's width: the kernel takes the
    // tile's stride from the op, so a panel cut with another stride is not the
    // panel the kernel computed.
    const std::vector<matmulpow_ticket::Op>& ops = model.Ops();
    if (block.powv3.op >= ops.size()) return "bad-powv3-panel (the ticket names an op the model does not have)";
    for (const intmodel::OpTrace& t : trace) {
        if (t.op == block.powv3.op && t.d_in != ops[block.powv3.op].d_in) {
            return "bad-powv3-panel (the activation's width is not the op's width)";
        }
    }
    if (block.powv3.panel != panel) {
        return "bad-powv3-panel (the panel is not the model's activation panel for this batch)";
    }
    // The panel is the model's, so the forward pass was real; and the stage
    // claim is the hand-off of that same pass. Checking it last keeps the
    // anti-Pearl reason the block's reason when the panel is fabricated.
    const auto& claimed_in = stages[0].input_root;
    const auto& claimed_out = stages[0].output_root;
    const auto& want_in = roots[stages[0].index];
    const auto& want_out = roots[stages[0].index + 1];
    if (memcmp(claimed_in.data(), want_in.data(), want_in.size()) != 0 ||
        memcmp(claimed_out.data(), want_out.data(), want_out.size()) != 0) {
        return "bad-powv3-stage-roots";
    }
    return "";
}

} // namespace powv3block
