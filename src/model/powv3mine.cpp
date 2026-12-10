// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/powv3mine.h>

#include <model/corpusstore.h>
#include <model/powv3block.h>
#include <model/roundmodel.h>

#include <crypto/matmulpow_ticket.h>
#include <arith_uint256.h>
#include <pow.h>
#include <uint256.h>

#include <cstring>

namespace powv3mine {

bool BuildBatch(const Consensus::Params& params, int height, intmodel::PoWBatch& batch, std::string& error)
{
    // The window the height gives: the epoch's blocks walk the corpus in
    // order, so the miner does not choose the data it computes over.
    const uint64_t base = powv3block::BatchBase(height, params);
    const uint32_t count = params.powV3BatchSize;
    if (count == 0) {
        error = "the epoch's batch size is zero";
        return false;
    }
    const intmodel::IntModel* model = roundmodel::GetRoundModel();
    if (!model) {
        error = "no round model loaded";
        return false;
    }
    // The corpus's sequences: the node reads them from the corpus by its
    // root. The miner has the corpus; the block carries the window's
    // sequences with their membership proofs.
    batch.entries.clear();
    for (uint64_t index : intmodel::PoWBatchWindow(base, count, params.powV3CorpusLen)) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpusstore::SequenceAt(index);
        if (e.ids.empty()) {
            error = "the corpus has no sequence at index " + std::to_string(index);
            return false;
        }
        e.proof = corpusstore::ProofAt(index);
        batch.entries.push_back(std::move(e));
    }
    return true;
}

bool Solve(CBlock& block, const intmodel::BatchTrace& trace, const Consensus::Params& params, uint64_t& max_tries)
{
    const unsigned int r = matmulpow_ticket::GetRank();
    const std::vector<matmulpow_ticket::Op>& ops = matmulpow_ticket::GetOps();
    if (r == 0 || ops.empty() || max_tries == 0) return false;
    unsigned char seed_input[112], sigma[32];
    block.SerializeSeedInputV3(seed_input);
    matmulpow_ticket::SeedV3(seed_input, sizeof(seed_input), sigma);
    std::vector<matmulpow_ticket::OpInput> inputs;
    // The ticket has to be over an op the block's stage actually computed: a
    // stage-holder holds its own stage's weights, so it cannot produce
    // another stage's panel. The block says which stage it publishes, and the
    // epoch's plan says which ops that stage is.
    const std::vector<intmodel::PoWStage> records = powv3block::CollectStages(block);
    if (records.size() != 1) return false;
    const intmodel::IntModel* model = roundmodel::GetRoundModel();
    if (!model) return false;
    const intmodel::PoWSpec spec = powv3block::SpecFromParams(params);
    const std::vector<intmodel::Stage> plan = intmodel::PlanStages(spec, model->Config().num_hidden_layers);
    if (records[0].index >= plan.size()) return false;
    const intmodel::Stage stage = plan[records[0].index];
    for (const intmodel::OpTrace& tr : trace) {
        if (!powv3block::StageContainsOp(*model, stage, tr.op)) continue;
        // The tiles that lie inside the activation's rows: the kernel pads
        // the rows up to a multiple of the rank, and a ticket over the
        // padding is a ticket over a panel the miner could produce without
        // running the forward pass at all.
        inputs.push_back(matmulpow_ticket::OpInput{tr.op, tr.rows, tr.q.data(), true});
    }
    if (inputs.empty()) return false;
    bool negative, overflow;
    arith_uint256 target;
    target.SetCompact(block.nBits, &negative, &overflow);
    if (negative || overflow || target == 0) return false;
    const uint256 target_le = ArithToUint256(target);
    matmulpow_ticket::SearchHit hit;
    uint64_t tickets = 0;
    const bool found = matmulpow_ticket::SearchNonce(matmulpow_ticket::BestBackend(), sigma, r, ops, inputs, target_le.begin(), hit, tickets);
    max_tries = tickets >= max_tries ? 0 : max_tries - tickets;
    if (!found || !CheckProofOfWork(uint256(std::vector<unsigned char>(hit.pow, hit.pow + 32)), block.nBits, params)) return false;
    block.powv3.op = hit.ticket.op;
    block.powv3.tile_i = hit.ticket.i;
    block.powv3.tile_j = hit.ticket.j;
    block.powv3.span_s = hit.ticket.s;
    block.powv3.panel = hit.panel;
    return true;
}

} // namespace powv3mine
