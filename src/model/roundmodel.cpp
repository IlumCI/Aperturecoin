// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/roundmodel.h>

#include <crypto/matmulpow_ticket.h>

#include <util/strencodings.h>

#include <memory>
#include <mutex>

namespace roundmodel {

namespace {

std::mutex g_mutex;
std::unique_ptr<intmodel::IntModel> g_model;

} // namespace

bool LoadRoundModel(const std::string& path, const std::string& expected_weights_root, unsigned int rank,
                    bool allow_override, std::string& error)
{
    auto apm_model = std::make_unique<apm::Model>();
    if (!path.empty()) {
        if (!apm_model->LoadFile(path, error)) return false;
    } else if (!apm_model->Load(intmodel::BuildTinyDecoderModel(1), error)) {
        return false;
    }
    if (!expected_weights_root.empty() && apm_model->WeightsRootHex() != expected_weights_root && !allow_override) {
        error = "the round model's weights root " + apm_model->WeightsRootHex() + " does not match the chain's " +
                expected_weights_root;
        return false;
    }
    auto model = std::make_unique<intmodel::IntModel>();
    if (!model->Init(std::move(apm_model), error)) return false;
    const std::vector<matmulpow_ticket::Op> ops = model->Ops();
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_model = std::move(model);
    }
    matmulpow_ticket::SetModel(ops, rank);
    return true;
}

void UnloadRoundModel()
{
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_model.reset();
    }
    matmulpow_ticket::SetModel({}, 0);
}

const intmodel::IntModel* GetRoundModel()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_model.get();
}

std::string RoundModelWeightsRoot()
{
    const intmodel::IntModel* model = GetRoundModel();
    if (!model) return {};
    return model->Apm().WeightsRootHex();
}

bool ReplayRound(const intmodel::RoundInputs& inputs, const intmodel::Corpus& corpus, RoundReplay& out,
                 std::string& error)
{
    if (!inputs.Valid()) {
        error = "the round's inputs are not well formed";
        return false;
    }
    const intmodel::IntModel* incumbent = GetRoundModel();
    if (!incumbent) {
        error = "no round model is loaded";
        return false;
    }
    // The round starts from the model the inputs name. Running it against
    // different weights would produce a different result, and a result that
    // is not the round's is worse than no result.
    if (HexStr(inputs.incumbent_root) != incumbent->Apm().WeightsRootHex()) {
        error = "the round's incumbent is not the model this node holds";
        return false;
    }
    if (HexStr(inputs.corpus_root) != HexStr(corpus.Commitment())) {
        error = "the corpus is not the one the round's inputs name";
        return false;
    }
    // The round trains the model in place, so it runs against a copy of the
    // incumbent rather than the node's own.
    auto model_ptr = std::make_unique<apm::Model>();
    const Span<const unsigned char> image = incumbent->Apm().Bytes();
    if (!model_ptr->Load(std::vector<unsigned char>(image.begin(), image.end()), error)) return false;
    auto model = std::make_unique<intmodel::IntModel>();
    if (!model->Init(std::move(model_ptr), error)) return false;

    std::vector<intmodel::RoundMatrix> after;
    if (!intmodel::RunRound(*model, corpus, inputs.knobs, inputs.repetitions, after, error)) return false;
    if (after.empty()) {
        error = "the round trained nothing";
        return false;
    }

    out.inputs_commitment = inputs.Commitment();
    out.result_root = intmodel::HashRoundWeights(model->Config().profile, after);
    out.result_commitment = intmodel::ResultCommitment(out.inputs_commitment, out.result_root);
    out.steps = static_cast<uint64_t>(corpus.sequences.size()) * inputs.repetitions;
    return true;
}

} // namespace roundmodel
