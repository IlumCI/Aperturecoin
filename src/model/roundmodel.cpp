// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/roundmodel.h>

#include <crypto/matmulpow_v2.h>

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
    const std::vector<matmulpow_v2::Op> ops = model->Ops();
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_model = std::move(model);
    }
    matmulpow_v2::SetRoundModel(ops, rank);
    return true;
}

void UnloadRoundModel()
{
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_model.reset();
    }
    matmulpow_v2::SetRoundModel({}, 0);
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

} // namespace roundmodel
