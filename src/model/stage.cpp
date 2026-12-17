// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/stage.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>

#include <cstring>

namespace intmodel {

namespace {
const char* const BOUNDARY_TAG = "ApertureBoundary/v1";
} // namespace

std::vector<Stage> SplitStages(uint32_t layers, uint32_t stages)
{
    std::vector<Stage> plan;
    if (stages == 0) return plan;
    plan.reserve(stages);
    // The balanced split: stage i gets the layers (i * layers) / stages up to
    // ((i + 1) * layers) / stages. The integer division spreads the remainder
    // over the first stages, and consecutive stages meet exactly.
    for (uint32_t i = 0; i < stages; ++i) {
        const uint64_t first = (static_cast<uint64_t>(i) * layers) / stages;
        const uint64_t last = (static_cast<uint64_t>(i + 1) * layers) / stages;
        plan.push_back(Stage{static_cast<uint32_t>(first), static_cast<uint32_t>(last)});
    }
    return plan;
}

IntModel::StateHash HashBoundary(const std::vector<int64_t>& x, size_t rows, size_t cols)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, BOUNDARY_TAG, std::char_traits<char>::length(BOUNDARY_TAG));
    unsigned char b8[8];
    WriteLE64(b8, static_cast<uint64_t>(rows));
    blake3_hasher_update(&h, b8, 8);
    WriteLE64(b8, static_cast<uint64_t>(cols));
    blake3_hasher_update(&h, b8, 8);
    // The activations, element by element, little-endian. The values are
    // signed; the sign is in the two's complement bits, which is the same
    // bytes on every machine the profile runs on.
    for (int64_t v : x) {
        WriteLE64(b8, static_cast<uint64_t>(v));
        blake3_hasher_update(&h, b8, 8);
    }
    IntModel::StateHash out{};
    blake3_hasher_finalize(&h, out.data(), out.size());
    return out;
}

bool RunStage(const IntModel& model, const Stage& stage, std::vector<int64_t>& x, size_t rows, size_t cols, StageResult& result, std::string& error)
{
    const apm::Config& c = model.Config();
    if (stage.first > stage.last || stage.last > c.num_hidden_layers) {
        error = "stage is outside the model";
        return false;
    }
    if (cols != c.hidden_size || rows == 0 || x.size() != rows * cols) {
        error = "stage input is not a hidden state of this model";
        return false;
    }
    result.stage = stage;
    result.rows = rows;
    result.cols = cols;
    result.input_root = HashBoundary(x, rows, cols);
    if (c.num_loops > 1) {
        // A looped model visits a layer range once per pass, so a boundary
        // inside the stack would happen twice: it runs as one stage covering
        // every layer, and the boundary is the embedding's and the final
        // state's (doc/loops.md).
        if (stage.first != 0 || stage.last != c.num_hidden_layers) {
            error = "a looped model runs on one stage covering every layer";
            return false;
        }
        model.RunStack(x, rows);
    } else {
        for (uint32_t l = stage.first; l < stage.last; ++l)
            model.Layer(l, x, rows);
    }
    result.output_root = HashBoundary(x, rows, cols);
    return true;
}

bool RunStages(const IntModel& model, const std::vector<Stage>& stages, std::vector<int64_t>& x, size_t rows, size_t cols, std::vector<StageResult>& results, std::string& error)
{
    if (stages.empty()) {
        error = "a stage plan with no stages is not a plan";
        return false;
    }
    results.clear();
    results.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        StageResult result;
        if (!RunStage(model, stages[i], x, rows, cols, result, error)) return false;
        if (i > 0) {
            // The hand-off: this stage ran on the activations the previous one
            // produced. The in-memory run already did; the check is written
            // down because it is what a shard-holder's verifier does, and a
            // plan runner that dropped it would be the same code path with a
            // hole in it.
            if (std::memcmp(result.input_root.data(), results.back().output_root.data(),
                            result.input_root.size()) != 0) {
                error = "stage hand-off does not match the previous stage";
                return false;
            }
            if (stages[i].first != stages[i - 1].last) {
                error = "stage plan has a gap or an overlap";
                return false;
            }
        } else if (stages[i].first != 0) {
            error = "stage plan does not start at layer 0";
            return false;
        }
        results.push_back(result);
        if (stages[i].last == model.Config().num_hidden_layers && i + 1 != stages.size()) {
            error = "stage plan runs past the model";
            return false;
        }
    }
    if (results.back().stage.last != model.Config().num_hidden_layers) {
        error = "stage plan does not reach the last layer";
        return false;
    }
    return true;
}

bool VerifyStage(const IntModel& model, const Stage& stage, const std::vector<int64_t>& x, size_t rows, size_t cols, const IntModel::StateHash& claimed_input, const IntModel::StateHash& claimed_output, std::string& why)
{
    const IntModel::StateHash input = HashBoundary(x, rows, cols);
    if (std::memcmp(input.data(), claimed_input.data(), input.size()) != 0) {
        why = "the stage's input is not the committed input";
        return false;
    }
    std::vector<int64_t> out = x;
    StageResult result;
    std::string error;
    if (!RunStage(model, stage, out, rows, cols, result, error)) {
        why = error;
        return false;
    }
    if (std::memcmp(result.output_root.data(), claimed_output.data(), result.output_root.size()) != 0) {
        why = "the stage's output is not the committed output";
        return false;
    }
    return true;
}

} // namespace intmodel
