// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_STAGE_H
#define BITCOIN_MODEL_STAGE_H

#include <model/intmodel.h>

#include <stdint.h>

#include <string>
#include <vector>

/**
 * Pipeline stages: a contiguous range of decoder layers, and the commitment
 * to the activations at its boundaries (doc/pouw-v3.md, "Stages").
 *
 * The flagship is larger than any one worker's RAM (doc/pouw-v3.md), so the
 * work is split by layer range: stage k runs layers [first, last) over a
 * block of activations and hands its output to stage k+1. A worker owns one
 * stage and holds only that stage's weights.
 *
 * That split is only verifiable if the hand-off is a commitment rather than a
 * message. The commitment is a hash of the activations themselves, with no
 * stage number in it: the numbers at a boundary are what a stage consumed or
 * produced, and a stage's output and the next stage's input are the same
 * numbers, so they are the same commitment. Which layers a worker ran is in
 * the block, not in the root - and a worker that produced the right numbers
 * produced the work, whoever it is and whatever range it says it ran.
 *
 * What this does NOT do is make a stage's claim about its *weight gradient*
 * checkable: the update is the fixed-order sum over the stages, and the
 * aggregate is checked by everyone (doc/pouw-v3.md). This header is the
 * forward hand-off; the aggregate is the proof-of-work's job.
 */
namespace intmodel {

/** One stage: the layers [first, last), in the model's layer indices. */
struct Stage {
    uint32_t first{0}; //!< the first layer it runs (inclusive)
    uint32_t last{0};  //!< the layer after the last one it runs (exclusive)

    bool operator==(const Stage& o) const { return first == o.first && last == o.last; }
};

/**
 * Split `layers` layers into `stages` contiguous stages.
 *
 * The split is balanced and has no gap and no overlap: stage i's last is stage
 * i+1's first, the first stage starts at layer 0 and the last ends at
 * `layers`. A caller that asks for more stages than layers gets one layer per
 * stage, followed by empty stages, so the plan is always `stages` long and
 * always covers the model. An empty plan (zero stages) is returned as empty
 * and is not a valid plan - the caller decides what that means.
 */
std::vector<Stage> SplitStages(uint32_t layers, uint32_t stages);

/**
 * The commitment to a block of boundary activations.
 *
 * BLAKE3("ApertureBoundary/v1" || rows u64 LE || cols u64 LE || the
 * activations as int64 LE).
 *
 * The shape is in the hash, so a reshape that would otherwise look like the
 * same byte string is a different commitment. The stage range is not: a
 * boundary is a value, and the stage's output and the next stage's input are
 * the same value.
 */
IntModel::StateHash HashBoundary(const std::vector<int64_t>& x, size_t rows, size_t cols);

/**
 * One stage's result: what it consumed and what it produced.
 *
 * `input_root` is the root of the activations as they were when the stage
 * started and `output_root` the root of their value after it ran - the same
 * numbers, mutated in place by the layer loop. Keeping both is what binds the
 * stage to its hand-off: the next stage's input root has to be this
 * `output_root`, and a verifier that is handed a stage's work compares both.
 */
struct StageResult {
    Stage stage;
    size_t rows{0};
    size_t cols{0};
    IntModel::StateHash input_root{};
    IntModel::StateHash output_root{};
};

/**
 * Run one stage: its layers over `x` (rows x cols), in place.
 *
 * `cols` has to be the model's hidden size: a stage is a slice of the stack,
 * not of a projection. Returns false with a reason if the stage is outside the
 * model or the shape is not a hidden state.
 */
bool RunStage(const IntModel& model, const Stage& stage, std::vector<int64_t>& x, size_t rows, size_t cols, StageResult& result, std::string& error);

/**
 * Run a plan's stages in order, recording each stage's result.
 *
 * The hand-off is checked: every stage after the first must receive the
 * activations whose root the previous stage committed to. Running the plan
 * over the whole model reproduces the full forward pass bit for bit, and that
 * is the property the tests pin.
 */
bool RunStages(const IntModel& model, const std::vector<Stage>& stages, std::vector<int64_t>& x, size_t rows, size_t cols, std::vector<StageResult>& results, std::string& error);

/**
 * Whether a stage's claimed work is the work.
 *
 * A verifier that holds stage k's weights is given the activations at the
 * stage's input and the roots the claimant committed to. It checks that the
 * input is the claimed input, re-runs the stage, and checks that the output is
 * the claimed output. This is the shard-local check: it needs stage k and
 * nothing else.
 *
 * Returns false with a reason on any mismatch.
 */
bool VerifyStage(const IntModel& model, const Stage& stage, const std::vector<int64_t>& x, size_t rows, size_t cols, const IntModel::StateHash& claimed_input, const IntModel::StateHash& claimed_output, std::string& why);

} // namespace intmodel

#endif // BITCOIN_MODEL_STAGE_H
