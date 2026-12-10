// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_POWV3BLOCK_H
#define BITCOIN_MODEL_POWV3BLOCK_H

#include <consensus/params.h>
#include <model/powv3.h>

#include <primitives/block.h>
#include <primitives/transaction.h>
#include <script/script.h>

#include <string>
#include <vector>

/**
 * ApertureMatMul v3's block body (doc/pouw-v3.md).
 *
 * The block carries the batch: the corpus sequences the miner computed over,
 * each with its Merkle membership proof. The proofs are what let a node check
 * that the batch is in the pinned corpus without downloading the corpus, and
 * the sequences are what the node recomputes the forward pass over.
 *
 * The batch is one coinbase output:
 *
 *   OP_RETURN "APBW" <the batch's canonical encoding, in pushes of at most
 *   520 bytes>
 *
 * The window is derived from the height, so the miner does not choose the
 * data: the epoch's blocks walk the corpus in order, and a block whose batch
 * is not the window the height gives is rejected.
 */
namespace powv3block {

/** The tag of the batch's output script. */
static constexpr unsigned char BATCH_TAG[4] = {'A', 'P', 'B', 'W'};

/** The tag of the stage's output script. */
static constexpr unsigned char STAGE_TAG[4] = {'A', 'P', 'S', 'T'};

/** The maximum size of one push, as in the v2 body. */
static constexpr unsigned int MAX_PUSH = 520;

/** Whether the script is the batch's output script. */
bool IsBatchScript(const CScript& script);

/** Read the batch out of the output script. */
bool ParseBatchScript(const CScript& script, intmodel::PoWBatch& out);

/** Write the batch into the output script. */
CScript MakeBatchScript(const intmodel::PoWBatch& batch);

/** The batch outputs of a block, in block order. */
std::vector<intmodel::PoWBatch> CollectBatches(const CBlock& block);

/** Whether the script is the stage's output script. */
bool IsStageScript(const CScript& script);

/** Read the stage out of the output script. */
bool ParseStageScript(const CScript& script, intmodel::PoWStage& out);

/** Write the stage into the output script. */
CScript MakeStageScript(const intmodel::PoWStage& stage);

/** The stage outputs of a block, in block order. */
std::vector<intmodel::PoWStage> CollectStages(const CBlock& block);

/**
 * Whether `op` is a weight matmul of the stage's layers.
 *
 * A stage-holder holds its stage's weights, so the panel it can compute is
 * one of its own ops'. The check is what stops a block from publishing work
 * its stage did not do, and it is the op half of the stage schedule: the
 * block says which stage it publishes and the plan says which ops that stage
 * is.
 */
bool StageContainsOp(const intmodel::IntModel& model, const intmodel::Stage& stage, uint16_t op);

/**
 * The epoch's spec, from the chain's parameters.
 *
 * The spec is a consensus parameter: it is fixed before any computation
 * happens, so the batch is bound to it and the miner cannot choose the data
 * it computes over.
 */
intmodel::PoWSpec SpecFromParams(const Consensus::Params& params);

/** The commitment the header's spec_root must equal. */
std::vector<unsigned char> SpecCommitment(const Consensus::Params& params);

/**
 * The corpus window the height's block has.
 *
 * The unit of work is a **step**: the stage blocks of one training step, one
 * block per stage. The step's stages all train on the same batch - they are
 * slices of one forward pass - so the window is derived from the step, not
 * from the height, and a step's blocks share it. The epoch's steps walk the
 * corpus in order, taken in batches of the spec's size, wrapping at its end.
 */
uint64_t BatchBase(int height, const Consensus::Params& params);

/**
 * Validate a v3 block: the batch, the panel and the spec.
 *
 * The panel is recomputed from the model's forward pass over the batch, so
 * a block whose panel is not the model's activation panel is rejected. That
 * is the anti-Pearl check: a miner that never ran the forward pass cannot
 * produce a valid block.
 *
 * `height` is the block's height, which gives the window the batch must be.
 *
 * `fCheckPanel` is false while the block is still being assembled: the
 * panel is the ticket's, and the ticket is only searched for once the
 * block's body is final. The batch's checks do not depend on the ticket, so
 * they are always made.
 *
 * Returns an empty string on success, otherwise a reject reason.
 */
std::string CheckBlockPowV3(const CBlock& block, int height, const Consensus::Params& params,
                            const intmodel::IntModel& model, bool fCheckPanel);

} // namespace powv3block

#endif // BITCOIN_MODEL_POWV3BLOCK_H
