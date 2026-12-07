// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_POWV3MINE_H
#define BITCOIN_MODEL_POWV3MINE_H

#include <consensus/params.h>
#include <model/powv3.h>
#include <primitives/block.h>

#include <cstdint>
#include <string>

/**
 * The miner's v3 flow: the batch, the training's forward pass, the ticket
 * (doc/pouw-v3.md, "Mining").
 *
 * The miner reads the spec, fetches the corpus by its root, runs the
 * training's forward pass over the batch, and every weight matmul in that
 * pass emits a ticket. The panel it publishes is the one that pass computed,
 * so the node's recomputation is the same bytes.
 */
namespace powv3mine {

/**
 * The batch of the window the height gives.
 *
 * The window is derived from the height, so the miner does not choose the
 * data it computes over. The sequences and their membership proofs come
 * from the corpus the miner fetched by its root.
 */
bool BuildBatch(const Consensus::Params& params, int height, intmodel::PoWBatch& batch, std::string& error);

/**
 * Search for the ticket that meets the target.
 *
 * The search runs over the training's own activations, so the ticket is
 * over the model's activation panel and the node recomputes the same
 * bytes.
 */
bool Solve(CBlock& block, const intmodel::BatchTrace& trace, const Consensus::Params& params, uint64_t& max_tries);

} // namespace powv3mine

#endif // BITCOIN_MODEL_POWV3MINE_H
